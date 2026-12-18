extern crate self as streakbot_net;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub use bytes::Bytes;
pub use reqwest::{Client, Method, RequestBuilder};
#[doc(hidden)]
pub use serde_json;
pub use streakbot_macros::endpoint;
use tokio::sync::Semaphore;

/// Connections requests are spread over. Google caps concurrent streams per HTTP/2 connection (~100), so each
/// client holds its own connection and requests spread round-robin.
const CONNECTIONS: usize = 8;

/// The statuses that mean a service is overloaded or wedged rather than refusing the request.
pub const TRANSIENT: &[u16] = &[408, 429, 500, 502, 503, 504];

/// How hard an endpoint may be pushed. The name is its lane: every endpoint with the same name shares one limit of
/// `inflight` requests at once, across every caller. A request gets `attempts` tries, retried on `retry_on`
/// statuses, connection errors and timeouts, pausing `backoff` and doubling the pause each time.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub name: &'static str,
    pub inflight: usize,
    pub attempts: u32,
    pub backoff: Duration,
    pub retry_on: &'static [u16],
    pub timeout: Duration,
}

impl Policy {
    pub const fn named(name: &'static str) -> Policy {
        Policy {
            name,
            inflight: 48,
            attempts: 3,
            backoff: Duration::from_secs(2),
            retry_on: TRANSIENT,
            timeout: Duration::from_secs(10),
        }
    }
}

/// A typed outside call: how to build its request and read its answer. Declare one with `#[endpoint]`.
pub trait Endpoint: Sync {
    type Output;
    const METHOD: Method;
    const POLICY: Policy;

    fn request(&self, client: &Client) -> RequestBuilder;

    /// Whether sending the request again does no more than sending it once: only such calls are retried.
    fn idempotent() -> bool {
        Self::METHOD.is_idempotent()
    }
    fn decode(body: Bytes) -> serde_json::Result<Self::Output>;
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{endpoint} answered {status}")]
    Status {
        endpoint: &'static str,
        status: u16,
        body: String,
    },
    #[error("{endpoint}: {source}")]
    Http {
        endpoint: &'static str,
        source: reqwest::Error,
    },
    #[error("{endpoint} sent an unreadable answer: {source}")]
    Decode {
        endpoint: &'static str,
        source: serde_json::Error,
    },
}

impl Error {
    fn transient(&self, policy: &Policy) -> bool {
        match self {
            Error::Status { status, .. } => policy.retry_on.contains(status),
            Error::Http { source, .. } => source.is_connect() || source.is_timeout() || source.is_request(),
            Error::Decode { .. } => false,
        }
    }
}

/// The name every request goes out under: Google turns away some requests that name no client.
const CLIENT: &str = concat!("streakbot/", env!("CARGO_PKG_VERSION"));

/// The HTTP/2 client pool and the lanes every endpoint runs in.
#[derive(Clone)]
pub struct Net(Arc<Pool>);

struct Pool {
    clients: Vec<Client>,
    next: AtomicUsize,
    lanes: Mutex<HashMap<&'static str, Arc<Semaphore>>>,
}

impl Default for Net {
    fn default() -> Self {
        let clients = (0..CONNECTIONS)
            .map(|_| {
                Client::builder()
                    .user_agent(CLIENT)
                    .build()
                    .expect("the TLS backend loads")
            })
            .collect();
        Net(Arc::new(Pool {
            clients,
            next: AtomicUsize::new(0),
            lanes: Mutex::new(HashMap::new()),
        }))
    }
}

impl Net {
    /// Runs `endpoint` under its policy and reads its answer.
    pub async fn run<E: Endpoint>(&self, endpoint: E) -> Result<E::Output, Error> {
        let policy = E::POLICY;
        let lane = self.lane(&policy);
        let mut pause = policy.backoff;
        let mut attempt = 1;
        loop {
            let answer = {
                let _slot = lane.acquire().await.expect("lanes are never closed");
                self.send(&endpoint).await
            };
            match answer {
                Err(error) if E::idempotent() && attempt < policy.attempts && error.transient(&policy) => {
                    tracing::debug!("{error} on attempt {attempt}, backing off {pause:?}");
                    tokio::time::sleep(pause).await;
                    pause *= 2;
                    attempt += 1;
                }
                answer => {
                    return answer.and_then(|body| {
                        E::decode(body).map_err(|source| Error::Decode {
                            endpoint: policy.name,
                            source,
                        })
                    });
                }
            }
        }
    }

    fn lane(&self, policy: &Policy) -> Arc<Semaphore> {
        let mut lanes = self.0.lanes.lock().expect("lanes lock");
        Arc::clone(
            lanes
                .entry(policy.name)
                .or_insert_with(|| Arc::new(Semaphore::new(policy.inflight))),
        )
    }

    fn client(&self) -> &Client {
        let next = self.0.next.fetch_add(1, Ordering::Relaxed);
        &self.0.clients[next % self.0.clients.len()]
    }

    async fn send<E: Endpoint>(&self, endpoint: &E) -> Result<Bytes, Error> {
        let name = E::POLICY.name;
        let http = |source| Error::Http { endpoint: name, source };
        let response = endpoint
            .request(self.client())
            .timeout(E::POLICY.timeout)
            .send()
            .await
            .map_err(http)?;
        let status = response.status();
        tracing::debug!("{name} answered {status} over {:?}", response.version());
        if !status.is_success() {
            return Err(Error::Status {
                endpoint: name,
                status: status.as_u16(),
                body: response.text().await.unwrap_or_default(),
            });
        }
        response.bytes().await.map_err(http)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    const QUICK: Policy = Policy {
        backoff: Duration::from_millis(1),
        ..Policy::named("quick")
    };

    #[endpoint(GET "http://{host}/{path}" -> serde_json::Value, policy = QUICK)]
    struct Probe<'a> {
        host: &'a str,
        path: &'a str,
    }

    #[endpoint(POST "http://{host}/echo", policy = QUICK)]
    struct Echo<'a> {
        host: &'a str,
        #[header("x-tag")]
        tag: &'a str,
        #[body("text/plain")]
        text: String,
    }

    #[endpoint(POST "http://{host}/lookup", policy = QUICK, idempotent)]
    struct Lookup<'a> {
        host: &'a str,
    }

    /// A local HTTP/1.1 server answering each request with the next of `statuses` (the last one repeats), and
    /// echoing the request back as the body. Answers how many requests it saw.
    async fn serve(statuses: &'static [u16]) -> (String, Arc<AtomicU32>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host = listener.local_addr().unwrap().to_string();
        let seen = Arc::new(AtomicU32::new(0));
        let counter = Arc::clone(&seen);
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let index = counter.fetch_add(1, Ordering::SeqCst) as usize;
                let status = statuses[index.min(statuses.len() - 1)];
                let request = read_request(&mut socket).await;
                let echoed = request.replace(['"', '\r', '\n'], " ");
                let body = format!("\"{echoed}\"");
                let response = format!(
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
        });
        (host, seen)
    }

    async fn read_request(socket: &mut tokio::net::TcpStream) -> String {
        let mut request = Vec::new();
        let mut chunk = [0; 1024];
        loop {
            let read = socket.read(&mut chunk).await.unwrap();
            request.extend_from_slice(&chunk[..read]);
            let text = String::from_utf8_lossy(&request).into_owned();
            let Some((head, body)) = text.split_once("\r\n\r\n") else {
                continue;
            };
            let length = head
                .lines()
                .find_map(|line| line.to_lowercase().strip_prefix("content-length: ")?.parse().ok())
                .unwrap_or(0);
            if body.len() >= length || read == 0 {
                return text;
            }
        }
    }

    #[tokio::test]
    async fn transient_statuses_are_retried_until_an_answer() {
        let (host, seen) = serve(&[503, 502, 200]).await;
        let answer = Net::default().run(Probe { host: &host, path: "a" }).await.unwrap();
        assert!(answer.as_str().unwrap().starts_with("GET /a HTTP/1.1"));
        assert_eq!(seen.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn a_refusal_is_not_retried_and_keeps_its_body() {
        let (host, seen) = serve(&[404, 200]).await;
        let error = Net::default().run(Probe { host: &host, path: "b" }).await.unwrap_err();
        assert!(matches!(error, Error::Status { status: 404, ref body, .. } if body.contains("GET /b")));
        assert_eq!(error.to_string(), "quick answered 404");
        assert_eq!(seen.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn attempts_run_out() {
        let (host, seen) = serve(&[503]).await;
        let error = Net::default().run(Probe { host: &host, path: "c" }).await.unwrap_err();
        assert!(matches!(error, Error::Status { status: 503, .. }));
        assert_eq!(seen.load(Ordering::SeqCst), QUICK.attempts);
    }

    #[tokio::test]
    async fn a_post_is_never_sent_twice() {
        let (host, seen) = serve(&[503, 200]).await;
        let error = Net::default()
            .run(Echo {
                host: &host,
                tag: "once",
                text: "guess".into(),
            })
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Status { status: 503, .. }));
        assert_eq!(seen.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_post_declared_idempotent_is_retried() {
        let (host, seen) = serve(&[503, 200]).await;
        Net::default().run(Lookup { host: &host }).await.unwrap();
        assert_eq!(seen.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn requests_carry_their_headers_and_body() {
        let (host, _) = serve(&[200]).await;
        let echoed = Net::default()
            .run(Echo {
                host: &host,
                tag: "seven",
                text: "hello".into(),
            })
            .await
            .unwrap();
        let echoed = String::from_utf8_lossy(&echoed).to_lowercase();
        assert!(echoed.starts_with("\"post /echo http/1.1"));
        assert!(echoed.contains("x-tag: seven"));
        assert!(echoed.contains("user-agent: streakbot/"));
        assert!(echoed.contains("content-type: text/plain"));
        assert!(echoed.ends_with("hello\""));
    }

    #[test]
    fn endpoints_sharing_a_name_share_a_lane() {
        let net = Net::default();
        let lane = net.lane(&QUICK);
        assert!(Arc::ptr_eq(&lane, &net.lane(&Policy::named("quick"))));
        assert!(!Arc::ptr_eq(&lane, &net.lane(&Policy::named("other"))));
        assert_eq!(lane.available_permits(), QUICK.inflight);
    }
}
