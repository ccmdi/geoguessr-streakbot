//! Renders one pano of every reachable provider against its live endpoints and reports wall time, peak heap and the
//! HTTP version each service answered over. Run with
//! `cargo test --release -p streakbot-geo --test live -- --ignored --nocapture --test-threads 1`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use streakbot_core::{Coord, Provider, View};
use streakbot_geo::{GameRound, PanoRenderer, ResultMap};
use streakbot_net::Net;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(now, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

async fn measured<T>(label: &str, work: impl Future<Output = T>) -> T {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let start = Instant::now();
    let out = work.await;
    let peak = PEAK.load(Ordering::Relaxed) - base;
    println!(
        "{label}: {:.0} ms, peak heap +{:.1} MB",
        start.elapsed().as_secs_f64() * 1e3,
        peak as f64 / 1e6
    );
    out
}

fn round(pano: Option<&str>, lat: f64, lng: f64, heading: f64) -> GameRound {
    GameRound {
        pano: pano.map(|id| id.bytes().map(|byte| format!("{byte:02x}")).collect()),
        coord: Coord::new(lat, lng),
        view: View {
            heading,
            pitch: 0.0,
            zoom: 0.0,
        },
    }
}

/// One round per provider: a GeoGuessr-style tagged pano id (hex-encoded as GeoGuessr sends it) where one is known to
/// exist, else coordinates to search on the provider named beside them.
fn rounds() -> Vec<(Provider, GameRound)> {
    vec![
        (Provider::Google, round(None, 55.1644, 61.4368, 215.37)),
        (Provider::Google, round(None, 53.1959, 50.1002, 120.0)),
        (Provider::Yandex, round(None, 55.7539, 37.6208, 30.0)),
        (
            Provider::Baidu,
            round(Some("BAIDU:09002200122212301014578111C"), 39.9062, 116.3914, 0.0),
        ),
        (Provider::Baidu, round(None, 31.2304, 121.4737, 0.0)),
        (
            Provider::Tencent,
            round(Some("TENCENT:10011059150713114537800"), 39.9062, 116.3914, 0.0),
        ),
        (Provider::Tencent, round(None, 31.2270, 121.4660, 0.0)),
        (Provider::Kakao, round(Some("KAKAO:1212371741"), 37.5716, 126.9769, 0.0)),
        (Provider::Kakao, round(None, 37.566, 126.978, 0.0)),
    ]
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "calls live imagery endpoints"]
async fn renders_live_panos() {
    tracing_subscriber::fmt().with_env_filter("streakbot_net=debug").init();
    let renderer = PanoRenderer::new(Net::default(), 3);
    for (index, (fallback, round)) in rounds().into_iter().enumerate() {
        let pano = match measured("locate", renderer.locate(&round, fallback)).await {
            Ok(pano) => pano,
            Err(error) => {
                println!("{fallback}: no pano ({error})");
                continue;
            }
        };
        println!("{pano} facing {} at its center", pano.heading());
        let view = renderer.pano(&pano);
        let still = measured("still", view.still(&round.view)).await.expect("still renders");
        println!("{}", pano.link(&round.coord, &round.view));
        let spin = measured("spin", view.spin(&round.view)).await.expect("spin renders");
        println!("still {} bytes, spin {} bytes", still.0.len(), spin.0.len());
        if let Some(antenna) = measured("antenna", view.antenna()).await.expect("antenna renders") {
            println!("antenna {} bytes", antenna.0.len());
        }
        if let Ok(dir) = std::env::var("RENDER_OUT") {
            let name = format!("{dir}/{index}-{}", pano.provider());
            std::fs::write(format!("{name}.jpg"), &still.0).unwrap();
            std::fs::write(format!("{name}.webp"), &spin.0).unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "calls live map tiles"]
async fn draws_live_results() {
    tracing_subscriber::fmt()
        .with_env_filter("streakbot_geo=warn")
        .try_init()
        .ok();
    let result_map = ResultMap { net: Net::default() };
    let answer = Coord::new(54.1931, 37.6177);
    let results = [
        ("near", Some(Coord::new(54.6, 36.3))),
        ("far", Some(Coord::new(43.1, 131.9))),
        ("skipped", None),
    ];
    for (name, guess) in results {
        let jpeg = measured(name, result_map.reveal(&answer, guess.as_ref()))
            .await
            .expect("result draws");
        println!("{name}: {} bytes", jpeg.0.len());
        if let Ok(dir) = std::env::var("RENDER_OUT") {
            std::fs::write(format!("{dir}/result-{name}.jpg"), &jpeg.0).unwrap();
        }
    }
}
