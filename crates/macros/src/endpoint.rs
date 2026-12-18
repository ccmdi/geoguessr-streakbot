use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{Fields, Ident, ItemStruct, LitStr, Path, Token, Type};

/// `#[endpoint(GET "https://host/{field}" -> Output, policy = POLICY)]`; without `-> Output` the answer is its bytes.
/// A trailing `, idempotent` declares a call that only reads though its method could write, so it is retried too.
pub struct Options {
    method: Ident,
    url: LitStr,
    output: Option<Type>,
    policy: Path,
    idempotent: bool,
}

impl Parse for Options {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let method: Ident = input.parse()?;
        let url = input.parse()?;
        let output = match input.peek(Token![->]) {
            true => {
                input.parse::<Token![->]>()?;
                Some(input.parse()?)
            }
            false => None,
        };
        input.parse::<Token![,]>()?;
        let key: Ident = input.parse()?;
        if key != "policy" {
            return Err(syn::Error::new_spanned(key, "expected `policy = ...`"));
        }
        input.parse::<Token![=]>()?;
        let policy = input.parse()?;
        let idempotent = match input.parse::<Option<Token![,]>>()? {
            Some(_) => {
                let flag: Ident = input.parse()?;
                if flag != "idempotent" {
                    return Err(syn::Error::new_spanned(flag, "expected `idempotent`"));
                }
                true
            }
            None => false,
        };
        Ok(Options {
            method,
            url,
            output,
            policy,
            idempotent,
        })
    }
}

/// Where a field goes in the request, besides filling `{field}` in the URL.
enum Part {
    Json,
    Body(LitStr),
    Header(LitStr),
    Bearer,
}

fn part(attr: &syn::Attribute) -> syn::Result<Option<Part>> {
    let path = attr.path();
    Ok(Some(if path.is_ident("json") {
        Part::Json
    } else if path.is_ident("body") {
        Part::Body(attr.parse_args()?)
    } else if path.is_ident("header") {
        Part::Header(attr.parse_args()?)
    } else if path.is_ident("bearer") {
        Part::Bearer
    } else {
        return Ok(None);
    }))
}

/// The names a URL template fills in: every `{name}` and `{name:spec}`.
fn holes(url: &str) -> Vec<String> {
    url.split('{')
        .skip(1)
        .filter_map(|rest| rest.split_once('}'))
        .map(|(hole, _)| hole.split(':').next().unwrap_or_default().to_owned())
        .collect()
}

pub fn endpoint(options: Options, mut item: ItemStruct) -> syn::Result<TokenStream> {
    let Options {
        method,
        url,
        output,
        policy,
        idempotent,
    } = options;
    let Fields::Named(fields) = &mut item.fields else {
        return Err(syn::Error::new_spanned(
            &item,
            "an endpoint is a struct with named fields",
        ));
    };
    let mut parts = Vec::new();
    for field in &mut fields.named {
        let ident = field.ident.clone().expect("named field");
        let mut kept = Vec::new();
        for attr in std::mem::take(&mut field.attrs) {
            match part(&attr)? {
                Some(part) => parts.push((ident.clone(), part)),
                None => kept.push(attr),
            }
        }
        field.attrs = kept;
    }
    let holes = holes(&url.value());
    let filled: Vec<Ident> = fields
        .named
        .iter()
        .filter_map(|field| field.ident.clone())
        .filter(|ident| holes.contains(&ident.to_string()))
        .collect();
    let parts = parts.iter().map(|(field, part)| match part {
        Part::Json => quote!(.json(&self.#field)),
        Part::Body(kind) => quote! {
            .header("content-type", #kind)
            .body(::std::string::ToString::to_string(&self.#field))
        },
        Part::Header(name) => quote!(.header(#name, ::std::string::ToString::to_string(&self.#field))),
        Part::Bearer => quote!(.bearer_auth(&self.#field)),
    });
    let (output, decode) = match output {
        Some(output) => (quote!(#output), quote!(::streakbot_net::serde_json::from_slice(&body))),
        None => (quote!(::streakbot_net::Bytes), quote!(::std::result::Result::Ok(body))),
    };
    let idempotent = idempotent.then(|| {
        quote!(
            fn idempotent() -> bool {
                true
            }
        )
    });
    let name = &item.ident;
    let (generics, arguments, bounds) = item.generics.split_for_impl();
    Ok(quote! {
        #item

        impl #generics ::streakbot_net::Endpoint for #name #arguments #bounds {
            type Output = #output;
            const METHOD: ::streakbot_net::Method = ::streakbot_net::Method::#method;
            const POLICY: ::streakbot_net::Policy = #policy;

            fn request(&self, client: &::streakbot_net::Client) -> ::streakbot_net::RequestBuilder {
                let Self { #(#filled,)* .. } = self;
                client.request(Self::METHOD, ::std::format!(#url)) #(#parts)*
            }

            fn decode(body: ::streakbot_net::Bytes) -> ::streakbot_net::serde_json::Result<Self::Output> {
                #decode
            }

            #idempotent
        }
    })
}
