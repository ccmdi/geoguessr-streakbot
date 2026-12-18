use proc_macro2::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{FnArg, Ident, ItemFn, Lit, LitStr, Token, parenthesized};

/// `#[command(name = "5k", alias(a, b), cooldown = user(1s), admin, parent = stats)]`
#[derive(Default)]
pub struct Options {
    name: Option<LitStr>,
    aliases: Vec<String>,
    cooldown: Option<(Ident, u64)>,
    gate: Option<Gate>,
    parent: Option<Ident>,
}

/// Who may run the command beyond everyone.
enum Gate {
    Admin,
    Moderator,
}

impl Parse for Options {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut options = Options::default();
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" => {
                    input.parse::<Token![=]>()?;
                    options.name = Some(input.parse()?);
                }
                "alias" => {
                    let content;
                    parenthesized!(content in input);
                    options.aliases = Punctuated::<Alias, Token![,]>::parse_terminated(&content)?
                        .into_iter()
                        .map(|alias| alias.0)
                        .collect();
                }
                "cooldown" => {
                    input.parse::<Token![=]>()?;
                    let bucket: Ident = input.parse()?;
                    if bucket != "user" && bucket != "channel" {
                        return Err(syn::Error::new_spanned(
                            bucket,
                            "a cooldown is `user(..)` or `channel(..)`",
                        ));
                    }
                    let content;
                    parenthesized!(content in input);
                    options.cooldown = Some((bucket, millis(&content.parse()?)?));
                }
                "admin" => options.gate = Some(Gate::Admin),
                "moderator" => options.gate = Some(Gate::Moderator),
                "parent" => {
                    input.parse::<Token![=]>()?;
                    options.parent = Some(input.parse()?);
                }
                _ => return Err(syn::Error::new_spanned(key, "unknown command option")),
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(options)
    }
}

/// An alias, written as a bare word or a string.
struct Alias(String);

impl Parse for Alias {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        if input.peek(LitStr) {
            return Ok(Alias(input.parse::<LitStr>()?.value()));
        }
        Ok(Alias(input.parse::<Ident>()?.to_string()))
    }
}

/// A duration written in seconds, like `1s` or `0.5s`, in milliseconds.
fn millis(literal: &Lit) -> syn::Result<u64> {
    let (digits, suffix) = match literal {
        Lit::Int(int) => (int.base10_digits(), int.suffix()),
        Lit::Float(float) => (float.base10_digits(), float.suffix()),
        _ => ("", ""),
    };
    match (digits.parse::<f64>(), suffix) {
        (Ok(seconds), "s") => Ok((seconds * 1000.0).round() as u64),
        _ => Err(syn::Error::new_spanned(
            literal,
            "expected seconds, like `1s` or `0.5s`",
        )),
    }
}

pub fn command(options: Options, item: ItemFn) -> TokenStream {
    let ident = &item.sig.ident;
    let mut poise = vec![quote!(prefix_command)];
    let swallows = item.sig.inputs.iter().any(|input| match input {
        FnArg::Typed(typed) => typed.attrs.iter().any(|attr| attr.path().is_ident("rest")),
        FnArg::Receiver(_) => false,
    });
    if !swallows {
        poise.push(quote!(discard_spare_arguments));
    }
    if let Some(name) = &options.name {
        poise.push(quote!(rename = #name));
    }
    if !options.aliases.is_empty() {
        let aliases = &options.aliases;
        poise.push(quote!(aliases(#(#aliases),*)));
    }
    if let Some((bucket, millis)) = &options.cooldown {
        let cooldown = format!("crate::cooldown::Cooldown::{bucket}(::std::time::Duration::from_millis({millis}))");
        poise.push(quote!(custom_data = #cooldown));
    }
    match options.gate {
        Some(Gate::Admin) => poise.push(quote!(required_permissions = "ADMINISTRATOR")),
        Some(Gate::Moderator) => poise.push(quote!(check = "crate::access::moderator")),
        None => {}
    }
    let name = ident.to_string();
    let (parent, parent_exists) = match &options.parent {
        Some(parent) => {
            let path = parent.to_string();
            (
                quote!(::std::option::Option::Some(
                    ::std::concat!(::std::module_path!(), "::", #path)
                )),
                quote!(const _: () = { let _ = #parent; };),
            )
        }
        None => (quote!(::std::option::Option::None), quote!()),
    };
    quote! {
        #[::poise::command(#(#poise),*)]
        #item

        #parent_exists

        ::inventory::submit! {
            crate::commands::Registered {
                path: ::std::concat!(::std::module_path!(), "::", #name),
                parent: #parent,
                build: #ident,
            }
        }
    }
}
