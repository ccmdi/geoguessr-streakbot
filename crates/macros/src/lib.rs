mod command;
mod endpoint;
mod record;

use proc_macro::TokenStream;
use syn::{DeriveInput, ItemFn, ItemStruct, parse_macro_input};

/// A struct read from a query row: one field per selected column, in order.
#[proc_macro_derive(Row)]
pub fn derive_row(input: TokenStream) -> TokenStream {
    record::row(parse_macro_input!(input as DeriveInput))
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// A struct that is a table: `#[record(table = "name", unique(a, b), index(a, b))]`, its `#[key]` fields the primary
/// key (an `Option` key is assigned on insert), and `#[refers(Type)]` a foreign key to another record's key. Its fields
/// are the columns, in order.
#[proc_macro_derive(Record, attributes(record, key, refers))]
pub fn derive_record(input: TokenStream) -> TokenStream {
    record::record(parse_macro_input!(input as DeriveInput))
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// A prefix command that ignores spare words and registers itself:
/// `#[command(name = "5k", alias(a, b), cooldown = user(1s) | channel(30s), admin | moderator, parent = stats)]`.
#[proc_macro_attribute]
pub fn command(options: TokenStream, item: TokenStream) -> TokenStream {
    command::command(
        parse_macro_input!(options as command::Options),
        parse_macro_input!(item as ItemFn),
    )
    .into()
}

/// A typed outside call run by `streakbot-net`: `#[endpoint(GET "https://host/{field}" -> Output, policy = POLICY)]`
/// on a struct whose fields fill the URL's holes or, marked `#[json]`, `#[body("content/type")]`, `#[header("name")]`
/// or `#[bearer]`, the rest of the request. Without `-> Output` the answer is its bytes, else its JSON. A trailing
/// `, idempotent` lets a call that only reads be retried whatever its method.
#[proc_macro_attribute]
pub fn endpoint(options: TokenStream, item: TokenStream) -> TokenStream {
    endpoint::endpoint(
        parse_macro_input!(options as endpoint::Options),
        parse_macro_input!(item as ItemStruct),
    )
    .unwrap_or_else(syn::Error::into_compile_error)
    .into()
}
