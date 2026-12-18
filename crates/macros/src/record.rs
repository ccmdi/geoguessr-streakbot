use proc_macro2::TokenStream;
use quote::quote;
use syn::punctuated::Punctuated;
use syn::{Data, DeriveInput, Fields, Ident, LitStr, Token, Type};

struct Field {
    ident: Ident,
    ty: Type,
    key: bool,
    refers: Option<Type>,
}

impl Field {
    fn column(&self) -> String {
        self.ident.to_string()
    }

    /// The type a key is looked up by: an `Option<T>` key is assigned on insert, so it is found by its `T`.
    fn lookup(&self) -> &Type {
        let Type::Path(path) = &self.ty else { return &self.ty };
        let Some(last) = path.path.segments.last() else {
            return &self.ty;
        };
        match &last.arguments {
            syn::PathArguments::AngleBracketed(args) if last.ident == "Option" => match args.args.first() {
                Some(syn::GenericArgument::Type(inner)) => inner,
                _ => &self.ty,
            },
            _ => &self.ty,
        }
    }
}

fn fields(input: &DeriveInput) -> syn::Result<Vec<Field>> {
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(input, "rows are structs"));
    };
    let Fields::Named(named) = &data.fields else {
        return Err(syn::Error::new_spanned(input, "row fields are named columns"));
    };
    named
        .named
        .iter()
        .map(|field| {
            let mut column = Field {
                ident: field.ident.clone().expect("named field"),
                ty: field.ty.clone(),
                key: false,
                refers: None,
            };
            for attr in &field.attrs {
                if attr.path().is_ident("key") {
                    column.key = true;
                } else if attr.path().is_ident("refers") {
                    column.refers = Some(attr.parse_args()?);
                }
            }
            Ok(column)
        })
        .collect()
}

fn row_impl(name: &Ident, fields: &[Field]) -> TokenStream {
    let reads = fields.iter().enumerate().map(|(index, field)| {
        let ident = &field.ident;
        quote!(#ident: row.get(#index)?)
    });
    quote! {
        impl ::streakbot_store::Row for #name {
            fn from_row(
                row: &::streakbot_store::rusqlite::Row<'_>,
            ) -> ::streakbot_store::rusqlite::Result<Self> {
                ::std::result::Result::Ok(Self { #(#reads),* })
            }
        }
    }
}

pub fn row(input: DeriveInput) -> syn::Result<TokenStream> {
    Ok(row_impl(&input.ident, &fields(&input)?))
}

/// `#[record(table = "name", unique(a, b), index(a, b), ...)]`
struct Options {
    table: LitStr,
    unique: Vec<Ident>,
    indexes: Vec<Vec<Ident>>,
}

fn columns(input: syn::parse::ParseStream) -> syn::Result<Vec<Ident>> {
    let content;
    syn::parenthesized!(content in input);
    Ok(Punctuated::<Ident, Token![,]>::parse_terminated(&content)?
        .into_iter()
        .collect())
}

impl Options {
    fn of(input: &DeriveInput) -> syn::Result<Options> {
        let mut table = None;
        let mut unique = Vec::new();
        let mut indexes = Vec::new();
        for attr in input.attrs.iter().filter(|attr| attr.path().is_ident("record")) {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("table") {
                    table = Some(meta.value()?.parse()?);
                } else if meta.path.is_ident("unique") {
                    unique = columns(meta.input)?;
                } else if meta.path.is_ident("index") {
                    indexes.push(columns(meta.input)?);
                } else {
                    return Err(meta.error("expected `table = \"...\"`, `unique(...)` or `index(...)`"));
                }
                Ok(())
            })?;
        }
        let table = table.ok_or_else(|| syn::Error::new_spanned(&input.ident, "missing #[record(table = \"...\")]"))?;
        Ok(Options { table, unique, indexes })
    }
}

pub fn record(input: DeriveInput) -> syn::Result<TokenStream> {
    let Options { table, unique, indexes } = Options::of(&input)?;
    let fields = fields(&input)?;
    let name = &input.ident;
    let keys: Vec<&Field> = fields.iter().filter(|field| field.key).collect();
    if keys.is_empty() {
        return Err(syn::Error::new_spanned(name, "a record needs a #[key] field"));
    }
    for column in indexes.iter().flatten().chain(&unique) {
        if !fields.iter().any(|field| field.ident == *column) {
            return Err(syn::Error::new_spanned(column, "no such column"));
        }
    }

    let table_name = table.value();
    let columns: Vec<String> = fields.iter().map(Field::column).collect();
    let listed = columns.join(", ");
    let slots = (1..=columns.len())
        .map(|n| format!("?{n}"))
        .collect::<Vec<_>>()
        .join(", ");
    let insert = format!("INSERT INTO {table_name} ({listed}) VALUES ({slots})");
    let target: Vec<String> = match unique.is_empty() {
        true => keys.iter().map(|key| key.column()).collect(),
        false => unique.iter().map(Ident::to_string).collect(),
    };
    let updates: Vec<String> = fields
        .iter()
        .filter(|field| !field.key && !target.contains(&field.column()))
        .map(|field| format!("{0} = excluded.{0}", field.column()))
        .collect();
    let updates = match updates.is_empty() {
        true => format!("{0} = excluded.{0}", target[0]),
        false => updates.join(", "),
    };
    let put = format!(
        "{insert} ON CONFLICT ({}) DO UPDATE SET {updates} RETURNING rowid",
        target.join(", ")
    );
    let matched = keys
        .iter()
        .enumerate()
        .map(|(index, key)| format!("{} = ?{}", key.column(), index + 1))
        .collect::<Vec<_>>()
        .join(" AND ");
    let select = format!("SELECT {listed} FROM {table_name} WHERE {matched}");

    let (key_type, key_values) = match keys.as_slice() {
        [key] => {
            let ty = key.lookup();
            (
                quote!(#ty),
                quote!(::std::vec![key as &dyn ::streakbot_store::rusqlite::ToSql]),
            )
        }
        keys => {
            let types = keys.iter().map(|key| key.lookup());
            let positions = (0..keys.len()).map(syn::Index::from);
            (
                quote!((#(#types),*)),
                quote!(::std::vec![#(&key.#positions as &dyn ::streakbot_store::rusqlite::ToSql),*]),
            )
        }
    };
    let column_specs = fields.iter().map(|field| {
        let (column, ty, key) = (field.column(), &field.ty, field.key);
        let refers = match &field.refers {
            Some(target) => quote!(::std::option::Option::Some(&<#target as ::streakbot_store::Record>::TABLE)),
            None => quote!(::std::option::Option::None),
        };
        quote! {
            ::streakbot_store::Column {
                name: #column,
                sql_type: <#ty as ::streakbot_store::SqlType>::NAME,
                nullable: <#ty as ::streakbot_store::SqlType>::NULLABLE,
                key: #key,
                refers: #refers,
            }
        }
    });
    let unique = unique.iter().map(Ident::to_string);
    let index_specs = indexes.iter().map(|columns| {
        let names = columns.iter().map(Ident::to_string);
        quote!(&[#(#names),*])
    });
    let values = fields.iter().map(|field| &field.ident);
    let row = row_impl(name, &fields);

    Ok(quote! {
        #row

        impl ::streakbot_store::Record for #name {
            type Key = #key_type;
            const TABLE: ::streakbot_store::Table = ::streakbot_store::Table {
                name: #table_name,
                columns: &[#(#column_specs),*],
                unique: &[#(#unique),*],
                indexes: &[#(#index_specs),*],
            };
            const INSERT: &'static str = #insert;
            const PUT: &'static str = #put;
            const SELECT: &'static str = #select;

            fn values(&self) -> ::std::vec::Vec<&dyn ::streakbot_store::rusqlite::ToSql> {
                ::std::vec![#(&self.#values as &dyn ::streakbot_store::rusqlite::ToSql),*]
            }

            fn key(key: &Self::Key) -> ::std::vec::Vec<&dyn ::streakbot_store::rusqlite::ToSql> {
                #key_values
            }
        }
    })
}
