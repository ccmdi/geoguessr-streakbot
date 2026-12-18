/// A fieldless enum declared with the name each variant is written and read by: `Variant = "name"`. It gets `ALL`,
/// `as_str`, `Display`, and a `FromStr` that ignores case and surrounding space.
#[macro_export]
macro_rules! named {
    (
        $(#[$meta:meta])*
        $vis:vis enum $ty:ident { $($(#[$attr:meta])* $variant:ident = $name:expr),* $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        $vis enum $ty {
            $($(#[$attr])* $variant,)*
        }

        impl $ty {
            pub const ALL: [$ty; [$($name),*].len()] = [$($ty::$variant),*];

            pub fn as_str(self) -> &'static str {
                match self {
                    $($ty::$variant => $name,)*
                }
            }
        }

        impl ::std::fmt::Display for $ty {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl ::std::str::FromStr for $ty {
            type Err = ();

            fn from_str(text: &str) -> ::std::result::Result<$ty, ()> {
                let text = text.trim();
                $ty::ALL.into_iter().find(|value| value.as_str().eq_ignore_ascii_case(text)).ok_or(())
            }
        }
    };
}

/// Stores each `named!` type as its name.
#[macro_export]
macro_rules! sql_named {
    ($($ty:ident),* $(,)?) => {$(
        impl ::rusqlite::ToSql for $ty {
            fn to_sql(&self, assign: ::rusqlite::types::Assign) -> ::rusqlite::Result<()> {
                ::rusqlite::ToSql::to_sql(self.as_str(), assign)
            }
        }

        impl ::rusqlite::types::FromSql for $ty {
            fn column_result(value: ::rusqlite::types::ValueRef<'_>) -> ::rusqlite::types::FromSqlResult<Self> {
                let text = value.as_str()?;
                text.parse().map_err(|()| {
                    let unknown = format!("unknown {} {text}", stringify!($ty).to_lowercase());
                    ::rusqlite::types::FromSqlError::Other(unknown.into())
                })
            }
        }
    )*};
}
