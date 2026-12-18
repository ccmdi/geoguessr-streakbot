/// Every street-level imagery service the bot renders, declared once: hands `name: Type` pairs to `$callback!`.
#[macro_export]
macro_rules! providers {
    ($callback:ident) => {
        $callback! {
            google: Google,
            yandex: Yandex,
            baidu: Baidu,
            tencent: Tencent,
            kakao: Kakao,
        }
    };
}

macro_rules! provider {
    ($($name:ident: $kind:ident),* $(,)?) => {
        crate::named! {
            /// A street-level imagery service. Config and storage name it in lowercase.
            #[derive(serde::Serialize, serde::Deserialize)]
            #[serde(rename_all = "lowercase")]
            pub enum Provider {
                $($kind = stringify!($name),)*
            }
        }
    };
}

providers!(provider);

#[cfg(feature = "sql")]
crate::sql_named!(Provider);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_names_round_trip() {
        for provider in Provider::ALL {
            assert_eq!(provider.to_string().parse::<Provider>(), Ok(provider));
            assert_eq!(serde_json::to_value(provider).unwrap(), provider.as_str());
        }
        assert_eq!("YANDEX".parse(), Ok(Provider::Yandex));
        assert_eq!("Bingo".parse::<Provider>(), Err(()));
    }
}
