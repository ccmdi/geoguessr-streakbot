crate::named! {
    /// How a round is shown: NMPZ is a still image, NM is a rotating animation.
    #[derive(Default, serde::Serialize, serde::Deserialize)]
    #[serde(rename_all = "lowercase")]
    pub enum Mode {
        Nm = "nm",
        #[default]
        Nmpz = "nmpz",
    }
}

#[cfg(feature = "sql")]
crate::sql_named!(Mode);
