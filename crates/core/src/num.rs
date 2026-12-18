use std::fmt;

/// A whole number of any size printed with commas between thousands: `12,345`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thousands<T>(pub T);

impl<T: fmt::Display> fmt::Display for Thousands<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = format!("{:.0}", self.0);
        let (sign, digits) = text
            .strip_prefix('-')
            .map_or(("", text.as_str()), |digits| ("-", digits));
        let grouped = digits
            .as_bytes()
            .rchunks(3)
            .rev()
            .map(|chunk| std::str::from_utf8(chunk).unwrap_or_default())
            .collect::<Vec<_>>()
            .join(",");
        write!(f, "{sign}{grouped}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_thousands_with_commas() {
        assert_eq!(Thousands(0).to_string(), "0");
        assert_eq!(Thousands(999).to_string(), "999");
        assert_eq!(Thousands(12345).to_string(), "12,345");
        assert_eq!(Thousands(-1234567).to_string(), "-1,234,567");
        assert_eq!(Thousands(i64::MIN).to_string(), "-9,223,372,036,854,775,808");
        assert_eq!(Thousands(1e3_f64).to_string(), "1,000");
        assert_eq!(Thousands(2_f64.powi(70)).to_string(), "1,180,591,620,717,411,303,424");
    }
}
