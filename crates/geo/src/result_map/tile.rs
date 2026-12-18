use std::fmt;

use streakbot_net::{Policy, endpoint};

/// The CSS size of a map tile; Google draws each at [`SCALE`] times as many pixels.
pub const SIZE: u32 = 256;
/// The pixel ratio tiles are requested at, as a 2x display asks.
pub const SCALE: u32 = 2;

pub(super) const TILES: Policy = Policy {
    name: "Roadmap tiles",
    inflight: 16,
    attempts: 2,
    backoff: std::time::Duration::from_millis(300),
    retry_on: streakbot_net::TRANSIENT,
    timeout: std::time::Duration::from_secs(4),
};

/// One raster tile of Google's map, its `pb` parameter already form-encoded.
#[endpoint(GET "https://maps.googleapis.com/maps/vt?pb={pb}", policy = TILES)]
pub(super) struct MapTile {
    pb: String,
}

/// A tile's place in the Web Mercator pyramid. Columns wrap around the world; rows outside it do not exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileXY {
    pub zoom: u8,
    pub x: i64,
    pub y: i64,
}

/// The raster layers stacked for the roadmap: the basemap without labels or borders, and the labels and borders alone
/// on top.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileLayer {
    Roadmap,
    Labels,
}

impl TileLayer {
    pub const STACK: [TileLayer; 2] = [TileLayer::Roadmap, TileLayer::Labels];

    /// The styles a layer is drawn with: the roadmap without labels or borders, or those alone.
    fn styles(self) -> &'static [Style] {
        const ROADMAP: [Style; 2] = [
            Style::element(LABELS).visible(false),
            Style::element(GEOMETRY_STROKE).feature(ADMINISTRATIVE).visible(false),
        ];
        const LABELLED: [Style; 3] = [
            Style::element(GEOMETRY).visible(false),
            Style::element(GEOMETRY_STROKE).feature(ADMINISTRATIVE).visible(true),
            Style::element(LABELS).visible(true),
        ];
        match self {
            TileLayer::Roadmap => &ROADMAP,
            TileLayer::Labels => &LABELLED,
        }
    }

    /// The `pb` parameter for `tile`: its place, the roadmap layer, the language and stylers, and the pixel ratio.
    fn pb(self, tile: TileXY) -> String {
        let span = 1_i64 << tile.zoom;
        let styles = self.styles().iter().map(Style::to_string).collect::<Vec<_>>().join(",");
        let config = [
            Field::Msg(
                1,
                vec![Field::Msg(
                    1,
                    vec![
                        Field::Int(1, tile.zoom.into()),
                        Field::Int(2, tile.x.rem_euclid(span)),
                        Field::Int(3, tile.y),
                        Field::Int(4, SIZE.into()),
                    ],
                )],
            ),
            Field::Msg(2, vec![Field::Enum(1, ROADMAP_LAYER), Field::Str(2, "m".into())]),
            Field::Msg(
                3,
                vec![
                    Field::Str(2, "en".into()),
                    Field::Str(3, "US".into()),
                    Field::Enum(5, CURRENT_STYLE_FLAG),
                    styler(BASEMAP, &[("set", Some("Roadmap"))]),
                    styler(SMARTMAPS, &[("smartmaps", None)]),
                    styler(STYLERS, &[("styles", Some(&styles))]),
                ],
            ),
            Field::Msg(5, vec![Field::Float(5, SCALE.into())]),
        ];
        let mut out = Vec::new();
        config.iter().for_each(|field| field.write(&mut out));
        format!("!{}", out.join("!"))
    }

    /// The request for `tile`.
    pub(super) fn tile(self, tile: TileXY) -> MapTile {
        MapTile {
            pb: form_urlencoded::byte_serialize(self.pb(tile).as_bytes()).collect(),
        }
    }
}

const ROADMAP_LAYER: i64 = 0;
const CURRENT_STYLE_FLAG: i64 = 1105;
const BASEMAP: i64 = 68;
const SMARTMAPS: i64 = 37;
const STYLERS: i64 = 26;
const ADMINISTRATIVE: u16 = 1;
const GEOMETRY: &str = "g";
const GEOMETRY_STROKE: &str = "g.s";
const LABELS: &str = "l";

/// A `{type, params}` styler of the options message: field 12, its params key-value messages.
fn styler(kind: i64, params: &[(&str, Option<&str>)]) -> Field {
    let params = params.iter().map(|(key, value)| {
        let value = value.map(|value| Field::Str(2, value.to_owned()));
        Field::Msg(2, [Field::Str(1, (*key).to_owned())].into_iter().chain(value).collect())
    });
    Field::Msg(12, [Field::Enum(1, kind)].into_iter().chain(params).collect())
}

/// One Maps style rule, as `serializeStyles` writes it: `s.t:{feature}|s.e:{element}|p.v:{on|off}`.
struct Style {
    feature: Option<u16>,
    element: &'static str,
    visible: bool,
}

impl Style {
    const fn element(element: &'static str) -> Style {
        Style {
            feature: None,
            element,
            visible: true,
        }
    }

    const fn feature(self, feature: u16) -> Style {
        Style {
            feature: Some(feature),
            ..self
        }
    }

    const fn visible(self, visible: bool) -> Style {
        Style { visible, ..self }
    }
}

impl fmt::Display for Style {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(feature) = self.feature {
            write!(f, "s.t:{feature}|")?;
        }
        let visibility = if self.visible { "on" } else { "off" };
        write!(f, "s.e:{}|p.v:{visibility}", self.element)
    }
}

/// One field of the protobuf message Google's `pb` parameter spells out: `{number}{type}{value}`, a message as
/// `{number}m{count}` followed by every entry it holds. An empty message is left out.
enum Field {
    Int(u8, i64),
    Enum(u8, i64),
    Float(u8, f64),
    Str(u8, String),
    Msg(u8, Vec<Field>),
}

impl Field {
    fn write(&self, out: &mut Vec<String>) {
        match self {
            Field::Int(number, value) => out.push(format!("{number}i{value}")),
            Field::Enum(number, value) => out.push(format!("{number}e{value}")),
            Field::Float(number, value) => out.push(format!("{number}f{value}")),
            Field::Str(number, value) => out.push(format!("{number}s{}", escaped(value))),
            Field::Msg(number, fields) => {
                let start = out.len();
                out.push(String::new());
                fields.iter().for_each(|field| field.write(out));
                match out.len() - start - 1 {
                    0 => drop(out.pop()),
                    count => out[start] = format!("{number}m{count}"),
                }
            }
        }
    }
}

/// `!` and `*` are the format's own marks, so a string writes them as `*21` and `*2A`.
fn escaped(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '!' | '*' => format!("*{:X}", c as u32),
            c => c.to_string(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use streakbot_net::{Client, Endpoint};

    use super::*;

    fn url(layer: TileLayer, tile: TileXY) -> String {
        let request = layer.tile(tile).request(&Client::new()).build().unwrap();
        request.url().to_string()
    }

    #[test]
    fn tile_urls_carry_the_place_and_the_styles_of_each_layer() {
        let tile = TileXY { zoom: 5, x: 19, y: 9 };
        assert_eq!(
            url(TileLayer::Roadmap, tile),
            "https://maps.googleapis.com/maps/vt?pb=%211m5%211m4%211i5%212i19%213i9%214i256%212m2%211e0%212sm\
             %213m17%212sen%213sUS%215e1105%2112m4%211e68%212m2%211sset%212sRoadmap%2112m3%211e37%212m1\
             %211ssmartmaps%2112m4%211e26%212m2%211sstyles%212ss.e%3Al%7Cp.v%3Aoff%2Cs.t%3A1%7Cs.e%3Ag.s\
             %7Cp.v%3Aoff%215m1%215f2"
        );
        assert_eq!(
            TileLayer::Labels.pb(tile),
            "!1m5!1m4!1i5!2i19!3i9!4i256!2m2!1e0!2sm!3m17!2sen!3sUS!5e1105!12m4!1e68!2m2!1sset!2sRoadmap\
             !12m3!1e37!2m1!1ssmartmaps!12m4!1e26!2m2!1sstyles\
             !2ss.e:g|p.v:off,s.t:1|s.e:g.s|p.v:on,s.e:l|p.v:on!5m1!5f2"
        );
    }

    #[test]
    fn columns_wrap_around_the_world() {
        let at = |x| TileLayer::Roadmap.pb(TileXY { zoom: 2, x, y: 1 });
        assert_eq!(at(-1), at(3));
        assert_eq!(at(5), at(1));
        assert!(at(-1).starts_with("!1m5!1m4!1i2!2i3!3i1!4i256!"));
    }

    #[test]
    fn strings_escape_the_format_marks_and_empty_messages_vanish() {
        let mut out = Vec::new();
        Field::Msg(4, vec![Field::Str(1, "a!b*c".into()), Field::Msg(2, vec![])]).write(&mut out);
        assert_eq!(out, ["4m1", "1sa*21b*2Ac"]);
    }
}
