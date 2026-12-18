//! China's map datums. Chinese services take positions in GCJ-02, an obfuscated offset of WGS-84, and Baidu adds
//! its own offset (BD-09) and its own Mercator projection (BD-09MC) on top.

use std::f64::consts::PI;

use streakbot_core::Coord;

/// `[longitude, latitude]` in degrees.
pub(super) type LngLat = [f64; 2];

const KRASOVSKY_A: f64 = 6_378_245.0;
const KRASOVSKY_EE: f64 = 0.006_693_421_622_965_943;
const BAIDU_PI: f64 = PI * 3000.0 / 180.0;

/// A WGS-84 coordinate in GCJ-02.
pub(super) fn gcj02(coord: &Coord) -> LngLat {
    let (lng, lat) = (coord.lng, coord.lat);
    let (x, y) = (lng - 105.0, lat - 35.0);
    let shift_lat = -100.0
        + 2.0 * x
        + 3.0 * y
        + 0.2 * y * y
        + 0.1 * x * y
        + 0.2 * x.abs().sqrt()
        + (20.0 * (6.0 * x * PI).sin() + 20.0 * (2.0 * x * PI).sin()) * 2.0 / 3.0
        + (20.0 * (y * PI).sin() + 40.0 * (y / 3.0 * PI).sin()) * 2.0 / 3.0
        + (160.0 * (y / 12.0 * PI).sin() + 320.0 * (y * PI / 30.0).sin()) * 2.0 / 3.0;
    let shift_lng = 300.0
        + x
        + 2.0 * y
        + 0.1 * x * x
        + 0.1 * x * y
        + 0.1 * x.abs().sqrt()
        + (20.0 * (6.0 * x * PI).sin() + 20.0 * (2.0 * x * PI).sin()) * 2.0 / 3.0
        + (20.0 * (x * PI).sin() + 40.0 * (x / 3.0 * PI).sin()) * 2.0 / 3.0
        + (150.0 * (x / 12.0 * PI).sin() + 300.0 * (x / 30.0 * PI).sin()) * 2.0 / 3.0;
    let radians = lat.to_radians();
    let magic = 1.0 - KRASOVSKY_EE * radians.sin().powi(2);
    let root = magic.sqrt();
    let dlat = shift_lat * 180.0 / ((KRASOVSKY_A * (1.0 - KRASOVSKY_EE)) / (magic * root) * PI);
    let dlng = shift_lng * 180.0 / (KRASOVSKY_A / root * radians.cos() * PI);
    [lng + dlng, lat + dlat]
}

/// A GCJ-02 position in BD-09.
pub(super) fn bd09([lng, lat]: LngLat) -> LngLat {
    let z = (lng * lng + lat * lat).sqrt() + 0.00002 * (lat * BAIDU_PI).sin();
    let theta = lat.atan2(lng) + 0.000003 * (lng * BAIDU_PI).cos();
    [z * theta.cos() + 0.0065, z * theta.sin() + 0.006]
}

/// The latitude bands of Baidu's Mercator polynomial, from the north, and each band's coefficients.
const BANDS: [(f64, [f64; 10]); 6] = [
    (
        75.0,
        [
            -0.0015702102444,
            111320.7020616939,
            1704480524535203.0,
            -10338987376042340.0,
            26112667856603880.0,
            -35149669176653700.0,
            26595700718403920.0,
            -10725012454188240.0,
            1800819912950474.0,
            82.5,
        ],
    ),
    (
        60.0,
        [
            0.0008277824516172526,
            111320.7020463578,
            647795574.6671607,
            -4082003173.641316,
            10774905663.51142,
            -15171875531.51559,
            12053065338.62167,
            -5124939663.577472,
            913311935.9512032,
            67.5,
        ],
    ),
    (
        45.0,
        [
            0.00337398766765,
            111320.7020202162,
            4481351.045890365,
            -23393751.19931662,
            79682215.47186455,
            -115964993.2797253,
            97236711.15602145,
            -43661946.33752821,
            8477230.501135234,
            52.5,
        ],
    ),
    (
        30.0,
        [
            0.00220636496208,
            111320.7020209128,
            51751.86112841131,
            3796837.749470245,
            992013.7397791013,
            -1221952.21711287,
            1340652.697009075,
            -620943.6990984312,
            144416.9293806241,
            37.5,
        ],
    ),
    (
        15.0,
        [
            -0.0003441963504368392,
            111320.7020576856,
            278.2353980772752,
            2485758.690035394,
            6070.750963243378,
            54821.18345352118,
            9540.606633304236,
            -2710.55326746645,
            1405.483844121726,
            22.5,
        ],
    ),
    (
        0.0,
        [
            -0.0003218135878613132,
            111320.7020701615,
            0.00369383431289,
            823725.6402795718,
            0.46104986909093,
            2351.343141331292,
            1.58060784298199,
            8.77738589078284,
            0.37238884252424,
            7.45,
        ],
    ),
];

/// A BD-09 position on Baidu's Mercator plane, in metres.
pub(super) fn bd09mc([lng, lat]: LngLat) -> [f64; 2] {
    let lat = lat.clamp(-74.0, 74.0);
    let (_, c) = BANDS
        .iter()
        .find(|(band, _)| lat.abs() >= *band)
        .expect("the last band starts at zero");
    let x = c[0] + c[1] * lng.abs();
    let t = lat.abs() / c[9];
    let y = (2..9).rev().fold(0.0, |sum, k| sum * t + c[k]);
    [x.copysign(lng), y.copysign(lat)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(got: [f64; 2], want: [f64; 2], tolerance: f64) {
        assert!(
            (got[0] - want[0]).abs() < tolerance && (got[1] - want[1]).abs() < tolerance,
            "{got:?} != {want:?}"
        );
    }

    #[test]
    fn tiananmen_lands_where_the_reference_libraries_put_it() {
        let gcj = gcj02(&Coord::new(39.906222, 116.391362));
        near(gcj, [116.397606, 39.907626], 2e-5);
        let bd = bd09(gcj);
        near(bd, [116.403980, 39.913969], 2e-5);
        near(bd09mc(bd), [12958172.72, 4825774.73], 3.0);
    }
}
