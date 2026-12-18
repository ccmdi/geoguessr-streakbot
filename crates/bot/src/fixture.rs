use std::path::Path;

use streakbot_core::Maps;

/// The maps the bot ships with.
pub fn maps() -> Maps {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Maps::load(&repo.join("maps.toml"), &repo.join("presets")).unwrap()
}
