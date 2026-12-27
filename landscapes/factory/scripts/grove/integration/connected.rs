//! The only integration in this game, besides declaring the local dependency.
use super::{
    Result, Site, Surface,
    player_controller::{EYE, WALK_MPS},
};
use grove_worlds::{Environment, Ground};
use std::sync::Arc;

impl Surface for Ground {
    fn advance(&self, foot: [f32; 3], dx: f32, dz: f32) -> Option<[f32; 3]> {
        Ground::advance(self, foot, dx, dz)
    }
}
pub(super) fn load(base: &str, id: &str) -> Result<Site> {
    let env = Environment::open(base, id)?;
    let [x, _, z] = env.eye();
    let first = env.ground().support(x, z).ok_or("Cannot stand at spawn")?;
    if env.ground().eye_height() != EYE || env.ground().walk_speed() != WALK_MPS {
        return Err("The world profile disagrees with the ranger".into());
    }
    let sun = env.sun();
    let exposure = env.exposure();
    let lights = env.local_lights();
    let extent = env.extent();
    let (surface, scenery) = env.split();
    Ok(Site {
        first,
        sun,
        exposure,
        extent,
        surface: Arc::new(surface),
        scenery: Box::new(move |game| {
            let (game, observer) = scenery.attach(game.with_local_lights(lights))?;
            Ok((game, Box::new(move || observer.report())))
        }),
    })
}
