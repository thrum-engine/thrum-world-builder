//! The original game starts on a level test floor.
use super::{Result, Site, Surface};
use std::sync::Arc;
struct TestFloor;
impl Surface for TestFloor {
    fn advance(&self, foot: [f32; 3], dx: f32, dz: f32) -> Option<[f32; 3]> {
        Some([foot[0] + dx, 0., foot[2] + dz])
    }
}
pub(super) fn load(_base: &str, _id: &str) -> Result<Site> {
    Ok(Site {
        first: [16., 0., 14.],
        sun: [245., 10.],
        exposure: 0.,
        extent: [1280, 720],
        surface: Arc::new(TestFloor),
        scenery: Box::new(|game| {
            Ok((
                game.with_ground(Some([0.24, 0.22, 0.21])),
                Box::new(|| serde_json::Value::Null),
            ))
        }),
    })
}
