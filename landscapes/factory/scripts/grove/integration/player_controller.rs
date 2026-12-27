//! The game's existing movement, marker and view model. Metres, +Y up.
use std::{sync::Arc, time::Duration};
use thrum_app::sky::Camera;
pub const EYE: f32 = 1.52;
pub const WALK_MPS: f32 = 1.65;
pub const SURVEY_PIN: [f32; 2] = [26., 16.];

pub trait Surface: Send + Sync {
    fn advance(&self, foot: [f32; 3], dx: f32, dz: f32) -> Option<[f32; 3]>;
}

pub struct Ranger {
    pub marker: [f32; 2],
    pub foot: [f32; 3],
    pub eye: f32,
    pub ticks: u32,
    pub metres: f32,
    pub contacts: u32,
    pub land: Arc<dyn Surface>,
    pub enabled: bool,
}
impl Ranger {
    pub fn look(&self) -> Camera {
        let [x, y, z] = self.foot;
        let [a, b] = self.marker;
        Camera::look_at([x, y + self.eye, z], [a, y + self.eye + 0.38, b], 63.)
    }
    pub fn update(&mut self, dt: Duration) {
        if !self.enabled {
            return;
        }
        self.ticks += 1;
        let [x, _, z] = self.foot;
        let [a, b] = self.marker;
        let step = dt.as_secs_f32() * WALK_MPS;
        let angle = (b - z).atan2(a - x);
        for bias in [0., 0.46, -0.46, 0.93, -0.93, 1.44, -1.44] {
            let (dz, dx) = (angle + bias).sin_cos();
            if let Some(next) = self.land.advance(self.foot, dx * step, dz * step) {
                self.metres += (next[0] - x).hypot(next[2] - z);
                self.foot = next;
                self.contacts += 1;
                return;
            }
        }
    }
}
