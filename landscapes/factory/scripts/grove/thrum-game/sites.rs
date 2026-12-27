//! Optional game-side adapter for a verified cell of placed sites.
//! The caller owns page lifetime, owner IDs, tags, state and movement.
use super::Ground;
use serde::Deserialize;
use thrum_core::profile::Number;
use thrum_npc::{Pose, Spot, SpotTag};
use thrum_sim3d::Vector3;

#[derive(Debug, Deserialize)]
pub struct Access {
    pub from: [f32; 3],
    pub target: [f32; 3],
    pub depth: f32,
}

#[derive(Debug, Deserialize)]
pub struct Site {
    pub id: String,
    /// Single-asset layers default to the asset in their index.
    pub asset: Option<String>,
    pub layer: Option<String>,
    pub radius: Option<f32>,
    /// Stable source ID. This is a relationship, not a loaded entity handle.
    pub parent: Option<String>,
    /// Metres from this site's centre to the nearest point of the parent footprint.
    pub distance: Option<f32>,
    /// Optional soft preference score. All mandatory filters have passed.
    pub suitability: Option<f32>,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32,
    pub normal: [f32; 3],
    pub access: Option<Access>,
}

fn vector([x, y, z]: [f32; 3]) -> Vector3 {
    Vector3::new(Number::literal(x), Number::literal(y), Number::literal(z))
}

impl Site {
    /// Check a standing position against the host's *actual* movement surface.
    /// A water interaction also requires the approach to work in both directions
    /// and the target to be wet in this build. A local test cannot certify a route
    /// from every point in the world.
    pub fn supported(&self, ground: &Ground) -> Option<[f32; 3]> {
        let feet = ground.support(self.x, self.z)?;
        if !self.y.is_finite() || (feet[1] - self.y).abs() > 0.001 {
            return None;
        }
        if let Some(Access {
            from: [u, h, v],
            target: [x, y, z],
            depth,
        }) = self.access
        {
            let at = ground.support(u, v)?;
            let water = ground.water_depth(x, z)?;
            if ![h, y, depth].iter().all(|n| n.is_finite())
                || water <= 0.0
                || depth <= 0.0
                || (water - depth).abs() > 0.001
                || (ground.height(x, z)? + water - y).abs() > 0.001
                || (at[1] - h).abs() > 0.001
                || ground.water_depth(u, v)? > 0.0
                || ground.water_depth(self.x, self.z)? > 0.0
            {
                return None;
            }
            ground.advance(at, self.x - u, self.z - v)?;
            ground.advance(feet, u - self.x, v - self.z)?;
        }
        Some(feet)
    }

    /// Sites face from -Z toward +X. Supply the game's own meaning for the spot.
    pub fn spot(&self, ground: &Ground, tag: SpotTag) -> Option<(Pose, Spot)> {
        let foot = self.supported(ground)?;
        if !self.yaw.is_finite() || tag.0 == 0 {
            return None;
        }
        let (sin, cos) = self.yaw.to_radians().sin_cos();
        // Keep authored water directions in the data. A runtime never has to
        // search for water again just to work out which way the spot faces.
        let facing = match self.access {
            Some(Access {
                target: [x, _, z], ..
            }) => {
                let (dx, dz) = (x - self.x, z - self.z);
                let d = dx.hypot(dz);
                if d < 0.001 || (dx * sin - dz * cos) < d * 0.999 {
                    return None;
                }
                vector([dx, 0.0, dz])
            }
            None => vector([sin, 0.0, -cos]),
        };
        let pose = Pose {
            place: vector(foot),
            facing,
        };
        Some((pose, Spot::at(Vector3::ZERO, tag)))
    }
}
