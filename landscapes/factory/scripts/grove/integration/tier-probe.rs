// Compile the engine's own tier index in a temporary directory. Supply the
// projected pixel size directly so the crossover and root-sink calculation
// can be checked independently of matrices, wind and frustum culling.
#![allow(dead_code)]
mod tiers;
use tiers::{TierIndex, TierSource};

#[derive(Clone, Copy, Debug)]
struct FoliageInstance {
    id: u64,
    root: [f32; 3],
    scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FoliageDetailBand {
    crown_height_m: f32,
    crown_pivot_y_m: f32,
    min_proj_px: f32,
    max_proj_px: f32,
    hysteresis_px: f32,
}

#[derive(Clone, Copy)]
struct RadialView(f32);

impl RadialView {
    fn projected_px(self, _: [f32; 3], _: f32, _: f32) -> Option<f32> {
        Some(self.0)
    }
}

fn main() {
    let plants: Vec<_> = (0..13_u64)
        .map(|i| FoliageInstance {
            id: i.wrapping_mul(12345678901234567891),
            root: [i as f32, 0., 0.],
            scale: 1.,
        })
        .collect();
    for (case, limits) in [
        [72., 40., 12.],
        [50., 47., 26.],
        [86., 42., 20.],
        [86., 42., 20.],
    ]
        .iter()
        .enumerate()
    {
        let mut batches = Vec::new();
        let mut upper = f32::INFINITY;
        let counts = if case == 3 { [7, 9, 11] } else { [7, 9, 13] };
        for (&min, n) in limits.iter().zip(counts) {
            batches.push((
                &plants[..n],
                TierSource::Geometry {
                    band: FoliageDetailBand {
                        crown_height_m: 3.,
                        crown_pivot_y_m: 0.5,
                        max_proj_px: upper,
                        min_proj_px: min,
                        hysteresis_px: 0.,
                    },
                    crossover_px: None,
                    dispersion: None,
                },
            ));
            upper = min;
        }
        if case >= 2 {
            let half = if case == 3 { 0.075 * upper } else { 0. };
            batches.push((
                &plants[..],
                TierSource::Impostor {
                    max_proj_px: upper + half,
                    hysteresis_px: 0.,
                    transition_band_px: (upper - half, upper + half),
                    crown_height_m: 3.,
                    crown_pivot_y_m: 0.5,
                },
            ));
        }
        let (index, groups) = TierIndex::build(batches).unwrap();
        for (level, group) in groups.iter().enumerate() {
            for (slot, &plant) in group.iter().enumerate() {
                for i in 0..800 {
                    let px = (i as f32 + 0.41) * 0.125;
                    let view = Some(RadialView(px));
                    let (_, c) = index.cover_for_view(view, plant, false);
                    println!(
                        "{case} {level} {slot} {px} {} {} {} {}",
                        u8::from(c.admitted), c.lo, c.hi, c.sink
                    );
                }
            }
        }
    }
}
