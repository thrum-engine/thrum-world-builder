//! The game supplies its compiled gravel chart. Keep it with the page
//! index so a retained recording can reconstruct every chip offline.
use serde::Deserialize;

pub const BASE: usize = 28;
pub const CLOSE: usize = 112;
pub const VERTICES: usize = 58;
pub const FACES: usize = BASE + CLOSE;

#[derive(Deserialize)]
pub(crate) struct Chart {
    version: u8,
    vertices: Vec<[f32; 10]>,
    coarse: Vec<u16>,
    fine: Vec<u16>,
}
impl Chart {
    pub fn valid(&self) -> bool {
        self.version == 1
            && self.vertices.len() == VERTICES
            && self.coarse.len() == 3 * BASE
            && self.fine.len() == 3 * CLOSE
            && self
                .fine
                .iter()
                .chain(&self.coarse)
                .all(|&i| (i as usize) < VERTICES)
            && self
                .vertices
                .iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() < 2.)
    }
    // Worst case over phase +/-0.5 and all height and width ratios.
    // The deformation interpolates between the flat midpoint and the
    // worn corner. Bound both endpoints, before rotation and slope.
    pub fn reach(&self) -> [f32; 2] {
        let mut radial = 0_f32;
        let mut rise = 0_f32;
        for &[x, y, z, nx, ny, nz, _, _, ax, az] in &self.vertices {
            let turn = (0.99998 - (nx * nx + ny * ny + nz * nz)).clamp(0., 0.54) * 0.425;
            for k in [0., turn] {
                let u = (x + nx * k).abs();
                let v = (z + nz * k).abs();
                let h = (y + ny * k).abs() + 0.16 * u + 0.265 * v;
                let w = (u + 0.5 * ax.abs() + 0.155 * h).hypot(v + 0.5 * az.abs() + 0.115 * h);
                radial = radial.max(w);
                rise = rise.max(h);
            }
        }
        [radial, rise]
    }

    pub fn buffers(&self) -> (Vec<[f32; 10]>, Vec<u16>) {
        (
            self.vertices.clone(),
            [self.coarse.as_slice(), self.fine.as_slice()].concat(),
        )
    }
}
