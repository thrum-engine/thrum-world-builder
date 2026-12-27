//! A single pair of relightable atlases covers the far stand. Geometry and
//! impostor share stable player-independent identities and projected sizes.
use crate::{Plant, Result};
use serde::Deserialize;
use std::sync::Arc;
use thrum_asset_gpu::{CrownImpostorBatch, CrownView, CrownViewTable, FoliageInstance};

#[derive(Deserialize)]
struct View {
    direction: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    extent_m: [f32; 2],
    depth_m: [f32; 2],
    tile: [u32; 4],
}
#[derive(Deserialize)]
struct Views {
    pivot_m: [f32; 3],
    atlas_extent_px: [u32; 2],
    views: Vec<View>,
    triangles: Vec<[u32; 3]>,
}
#[derive(Deserialize)]
pub struct Crown {
    species: String,
    colour: String,
    data: String,
    table: Views,
    bank: Option<[usize; 2]>,
    #[serde(default)]
    instances: Vec<Plant>,
    threshold: f32,
    transition: Option<(f32, f32)>,
    tint: [f32; 4],
    rough: f32,
    shadow: bool,
}
impl Crown {
    #[cfg(not(any(feature = "game-bridge", target_arch = "wasm32")))]
    pub fn has_bank(&self) -> bool {
        self.bank.is_some()
    }
    pub fn cook(self, plants: &[FoliageInstance]) -> Result<CrownImpostorBatch> {
        let views = self
            .table
            .views
            .into_iter()
            .map(|q| CrownView {
                direction: q.direction,
                right: q.right,
                up: q.up,
                extent_m: q.extent_m,
                depth_m: q.depth_m,
                tile: q.tile,
            })
            .collect();
        let table = CrownViewTable::new(
            self.table.pivot_m,
            self.table.atlas_extent_px,
            views,
            self.table.triangles,
        )?;
        let mut instances = Vec::new();
        if let Some([start, n]) = self.bank {
            let end = start.checked_add(n).ok_or("Crown range overflow")?;
            instances.extend_from_slice(plants.get(start..end).ok_or("Missing crown instances")?);
        }
        for row in self.instances {
            instances.push(FoliageInstance {
                id: row.key.parse()?,
                scale: row.scale,
                root: row.root,
                yaw_degrees: row.yaw,
            });
        }
        Ok(CrownImpostorBatch {
            species: self.species,
            colour_atlas: self.colour,
            data_atlas: self.data,
            view_table: Arc::new(table),
            instances,
            max_proj_px: self.threshold,
            hysteresis_px: 0.,
            transition_band_px: self.transition.unwrap_or((self.threshold, self.threshold)),
            colour_factor: self.tint,
            roughness: self.rough,
            wind: [1.6, 0.65],
            casts_shadows: self.shadow,
        })
    }
}
