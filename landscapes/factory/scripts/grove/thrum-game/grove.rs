//! A regular game-owned cooked contribution. Pin its published assets,
//! share environmental wind across batches and observe what was submitted.
use crate::{Assets, ContentStatus, MeshPlacement, Result, SkyGame};
use serde::Deserialize;
use thrum_asset_gpu::{
    CookedAssets, CookedConfig, CookedDrawPath, FoliageWind, MaterialHook, MaterialOutcome,
};

#[derive(Deserialize)]
pub struct Uplands {
    frame: [f32; 4],
    above: f32,
    bands: f32,
    fracture: f32,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct Profile {
    pub indexed: bool,
    pub detail: bool,
    pub packed: bool,
    pub construction: bool,
    pub breeze: Option<[f32; 2]>,
    pub gust: f32,
    pub stage: Option<[f32; 2]>,
    pub snowline: Option<f32>,
    pub bedding: Option<[f32; 4]>,
    pub uplands: Option<Uplands>,
}

#[derive(Copy, Clone)]
pub(crate) struct Breeze {
    pub horizontal: [f32; 2],
    pub variation: f32,
}
impl Breeze {
    pub fn from(p: &Profile) -> Self {
        Self {
            horizontal: p.breeze.unwrap_or_default(),
            variation: p.gust.clamp(0., 0.9),
        }
    }
    pub fn at(&self, t: f32) -> [f32; 2] {
        let [x, z] = self.horizontal;
        let gust = 1. + self.variation * (0.66 * (0.91 * t).sin() + 0.34 * (2.08 * t + 0.69).sin());
        let angle = self.variation * 0.39 * (t * 0.37).sin();
        let (s, c) = angle.sin_cos();
        [gust * (x * c - z * s), gust * (x * s + z * c)]
    }
}

pub fn install(
    mut game: SkyGame,
    meshes: Vec<MeshPlacement>,
    crowns: Vec<thrum_asset_gpu::CrownImpostorBatch>,
    profile: Profile,
    levels: Vec<thrum_asset_gpu::MeshLod>,
    source: thrum_asset_gpu::CookedSource,
    device: Option<(thrum_asset::Profile, u64)>,
    copy_limit: Option<u64>,
) -> Result<(SkyGame, Assets)> {
    if meshes.is_empty() && crowns.is_empty() {
        return Ok((game, None));
    }
    // A built scene belongs to one immutable publication. Pin the version
    // we opened so the loader can share the GPU buffers of repeated models.
    let head = match &source {
        thrum_asset_gpu::CookedSource::Store(path) => thrum_asset::AssetStore::new(path)
            .read_head()?
            .ok_or("Missing game publication")?,
        thrum_asset_gpu::CookedSource::Remote(feed) => feed
            .generation()
            .ok_or("Missing remote publication")?
            .head(),
    };
    let mut config = CookedConfig::new(source, meshes);
    config.pinned = Some(head);
    config.mesh_lods = levels;
    config.crown_impostors = crowns;
    if let Some((format, budget)) = device {
        config.texture_preference = Some(vec![format]);
        config.upload_budget = budget;
    }
    if let Some(n) = copy_limit {
        config.upload_budget = n;
    }
    if profile.indexed {
        config.draw_path = CookedDrawPath::Direct;
    }
    if let Some([x, z]) = profile.breeze {
        let wind = FoliageWind::new([x, z]);
        config.foliage_wind = Some(wind.clone());
        let driver = Breeze::from(&profile);
        game = game.and_fixed_update(move |tick, dt| {
            let t = tick as f32 * dt.as_secs_f32();
            wind.set(driver.at(t));
        });
    }
    let assets = CookedAssets::new(config)?;
    let metrics = assets.stats();
    let stats = metrics.clone();
    let mut waiting = profile.detail.then(|| {
        let material = assets.material();
        material.request(MaterialHook {
            name: "Bed".into(),
            source: {
                let [datum, fall] = profile.stage.unwrap_or([-100000., 0.]);
                let fine = if profile.packed {
                    include_str!("fine.wgsl")
                } else {
                    include_str!("grain.wgsl")
                };
                let finish = if profile.construction {
                    include_str!("works.wgsl")
                } else {
                    ""
                };
                let upright = match &profile.uplands {
                    Some(land) => {
                        let [c, s, lean, pitch] = land.frame;
                        include_str!("uplands.wgsl")
                            .replace(
                                "CHART_FRAME",
                                &format!("{c:.8},{s:.8},{lean:.8},{pitch:.8}"),
                            )
                            .replace("CHART_ABOVE", &format!("{:.4}", land.above))
                            .replace("CHART_BANDS", &format!("{:.4}", land.bands))
                            .replace("CHART_FRACTURE", &format!("{:.4}", land.fracture))
                    }
                    None => String::new(),
                };
                let [c, s, lean, pitch] = profile.bedding.unwrap_or_default();
                include_str!("soil.wgsl")
                    .replace("GAME_BEDS", &format!("{c:.8},{s:.8},{lean:.8},{pitch:.8}"))
                    .replace(
                        "SNOW_HEIGHT",
                        &format!("{:.3}", profile.snowline.unwrap_or(100000.)),
                    )
                    .replace("// GROVE_CLOSE", &format!("{fine}\n{finish}"))
                    .replace("// GROVE_UPLANDS", &upright)
                    .replace("GAME_DATUM", &format!("{datum:.7}"))
                    .replace("GAME_FALL", &format!("{fall:.8}"))
                    .into()
            },
        });
        material
    });
    let g = game.with_contribution(Box::new(assets), move || {
        // A refused set cannot promote a material. Check the publication
        // first so missing profiles or products fail on the first frame.
        {
            let Ok(current) = stats.lock() else {
                return ContentStatus::Failed("Asset observation lock".into());
            };
            if let Some(message) = current.errors.last() {
                return ContentStatus::Failed(message.clone());
            }
        }
        if let Some(hook) = &waiting {
            for event in hook.take_outcomes() {
                if !matches!(event, MaterialOutcome::Promoted { .. }) {
                    return ContentStatus::Failed(event.to_string());
                }
            }
            if hook.accepted().is_none() {
                return ContentStatus::Loading;
            }
            waiting = None;
        }
        let Ok(current) = stats.lock() else {
            return ContentStatus::Failed("Asset observation lock".into());
        };
        if let Some(message) = current.errors.last() {
            return ContentStatus::Failed(message.clone());
        }
        match current.drawn {
            Some(generation) => ContentStatus::Drawn(generation),
            None => ContentStatus::Loading,
        }
    });
    Ok((g, Some(metrics)))
}
