// The authored scene, simulation and GPU contributions are shared between
// the two platforms. Only publication transport and presentation differ.
mod crowns;
mod grade;
mod grove;
mod river;
mod scatter;
#[cfg(not(feature = "game-bridge"))]
mod walk;
mod weather;
use serde::Deserialize;
use serde_json::json;
use std::{
    error::Error,
    sync::{Arc, Mutex},
    time::Duration,
};
use thrum_app::sky::{Camera, ContentStatus, Controls, CookedMaterial, MeshPlacement, SkyGame};
use thrum_asset_gpu::{FoliageBatch, FoliageInstance};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
#[derive(Clone, Deserialize)]
struct Shot {
    eye: [f32; 3],
    at: [f32; 3],
    fov: f32,
    #[cfg(not(feature = "game-bridge"))]
    name: String,
    #[cfg(not(feature = "game-bridge"))]
    #[serde(default)]
    follow: bool,
}
impl Shot {
    fn camera(&self) -> Camera {
        Camera::look_at(self.eye, self.at, self.fov)
    }
}
#[derive(Deserialize)]
struct Plant {
    key: String,
    root: [f32; 3],
    scale: f32,
    yaw: f32,
}
#[derive(Deserialize)]
struct Alternatives {
    bounds: [[f32; 3]; 2],
    pixel: f32,
    levels: Vec<(String, f32)>,
}
#[derive(Deserialize)]
struct Draw {
    alternatives: Option<Alternatives>,
    mesh: String,
    color: String,
    tint: [f32; 4],
    rough: f32,
    #[serde(default, rename = "ownMaterial")]
    own_material: bool,
    #[serde(default)]
    metal: f32,
    normal: Option<String>,
    mask: Option<String>,
    relief: Option<[f32; 2]>,
    #[serde(default)]
    cutout: bool,
    #[serde(default)]
    wind: [f32; 2],
    #[serde(default)]
    instances: Vec<Plant>,
    bank: Option<[usize; 2]>,
    band: Option<[f32; 4]>,
    shadow: Option<bool>,
    matrix: Option<[[f32; 4]; 4]>,
    #[serde(default)]
    transmission: Option<[f32; 4]>,
}
impl Draw {
    fn cook(self, plants: &[FoliageInstance]) -> Result<MeshPlacement> {
        // Model draws carry their own factors and tangent-space textures.
        // The parallel map names in the recipe are for the budget planner.
        let mut mesh = if self.own_material {
            MeshPlacement::model(self.mesh)
        } else {
            MeshPlacement::new(self.mesh, self.color).material(CookedMaterial {
                base_colour: self.tint,
                roughness: self.rough,
                metalness: self.metal,
            })
        };
        if let Some(matrix) = self.matrix {
            mesh.transform = matrix;
        }
        if let Some(normal) = self.normal.filter(|_| !self.own_material) {
            let detail = self.relief.unwrap_or([1.7, 0.42]);
            mesh = mesh
                .detail_normal(normal)
                .detail_relief(detail[0], detail[1]);
        }
        if let Some(mask) = self.mask {
            let mut list = Vec::new();
            if let Some([start, n]) = self.bank {
                let end = start.checked_add(n).ok_or("Bank range overflow")?;
                let slice = plants.get(start..end).ok_or("Missing plant instances")?;
                list.extend_from_slice(slice);
            }
            for row in self.instances {
                list.push(FoliageInstance {
                    id: row.key.parse()?,
                    scale: row.scale,
                    root: row.root,
                    yaw_degrees: row.yaw,
                });
            }
            mesh = mesh.foliage(FoliageBatch {
                wind_mask: mask,
                wind: self.wind,
                cutout: self.cutout,
                instances: list,
            });
        }
        if let Some([h, p, near, far]) = self.band {
            let pixels = 360.0 * h / (29_f32.to_radians().tan());
            mesh = mesh.foliage_detail(thrum_asset_gpu::FoliageDetailBand {
                crown_height_m: h,
                crown_pivot_y_m: p,
                min_proj_px: pixels / far,
                max_proj_px: if near <= 0. {
                    f32::INFINITY
                } else {
                    pixels / near
                },
                hysteresis_px: 0.,
            });
        }
        mesh.casts_shadows = self.shadow.unwrap_or(true);
        if let Some([amount, r, g, b]) = self.transmission {
            mesh = mesh.transmission(amount, [r, g, b]);
        }
        Ok(mesh)
    }
}
#[derive(Deserialize)]
struct Light {
    position: [f32; 3],
    radius: f32,
    candela: [f32; 3],
}
impl Light {
    fn point(&self) -> thrum_app::sky::PointLight {
        thrum_app::sky::PointLight {
            position: self.position,
            radius: self.radius,
            candela: self.candela,
            cone: None,
            body: [[0.; 3]; 3],
            carried: None,
        }
    }
}
#[derive(Deserialize)]
struct Manifest {
    scatter: Option<scatter::Layer>,
    #[serde(rename = "copyLimit")]
    copy_limit: Option<u64>,
    #[cfg(not(any(target_arch = "wasm32", feature = "game-bridge")))]
    capture: Option<measure::Capture>,
    #[cfg(not(any(target_arch = "wasm32", feature = "game-bridge")))]
    #[serde(default, rename = "localBank")]
    local_bank: bool,
    look: Option<grade::Look>,
    #[serde(default)]
    lights: Vec<Light>,
    #[serde(default)]
    impostors: Vec<crowns::Crown>,
    #[serde(default)]
    grove: grove::Profile,
    temporal: Option<String>,
    weather: Option<weather::Weather>,
    water: Option<river::Source>,
    #[cfg(target_arch = "wasm32")]
    #[serde(default, rename = "omitWater")]
    omit_water: bool,
    shots: Vec<Shot>,
    #[cfg(not(feature = "game-bridge"))]
    route: Option<Vec<[f32; 2]>>,
    #[cfg(not(feature = "game-bridge"))]
    #[serde(default)]
    survey: walk::Survey,
    #[cfg(not(feature = "game-bridge"))]
    #[serde(default)]
    looks: Vec<walk::Interest>,
    draws: Vec<Draw>,
    extent: [u32; 2],
    sun: [f32; 2],
    exposure: f32,
    #[cfg(not(feature = "game-bridge"))]
    fps: u32,
    #[cfg(not(feature = "game-bridge"))]
    settle: u32,
    #[cfg(not(feature = "game-bridge"))]
    interval: u32,
}

type Assets = Option<Arc<Mutex<thrum_asset_gpu::CookedStats>>>;
fn metrics(assets: &Assets) -> serde_json::Value {
    let Some(state) = assets else {
        return serde_json::Value::Null;
    };
    let d = state.lock().unwrap();
    let f = d.foliage_draws.as_ref();
    #[cfg(feature = "tier-counters")]
    let overlap = f.map(|v| v.transition_overlap);
    #[cfg(not(feature = "tier-counters"))]
    let overlap: Option<u64> = None;
    #[cfg(feature = "diagnostics")]
    let extra = Some(json!({"textures":d.draw_residency.sampled_textures,
      "instances":d.draw_residency.instances,"materials":d.draw_residency.materials,
      "cullUniforms":d.draw_residency.cull_uniforms,"visibility":d.draw_residency.visibility,
      "indirect":d.draw_residency.indirect_arguments}));
    #[cfg(not(feature = "diagnostics"))]
    let extra: Option<serde_json::Value> = None;
    json!({"errors":d.errors,"failed":d.failures,"recipe":format!("{:?}",d.recipe),"staged":d.staged,"submitted":d.submitted_frames,"recorded":d.recorded_frames,"drawResidency":extra,"textureProfile":d.swaps.last().and_then(|r|r.texture_profile).map(|p|format!("{p:?}")),"uploaded":d.swaps.last().map(|r|r.uploaded_bytes),"uploadFrames":d.swaps.last().map(|r|r.upload_frames),"currentStageBytes":d.staging_bytes,"visibleMeshlets":d.visible_meshlets,
       "directDraws":d.indexed_direct_draws,"geometryBytes":d.mesh_buffer_bytes, "detailBytes":d.resident_detail_bytes,
       "rigidLevels":{"surfaces":d.mesh_lods.len(),"visible":d.mesh_lods.iter().filter(|v|v.visible).count(),
          "triangles":d.mesh_lods.iter().map(|v|u64::from(v.triangles)).sum::<u64>(),
          "level0":d.mesh_lods.iter().filter(|v|v.visible && v.level==0).count(),
          "historyBytes":d.mesh_lod_history_upload_bytes},
       "meshPath":format!("{:?}",d.draw_path),"geometryFoliage":f.map(|v|v.instances),
       "trianglesFoliage":f.map(|v|v.triangles),"drawsFoliage":f.map(|v|v.forward),
       "impostorDraws":f.map(|v|v.impostor_draws),"impostorPlants":f.map(|v|v.impostor_instances),"impostorOverlap":overlap,
       "impostorBytes":f.map(|v|v.resident_atlas_bytes),"impostorShadows":f.map(|v|v.impostor_sun),
       "visibleCells":f.map(|v|v.cells_visible),"casters":f.map(|v|v.sun),
       "stagingBytes":d.staging_peak_bytes,"maxCopy":d.max_frame_copy_bytes,"lastCopy":d.last_frame_copy_bytes,"generation":d.drawn})
}

type WaterReport = Option<Arc<Mutex<thrum_water::WaterReport>>>;
struct Scene {
    cover: scatter::Monitor,
    game: SkyGame,
    assets: Assets,
    water: WaterReport,
    #[cfg(not(feature = "game-bridge"))]
    camera: Arc<Mutex<Camera>>,
    count: usize,
}
struct Contents<'a> {
    cover_root: String,
    rows: &'a [u8],
    channel: &'a [u8],
    source: thrum_asset_gpu::CookedSource,
    device: Option<(thrum_asset::Profile, u64)>,
}
#[cfg(not(feature = "game-bridge"))]
fn mount(spec: Manifest, motor: Option<&walk::Shared>, data: Contents) -> Result<Scene> {
    let mut scene = compose(spec, data, None)?;
    if let Some(walk) = motor {
        scene.game = walk::bind(scene.game, walk.clone(), scene.camera.clone());
    }
    Ok(scene)
}

fn compose(spec: Manifest, data: Contents, host: Option<SkyGame>) -> Result<Scene> {
    // The browser isolation study retains the chart and its shore fog.
    #[cfg(target_arch = "wasm32")]
    let draw_water = !spec.omit_water;
    #[cfg(not(target_arch = "wasm32"))]
    let draw_water = true;
    let Manifest {
        scatter,
        copy_limit,
        look,
        grove,
        lights,
        impostors,
        temporal,
        weather,
        water,
        shots,
        draws,
        extent,
        sun,
        exposure,
        ..
    } = spec;
    let camera = Arc::new(Mutex::new(shots.first().ok_or("No camera")?.camera()));
    let lens = Arc::clone(&camera);

    let provided = host.is_some();
    let mut game = host.unwrap_or_else(|| {
        SkyGame::new(Controls::new(), shots[0].camera(), move |_, s| {
            s.sun_elevation_degrees = sun[1];
            s.sun_azimuth_degrees = sun[0];
            s.exposure_compensation_ev = exposure;
        })
        .with_ground(None)
        .with_local_lights(lights.iter().map(Light::point).collect())
        .with_presentation_camera(move |_| *lens.lock().unwrap())
    });
    if !provided {
        game = match temporal.as_deref() {
            Some("recipe") => game.with_recipe_temporal_sampling(),
            Some("governor") => game.with_apple_quality_governor(),
            Some("taau") => game.with_temporal_sampling(true),
            Some("spatial") | None => game,
            _ => return Err("Expected taau, recipe or spatial".into()),
        };
    }
    let count = draws.len() + impostors.len();

    let rows = data.rows;
    if rows.len() % 28 != 0 {
        return Err("Invalid plant buffer length".into());
    }
    let plants = rows
        .chunks_exact(28)
        .map(|p| {
            let n = |start: usize| f32::from_le_bytes(p[start..start + 4].try_into().unwrap());
            FoliageInstance {
                id: u64::from_le_bytes(p[..8].try_into().unwrap()),
                root: [n(8), n(12), n(16)],
                scale: n(20),
                yaw_degrees: n(24),
            }
        })
        .collect::<Vec<_>>();
    let mut placements = Vec::with_capacity(draws.len());
    let mut levels = Vec::new();
    for mut d in draws {
        let options = d.alternatives.take();
        let base = d.cook(&plants)?;
        if let Some(set) = options {
            let mut ids = vec![(placements.len(), 0.0)];
            placements.push(base.clone());
            for (name, error) in set.levels {
                ids.push((placements.len(), error));
                let mut other = base.clone();
                other.mesh = name;
                placements.push(other);
            }
            levels.push(thrum_asset_gpu::MeshLod {
                levels: ids,
                min: set.bounds[0],
                max: set.bounds[1],
                pixel_error: set.pixel,
            });
        } else {
            placements.push(base);
        }
    }
    let crowns = impostors
        .into_iter()
        .map(|c| c.cook(&plants))
        .collect::<Result<Vec<_>>>()?;
    drop(plants);
    let assets: Assets;
    let breeze = grove::Breeze::from(&grove);
    (game, assets) = grove::install(
        game,
        placements,
        crowns,
        grove,
        levels,
        data.source,
        data.device,
        copy_limit,
    )?;
    let (mut game, cover) = scatter::attach(game, scatter, data.cover_root, breeze)?;
    let mut report = None;
    if let Some(bed) = water.as_ref().filter(|_| draw_water) {
        let (g, w) = river::install(game, bed, data.channel)?;
        game = g;
        report = Some(w);
    }
    if let Some(air) = &weather {
        game = weather::install(game, air, water.as_ref(), data.channel, extent)?;
    }
    if let Some(look) = look {
        game = game.with_contribution(Box::new(grade::Grade::new(look)?), || {
            ContentStatus::Drawn(1)
        });
    }
    if !provided {
        game = game.with_tick_duration(Duration::from_nanos(16_666_667))?;
    }

    Ok(Scene {
        cover,
        game,
        assets,
        water: report,
        #[cfg(not(feature = "game-bridge"))]
        camera,
        count,
    })
}
