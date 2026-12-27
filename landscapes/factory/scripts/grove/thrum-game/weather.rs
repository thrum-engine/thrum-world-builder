//! Independent sky, mist and wind parameters over a wet or dry survey.
use crate::{Result, river};
use serde::Deserialize;
use std::sync::Arc;
use thrum_app::sky::{ContentStatus, SkyGame};
use thrum_cloud_model::{
    Affinity, Fog, Ground, GroundProfile, GroundState, Parameters, Profile, State, Surface,
    SurfacePoint, Type,
};
use thrum_clouds::{
    GroundConfig, Shade, ShadeConfig, SkyProfile, SunLevel, SunProfile, WeatherProfile,
    WeatherVolumeProfile,
};

#[derive(Deserialize)]
struct Bank {
    centre: [f64; 2],
    radius: Option<[f64; 2]>,
    affinity: Option<String>,
    depth: f64,
    moisture: f64,
    amount: f64,
    softness: f64,
    granularity: f64,
    pooling: Option<f64>,
    erosion: Option<f64>,
    depression: Option<f64>,
}
impl Bank {
    fn field(&self) -> Result<Fog> {
        let affinity = match self.affinity.as_deref() {
            Some("water") => Affinity::Water,
            Some("land") => Affinity::Land,
            None | Some("any") => Affinity::Any,
            _ => return Err("Expected water, land or any for fog affinity".into()),
        };
        Ok(Fog {
            liquid_water: self.moisture,
            droplet_radius: 0.00001,
            depth: self.depth,
            depression: self.depression.unwrap_or(0.1),
            softness: self.softness,
            pooling: self.pooling.unwrap_or(0.33),
            drifting: self.radius.is_some(),
            affinity,
            centre: self.centre,
            radius: self.radius.unwrap_or([1., 1.]),
            noise: self.erosion.unwrap_or(0.8),
            noise_scale: self.granularity,
            radiative: false,
        })
    }
}
#[derive(Deserialize)]
struct DryGround {
    origin: [f64; 2],
    size: [usize; 2],
    step: f64,
    heights: Vec<f64>,
}

#[derive(Deserialize)]
pub struct Weather {
    ground: Option<DryGround>,
    banks: Option<Vec<Bank>>,
    stretch: Option<[f64; 2]>,
    variation: Option<f64>,
    angstrom: Option<f32>,
    coverage: f64,
    kind: f64,
    haze: f64,
    amount: f64,
    mist: f64,
    #[serde(default)]
    lean: bool,
    #[serde(default)]
    half_res: bool,
    #[serde(default)]
    economy: bool,
    base: Option<f64>,
    depth_scale: Option<f64>,
    deck: Option<f64>,
    pitch: Option<f64>,
    seed: u32,
    centre: [f64; 2],
    radius: Option<[f64; 2]>,
    density: Option<f64>,
    drift: Option<[f64; 2]>,
}
fn config(w: &Weather) -> ShadeConfig {
    let (seed, lean) = (w.seed, w.lean);
    let scale = w.depth_scale.unwrap_or(1.0);
    let make = |depth: [f64; 2], deck, profile| Type {
        base: w.base.unwrap_or(1420.),
        depth: depth.map(|d| d * scale),
        liquid_water: 0.00029,
        droplet_radius: 0.000011,
        deck,
        profile,
    };
    let sun = |texel, slices, maximum_age| SunLevel {
        texel,
        slices,
        maximum_age,
    };
    ShadeConfig {
        seed,
        model: Profile {
            pitch: w.pitch.unwrap_or(3890.),
            puff_fade: 280.,
            puff_erosion: 0.71,
            period: 1740.,
            detail_mean: 0.47,
            erosion: 0.54,
        },
        types: vec![
            make([350., 680.], 1., [0.62, 0.22]),
            make([980., 2400.], w.deck.unwrap_or(0.5), [0.37, 0.32]),
            make([1900., 3680.], 0., [0.28, 0.46]),
        ],
        volume: WeatherVolumeProfile {
            size: if w.economy {
                112
            } else if lean {
                144
            } else {
                512
            },
            ..Default::default()
        },
        weather: WeatherProfile {
            size: if w.economy {
                96
            } else if lean {
                128
            } else {
                256
            },
            texels: vec![20., 80., 320., 1600.],
            maximum_age: 0.5,
        },
        sun: SunProfile {
            size: if w.economy {
                64
            } else if lean {
                96
            } else {
                256
            },
            levels: if w.economy {
                [
                    sun(168., 28, 0.24),
                    sun(648., 36, 0.65),
                    sun(3200., 40, 1.8),
                ]
            } else if lean {
                [
                    sun(120., 36, 0.18),
                    sun(480., 48, 0.55),
                    sun(2400., 56, 1.5),
                ]
            } else {
                [
                    sun(80., 96, 0.08),
                    sun(320., 128, 0.25),
                    sun(1600., 128, 1.),
                ]
            },
            ground_size: if w.economy {
                240
            } else if lean {
                384
            } else {
                1024
            },
            lowest_elevation: 2_f64.to_radians(),
            border_fraction: 0.1,
        },
    }
}
pub fn install(
    game: SkyGame,
    setup: &Weather,
    bed: Option<&river::Source>,
    water: &[u8],
    extent: [u32; 2],
) -> Result<SkyGame> {
    let air = Parameters {
        coverage: setup.coverage,
        kind: setup.kind,
        wind: setup.drift.unwrap_or([1.21, 0.43]),
        time_scale: 1.0,
        tower: None,
    };
    let mut state = State::new(air, 4., 0)?;
    let mut nodes = Vec::new();
    let (origin, size, step) = if let Some(bed) = bed {
        if bed.file != "water.bin" || water.len() % 16 != 0 {
            return Err("Expected complete samples in water.bin".into());
        }
        for r in water.chunks_exact(16) {
            let ground = f32::from_le_bytes(r[0..4].try_into()?) as f64;
            let level = f32::from_le_bytes(r[4..8].try_into()?) as f64;
            nodes.push(SurfacePoint {
                ground,
                water: (level > ground).then_some(level),
            });
        }
        (bed.origin, bed.size, bed.step)
    } else {
        let land = setup.ground.as_ref().ok_or("Missing dry weather ground")?;
        if !water.is_empty() || land.size.iter().any(|&v| v > 129) {
            return Err("Invalid dry weather ground".into());
        }
        nodes.extend(land.heights.iter().map(|&ground| SurfacePoint {
            ground,
            water: None,
        }));
        (land.origin, land.size, land.step)
    };
    let surface = Arc::new(Surface::new(origin, size, step, 18., &nodes)?);
    let params = GroundProfile {
        shore_margin: 27.,
        calm: [2., 7.],
        twilight: [-4., 9.],
        cooling_seconds: 4200.,
        warming_seconds: 760.,
    };
    let whole = Fog {
        liquid_water: setup.density.unwrap_or(0.000126),
        droplet_radius: 0.00001,
        depth: 46.,
        depression: 4.,
        softness: 13.,
        pooling: 0.52,
        drifting: setup.radius.is_some(),
        affinity: Affinity::Any,
        centre: setup.centre,
        radius: setup.radius.unwrap_or([460., 710.]),
        noise: 0.63,
        noise_scale: 22.,
        radiative: false,
    };
    let surface_fog = Fog {
        liquid_water: 0.00029,
        depth: 4.7,
        softness: 2.8,
        depression: 0.1,
        pooling: 0.2,
        noise_scale: 10.4,
        noise: 0.89,
        affinity: Affinity::Water,
        radius: setup
            .radius
            .map(|r| [r[0] * 0.79, r[1] * 0.86])
            .unwrap_or([119., 188.]),
        ..whole.clone()
    };
    // Each shelf of moist air follows the terrain and any maintained
    // water level. The authored centres live in the moving wind frame.
    let (layers, amounts) = if let Some(banks) = &setup.banks {
        if banks.is_empty() {
            return Err("Supply at least one mist layer".into());
        }
        (
            banks.iter().map(Bank::field).collect::<Result<Vec<_>>>()?,
            banks.iter().map(|b| b.amount).collect(),
        )
    } else if bed.is_some() {
        (vec![whole, surface_fog], vec![setup.amount, setup.mist])
    } else {
        (vec![whole], vec![setup.amount])
    };
    let fog = Ground::new(params, layers)?
        .with_noise_stretch(setup.stretch.unwrap_or([1.5, 1.]))?
        .with_top_variation(setup.variation.unwrap_or(2.))?;
    let ground = GroundConfig {
        surface: surface.clone(),
        fog: Arc::new(fog),
    };
    state.set_ground(GroundState::new(amounts, 0.71, setup.haze)?);
    let shade = Shade::new(config(setup))?.with_heaped_form(thrum_cloud_model::HeapedForm::Plumes);
    let sky = SkyProfile {
        extent: if setup.half_res {
            extent.map(|x| x.div_ceil(2))
        } else {
            extent
        },
        step: if setup.economy {
            78.
        } else if setup.lean {
            58.
        } else {
            36.
        },
        light_samples: if setup.economy {
            0
        } else if setup.lean {
            1
        } else {
            3
        },
        refresh_stride: if setup.economy {
            4
        } else if setup.lean {
            2
        } else {
            1
        },
    };
    let clouds = if setup.half_res {
        shade.with_sky(sky)
    } else {
        shade.with_sky_following_extent(sky)
    }?
    .with_ground(ground);
    let field = clouds.provider()?;
    let input = clouds.input();
    let tx = input.publisher();
    tx.publish_surface(surface)?;
    tx.publish(Arc::new(state.clone()))?;
    let extinction = thrum_cloud_model::aerosol_extinction(setup.haze, 11.6e-6)?;
    let air =
        thrum_render::atmosphere::Aerosol::new(extinction as f32, setup.angstrom.unwrap_or(1.2))?;
    Ok(game
        .with_sky_overlay(Some(air))
        .with_sun_optical_depth(field)
        .with_contribution(Box::new(clouds), move || {
            if input.sky_products().is_some() {
                ContentStatus::Drawn(1)
            } else {
                ContentStatus::Loading
            }
        })
        .and_fixed_update(move |tick, dt| {
            if tick == 0 {
                return;
            }
            state
                .step(tick, dt.as_secs_f64())
                .expect("continuous weather tick");
            tx.publish(Arc::new(state.clone()))
                .expect("weather binding");
        }))
}
