//! A steady-flow channel authored from the same fitted surface as the meshes.
//! The water contribution handles its optical response and interaction with sky.
use crate::Result;
use serde::Deserialize;
use std::sync::{Arc, Mutex};
use thrum_app::sky::{ContentStatus, SkyGame};
use thrum_sea_model::{Forcing, Spectrum};
use thrum_water_model::{
    Bed, Body, BodyKind, Chart, ChartSamples, FlowBands, FlowBandsProfile, FlowSample, Gauge, Map,
    River, Stage,
};

#[derive(Deserialize)]
pub struct Source {
    pub file: String,
    pub step: f64,
    pub origin: [f64; 2],
    pub size: [usize; 2],
    pub registered: Option<bool>,
    pub bands: Option<[f64; 2]>,
    pub wind: Option<f64>,
    pub foam: Option<f64>,
    #[serde(default)]
    pub breaking: Vec<(usize, f64)>,
    pub fetch: Option<f64>,
    pub reach: Option<f32>,
    pub mirror: Option<f32>,
    #[serde(default)]
    pub lean: bool,
    #[serde(default)]
    pub economy: bool,
    #[serde(default)]
    pub only_current: bool,
    pub scene_mirror: Option<bool>,
    pub sun_path: Option<bool>,
}

pub fn install(
    game: SkyGame,
    spec: &Source,
    bytes: &[u8],
) -> Result<(SkyGame, Arc<Mutex<thrum_water::WaterReport>>)> {
    if spec.file != "water.bin" {
        return Err("Expected water.bin".into());
    }
    let n = spec.size[0] * spec.size[1];
    if bytes.len() != n * 16 {
        return Err("Bad bed size".into());
    }
    let mut heights = Vec::with_capacity(n);
    let mut chart = Chart {
        levels: Vec::with_capacity(n),
        currents: Vec::with_capacity(n),
        footprint: Vec::with_capacity(n),
        ends: vec![],
    };
    for row in bytes.chunks_exact(16) {
        let number = |i: usize| f32::from_le_bytes(row[i..i + 4].try_into().unwrap()) as f64;
        let y = number(0);
        let stage = number(4);
        // The reach is finite. End the optical chart outside the inspection
        // area with a two-sample dry guard. The visible land is unchanged.
        let (i, j) = (heights.len() % spec.size[0], heights.len() / spec.size[0]);
        let guard = i < 2 || j < 2 || i + 2 >= spec.size[0] || j + 2 >= spec.size[1];
        heights.push(if guard { y.max(stage + 0.9) } else { y });
        chart.levels.push(stage);
        chart.currents.push(if !guard && y < stage {
            [number(8), number(12)]
        } else {
            [0.; 2]
        });
        chart.footprint.push(!guard && y < stage + 0.56);
    }
    // A standalone chart can carry a current yet have no flow-band gains.
    // Register the sample, including both bands, as an actual river. Gain
    // rises over shoals and falls to zero on dry land and in still water.
    let bands = spec.bands.unwrap_or([0.105, 0.153]);
    if !bands
        .iter()
        .all(|v| v.is_finite() && (0.0..=2.0).contains(v))
    {
        return Err("Invalid river gains".into());
    }
    let mut gains = Vec::with_capacity(n);
    for (i, &height) in heights.iter().enumerate() {
        let depth = (chart.levels[i] - height).max(0.);
        let [vx, vz] = chart.currents[i];
        let speed = (vx.hypot(vz) / 0.49).min(1.7);
        let wet = (depth / 0.125).min(1.);
        let ripple = (1.0 - depth / 1.26).clamp(0., 1.);
        gains.push([
            bands[0] * wet * speed * (0.68 + 0.97 * ripple),
            bands[1] * wet * speed * (0.78 + 0.37 * ripple),
        ]);
    }
    let level = Stage {
        min: 0.,
        max: 0.,
        value: 0.,
    };
    let mut loss = vec![0.; n];
    if let Some(scale) = spec.foam {
        if !(0.0..=12.0).contains(&scale) {
            return Err("Invalid river foam scale".into());
        }
        for &(i, watts) in &spec.breaking {
            if i >= n || !(0.0..=50_000.0).contains(&watts) {
                return Err("Invalid breaking source".into());
            }
            if chart.levels[i] > heights[i] && chart.currents[i] != [0.0; 2] {
                loss[i] = watts * scale;
            }
        }
    }
    let registered = River {
        name: "Bend".into(),
        gauges: vec![0.],
        gauge: Gauge::Stage(level),
        charts: vec![ChartSamples {
            body: 0,
            samples: vec![FlowSample {
                levels: chart.levels.clone(),
                currents: chart.currents.clone(),
                loss,
                gains,
            }],
            wetting: Vec::new(),
        }],
    };
    let bed = Bed::new(spec.origin, spec.step, spec.size, heights).map_err(|e| format!("{e:?}"))?;
    let forcing = Forcing {
        wind_speed: spec.wind.unwrap_or(2.1),
        wind_direction: 0.21,
        fetch: spec.fetch.unwrap_or(95.0),
        swells: Vec::new(),
    };
    let river = Body {
        name: "Reach".into(),
        kind: BodyKind::Chart(chart),
        level: 0.0,
        stage: Stage {
            min: 0.0,
            max: 0.0,
            value: 0.0,
        },
        fetch: spec.fetch.unwrap_or(100.0),
        gains: [0.0; 4],
    };
    let mut map = Map::prepare(
        bed,
        vec![river],
        thrum_water_model::Profile {
            margin_height: 0.19,
            swash_ratio: 0.45,
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    if spec.registered.unwrap_or(true) {
        map.add_river(registered).map_err(|e| format!("{e:?}"))?;
        if map.river_of(0) != Some((0, 0)) {
            return Err("No chart linked to the river".into());
        }
    }
    map.set_flow_bands(Some(
        FlowBands::new(FlowBandsProfile::default()).map_err(|e| format!("{e:?}"))?,
    ));
    map.set_forcing(&forcing).map_err(|e| format!("{e:?}"))?;
    let waves = Spectrum::build(&forcing)?;
    let optical = thrum_water::Optics {
        extinction: [0.48, 0.30, 0.235],
        mirror_limit: spec.mirror.unwrap_or(0.052),
        reflection_reach: spec.reach.unwrap_or(64.0),
        ..Default::default()
    };
    let p = thrum_water::Profile {
        deep_scatter: [0.012, 0.038, 0.043],
        optics: Some(optical),
        scene_mirror: spec.scene_mirror.unwrap_or(true),
        underwater: false,
        omit_waves: spec.only_current,
        caustics: !spec.lean,
        ..Default::default()
    };
    let mut stream = thrum_water::Water::mapped(Arc::new(Mutex::new(map)), waves, p)?;
    if spec.foam.is_some() {
        let (sin, cos) = forcing.wind_direction.sin_cos();
        let speed = forcing.wind_speed;
        stream.enable_foam([(cos * speed) as f32, (sin * speed) as f32])?;
    }
    let stream = if spec.economy {
        stream.with_quality(thrum_water::quality::Preset::Low)
    } else if spec.lean {
        stream.with_quality(thrum_water::quality::Preset::Medium)
    } else {
        stream
    };
    let progress = stream.report();
    let diagnostics = progress.clone();
    Ok((
        game.with_sun_path(if spec.sun_path.unwrap_or(false) {
            stream.sun_path_provider()
        } else {
            None
        })
        .with_contribution(Box::new(stream), move || match progress.lock() {
            Ok(q) if q.vertices > 0 => ContentStatus::Drawn(1),
            Ok(_) => ContentStatus::Loading,
            Err(error) => ContentStatus::Failed(error.to_string()),
        }),
        diagnostics,
    ))
}
