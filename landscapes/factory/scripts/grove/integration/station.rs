//! A separate Rust game. The environment supplies surface queries and
//! scenery, the field station keeps its clock, controller, view and lights.
mod level;
mod player_controller;
use player_controller::{EYE, Ranger, SURVEY_PIN, Surface};
use serde_json::json;
use std::{
    error::Error,
    fs,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use thrum_app::{
    offscreen::Offscreen,
    sky::{self, ContentStatus, Controls, SkyGame},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Site {
    first: [f32; 3],
    sun: [f32; 2],
    exposure: f32,
    extent: [u32; 2],
    surface: Arc<dyn Surface>,
    scenery: Box<dyn FnOnce(SkyGame) -> Result<(SkyGame, Box<dyn Fn() -> serde_json::Value>)>>,
}

fn save_frame(path: &Path, frame: &thrum_render::runtime::SubmittedImage) -> Result<()> {
    let [width, height] = frame.extent;
    let mut enc = png::Encoder::new(
        std::io::BufWriter::new(fs::File::create(path)?),
        width,
        height,
    );
    enc.set_depth(png::BitDepth::Eight);
    enc.set_color(png::ColorType::Rgba);
    enc.set_compression(png::Compression::Fast);
    enc.write_header()?.write_image_data(&frame.rgba)?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let base = args.next().ok_or("Pass the game build")?;
    let id = args.next().ok_or("Pass a world name")?;
    let path = args.next().ok_or("Pass a new capture folder")?;
    let output = Path::new(&path);
    let Site {
        first,
        sun,
        exposure,
        extent,
        surface,
        scenery,
    } = level::load(&base, &id)?;
    let [x, _, z] = first;
    let marker = if id == "river-bend" {
        SURVEY_PIN
    } else {
        [x - 8., z - 12.]
    };
    let player = Arc::new(Mutex::new(Ranger {
        marker,
        eye: EYE,
        foot: first,
        ticks: 0,
        metres: 0.,
        contacts: 0,
        land: surface,
        enabled: false,
    }));
    let initial = player.lock().unwrap().look();
    let station = SkyGame::new(Controls::new(), initial, move |_, s| {
        s.sun_elevation_degrees = sun[1];
        s.sun_azimuth_degrees = sun[0];
        s.exposure_compensation_ev = exposure;
    })
    .with_ground(None)
    .with_temporal_sampling(true)
    .with_tick_duration(Duration::from_nanos(16_666_667))?;
    let (scene, report) = scenery(station)?;
    if args.next().as_deref() == Some("--physics") {
        let mut r = player.lock().unwrap();
        r.enabled = true;
        for _ in 0..120 {
            r.update(Duration::from_nanos(16_666_667))
        }
        println!(
            "{}",
            json!({"id":id,"start":first,"marker":marker,"eye":r.eye,"ticks":r.ticks,"metres":r.metres,"contacts":r.contacts,"foot":r.foot})
        );
        return Ok(());
    }
    fs::create_dir(output)?;
    let (ticks, lens) = (player.clone(), player.clone());
    let game = scene
        .and_fixed_update(move |tick, dt| {
            if tick > 0 {
                ticks.lock().unwrap().update(dt)
            }
        })
        .with_presentation_camera(move |_| lens.lock().unwrap().look());
    let (device, queue, caps) = pollster::block_on(sky::headless_device())?;
    let mut driver = Offscreen::new(game, &device, &caps, &queue, extent)?;
    driver.host_mut().finish_preparation();
    driver.set_timing_requested(false);
    let started = Instant::now();
    loop {
        driver.step_at(Duration::ZERO)?;
        while driver.pending_frames() > 0 {
            if driver.completed()?.is_none() {
                std::thread::sleep(Duration::from_micros(150))
            }
            if started.elapsed().as_secs() > 120 {
                return Err("Timed out during game load".into());
            }
        }
        match driver.game().content_status() {
            Some(ContentStatus::Drawn(_)) | None => break,
            Some(ContentStatus::Failed(s)) => return Err(s.clone().into()),
            _ if started.elapsed().as_secs() > 120 => return Err("No first frame".into()),
            _ => {}
        }
    }
    driver.enable_capture(1)?;
    let mut observations = Vec::new();
    for i in 1..=136u64 {
        if i == 17 {
            player.lock().unwrap().enabled = true
        }
        let since = Instant::now();
        driver.step_at(Duration::from_nanos(16_666_667 * i))?;
        let image = loop {
            while driver.completed()?.is_some() {}
            if let Some(p) = driver.image()? {
                break p;
            }
            if since.elapsed().as_secs() > 15 {
                return Err("No submitted game image".into());
            }
            std::thread::sleep(Duration::from_micros(130));
        };
        if i >= 16 && ((i - 16) % 30) == 0 {
            let file = format!("station-{:03}.png", i - 16);
            save_frame(&output.join(&file), &image)?;
            let p = player.lock().unwrap();
            let status = report();
            observations.push(json!({"file":file,"tick":p.ticks,"foot":p.foot,"camera":"RangerLens","marker":p.marker,
                "submission":image.sample.submission_order,"generation":status["draw"]["generation"],"cover":status["cover"]}));
        }
        driver.recycle(image);
    }
    let p = player.lock().unwrap();
    let result = json!({"id":id,"renderer":"Thrum Metal offscreen","controller":"Ranger","marker":marker,
        "start":first,"ticks":p.ticks,"eyeHeight":p.eye,"contacts":p.contacts,"metres":p.metres,"foot":p.foot,
        "omissions":driver.omissions(),"views":observations,"completed":report()});
    fs::write(
        output.join("game.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!(
        "{}",
        json!({"ticks":p.ticks,"contacts":p.contacts,"metres":p.metres,"views":observations.len()})
    );
    Ok(())
}
