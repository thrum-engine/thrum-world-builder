//! A standalone Thrum game and offscreen host.
include!("composition.rs");
mod measure;
use std::{
    fs::{self, File},
    io::BufWriter,
    path::Path,
    time::Instant,
};
use thrum_app::{offscreen::Offscreen, sky};
fn png(path: &Path, frame: &thrum_render::runtime::SubmittedImage) -> Result<()> {
    let [w, h] = frame.extent;
    let mut enc = png::Encoder::new(BufWriter::new(File::create(path)?), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut buf = Vec::with_capacity((w * h * 3) as usize);
    for p in frame.rgba.chunks_exact(4) {
        buf.extend_from_slice(&p[..3]);
    }
    enc.write_header()?.write_image_data(&buf)?;
    Ok(())
}

fn main() -> Result<()> {
    #[cfg(all(feature = "diagnostics", target_os = "macos"))]
    thrum_render::runtime::set_recording_diagnostic(
        thrum_render::runtime::RecordingDiagnostic::Serial,
    )
    .map_err(|_| "Engine command recording diagnostic could not be set")?;
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("Pass a shot manifest")?;
    let out_arg = args.next().ok_or("Pass an output folder")?;
    let mode = args.next().unwrap_or_default();
    let out = Path::new(&out_arg);
    fs::create_dir_all(out)?;
    let data_root = std::env::var_os("GROVE_SCENE_DATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(&path).parent().unwrap().to_path_buf());
    let mut spec: Manifest = serde_json::from_slice(&fs::read(&path)?)?;

    let (extent, fps, settle, interval) = (spec.extent, spec.fps, spec.settle, spec.interval);
    let temporal = spec.temporal.clone();
    let capture = spec.capture.take().unwrap_or_default();
    let shots = &spec.shots;
    if shots.is_empty() {
        return Err("No camera".into());
    }
    let route = spec.route.take();
    let looks = std::mem::take(&mut spec.looks);
    let play = mode == "play";
    let motor = if play || mode == "window"
        || mode == "physics"
        || mode == "reach"
        || mode == "measure"
        || mode == "pace"
        || shots.iter().any(|shot| shot.follow)
    {
        let mut walk = walk::Motor::load(
            &fs::read(data_root.join("walk.json"))?,
            &fs::read(data_root.join("floor.f32"))?,
            &shots[0],
            play,
        )?;
        if let Some(route) = route {
            walk.visit(route, looks, std::mem::take(&mut spec.survey))?;
        }
        if mode == "reach" {
            let info = walk.reach(out)?;
            fs::write(out.join("reach.json"), serde_json::to_string_pretty(&info)?)?;
            println!("{info}");
            return Ok(());
        }
        if mode == "physics" {
            let mut steps = capture.map.then(Vec::new);
            let result = walk.check(!capture.walk, steps.as_mut())?;
            if let Some(steps) = steps {
                fs::write(out.join("steps.json"), serde_json::to_vec(&steps)?)?;
            }
            fs::write(
                out.join("physics.json"),
                serde_json::to_string_pretty(&result)?,
            )?;
            println!("{result}");
            return Ok(());
        }
        Some(Arc::new(Mutex::new(walk)))
    } else {
        None
    };

    let path = std::path::PathBuf::from(
        std::env::var_os("THRUM_ASSET_STORE").ok_or("Pass THRUM_ASSET_STORE")?,
    );
    if !path.join("HEAD").is_file() {
        return Err("Expected a published Thrum asset store".into());
    }
    let shots = spec.shots.clone();
    let rows = if spec.draws.iter().any(|d| d.bank.is_some())
        || spec.impostors.iter().any(|d| d.has_bank())
    {
        fs::read(if spec.local_bank {
            out.join("plants.bin")
        } else {
            data_root.join("plants.bin")
        })?
    } else {
        Vec::new()
    };

    let channel = if spec.water.is_some() {
        fs::read(data_root.join("water.bin"))?
    } else {
        vec![]
    };
    let Scene {
        cover,
        game,
        assets,
        water: report,
        camera,
        count,
    } = mount(
        spec,
        motor.as_ref(),
        Contents {
            cover_root:std::env::var("GROVE_SCATTER").unwrap_or_default(),
            rows: &rows,
            channel: &channel,
            source: path.into(),
            device: None,
        },
    )?;
    drop((rows, channel));
    if mode=="window" {
        return walk::study(game,motor.unwrap(),extent,capture.percent.map(|p|p as u32),out,capture.walk,cover,assets);
    }
    if play {
        return walk::open(game,motor.unwrap(),extent,capture.percent);
    }
    let (device, queue, caps) = pollster::block_on(sky::headless_device())?;
    let native = caps.recipe() == Ok(thrum_render::capabilities::Recipe::AppleTile)
        && matches!(temporal.as_deref(), Some("recipe" | "governor"));
    let recipe = format!("{:?}", caps.recipe());
    eprintln!("Offscreen device {recipe}");
    let mut driver = Offscreen::new(game, &device, &caps, &queue, extent)?;
    driver.host_mut().finish_preparation();
    if let Some(percent) = capture.percent {
        let scale = thrum_render::synthetic::RenderScale::STEPS
            .into_iter()
            .find(|step| step.percent() == percent)
            .ok_or("Unsupported Metal scale")?;
        driver.host_mut().set_render_scale(scale)?;
    }
    let begin = Instant::now();
    let mut tick = 1_u64;
    let mut time = || {
        let now = Duration::from_secs_f64(tick as f64 / f64::from(fps));
        tick += 1;
        now
    };
    for index in 0..1500 {
        let drive = driver.step_at(Duration::ZERO)?;
        if index < 3 || index % 120 == 0 {
            eprintln!(
                "{index} {:?} {:?} submitted {}",
                driver.game().content_status(),
                driver.last_submission(),
                drive.submitted
            );
        }
        if !native && count > 0 {
            thrum_asset_gpu::draw_endpoint(driver.host_mut())?;
        }
        while driver.pending_frames() > 0 {
            if driver.completed()?.is_none() {
                std::thread::sleep(Duration::from_micros(110));
            }
            if begin.elapsed().as_secs() > 90 {
                return Err("Timed out draining preparation".into());
            }
        }
        match driver.game().content_status() {
            None if count == 0 => break,
            // Worker completion can otherwise move the first captured
            // image to another point of the temporal sampling pattern.
            // Settle with a fixed simulation clock before the camera cut.
            Some(ContentStatus::Drawn(_)) if index >= 23 || mode == "measure" || mode == "pace" => {
                break;
            }
            Some(ContentStatus::Failed(e)) => return Err(e.clone().into()),
            _ if begin.elapsed().as_secs() > 90 => {
                return Err("Timed out waiting for cooked assets".into());
            }
            _ => {}
        }
    }
    if count != 0
        && !matches!(
            driver.game().content_status(),
            Some(ContentStatus::Drawn(_))
        )
    {
        return Err("No content drawn".into());
    }
    eprintln!(
        "Loaded {count} groups in {:.2}s",
        begin.elapsed().as_secs_f32()
    );

    if mode == "measure" || mode == "pace" {
        return measure::measure(
            &mut driver,
            &mut time,
            shots.len(),
            motor.as_ref().unwrap(),
            &assets,
            &cover,
            out,
            mode == "pace",
            &caps,
            &capture,
            fps,
            extent,
        );
    }
    let warmup = driver.last_submission();
    let mut stamps = Vec::new();
    // We wait for and recycle every submitted image before the next
    // step. A single slot and lease keep 4K readback within the engine's
    // pixel allowance without changing render scale or dropping frames.
    driver.enable_capture_with_limits(
        1,
        thrum_render::runtime::CaptureLimits {
            staging_slots: 1,
            cpu_buffers: 1,
            ..Default::default()
        },
    )?;
    for (i, shot) in shots.iter().enumerate() {
        if let Some(m) = &motor {
            let mut walk = m.lock().unwrap();
            if shot.follow {
                walk.begin(mode == "measure")?;
            } else {
                walk.active = false;
            }
        }
        if !shot.follow {
            *camera.lock().unwrap() = shot.camera();
        }
        if i > 0 && shots[i - 1].follow != shot.follow {
            driver.invalidate_history();
        }
        let frames = if i == 0 { settle } else { interval };
        if frames > 1 {
            driver.invalidate_history();
        }
        for j in 0..frames {
            let ts = time();
            let start = Instant::now();
            let before = driver.last_submission();
            driver.step_at(ts)?;
            if driver.last_submission() == before {
                return Err("Submission was skipped".into());
            }
            let picture = loop {
                while driver.completed()?.is_some() {}
                if let Some(image) = driver.image()? {
                    break image;
                }
                if start.elapsed().as_secs() > 15 {
                    return Err("No submitted frame".into());
                }
                std::thread::sleep(Duration::from_micros(100));
            };
            let readback = start.elapsed().as_micros() as u64;
            if j + 1 == frames {
                let moved;
                let mut player = None;
                let shot = if shot.follow {
                    let walk = motor.as_ref().unwrap().lock().unwrap();
                    moved = walk.pose();
                    player = Some(walk.state());
                    &moved
                } else {
                    shot
                };
                let file = format!("{i:05}.png");
                png(&out.join(&file), &picture)?;
                let water=report.as_ref().map(|w|{
                   let r=w.lock().unwrap();
                   json!({"kernel":r.kernel_path, "vertices":r.vertices,"indices":r.submitted_surface_indices, "flow":r.flow_bands_ran, "foam":r.foam.as_ref().map(|f|json!({"ticks":f.ticks,"dropped":f.dropped_ticks,"resets":f.resets})), "history":r.submitted_surface_history_valid, "mirrors":r.submitted_mirrors.map(|m|m.map(|p|p.map(|d|json!({"level":d.level,"extent":d.extent})))), "mirrorVisibility":r.submitted_mirror_visibility})
                });
                stamps.push(json!({"cover":scatter::reading(&cover),"frame":i,"file":file,"name":shot.name,"eye":shot.eye,"at":shot.at,
                    "draw":metrics(&assets),"player":player,"water":water,"fov":shot.fov,"epoch":picture.history_epoch,"simulationUs":ts.as_micros() as u64,
                    "readbackUs":readback,"submission":driver.last_submission()}));
            }
            driver.recycle(picture);
        }
    }
    let (_, bytes, store) = driver.scene_storage();
    let receipt = json!({"cover":scatter::reading(&cover),"renderer":"Thrum offscreen","warmupLast":warmup,"recipe":recipe,"requestedPercent":capture.percent.unwrap_or(100),"temporal":temporal,"extent":extent,"submitted":driver.last_submission(),
        "dropped":driver.omissions(),"manifestGroups":count,"passes":driver.scene_pass_names()?,
        "surfaceBytes":bytes,"storage":store,"shots":stamps});
    fs::write(
        out.join("thrum.json"),
        serde_json::to_string_pretty(&receipt)?,
    )?;
    println!(
        "Thrum offscreen captured {} shots, {} omissions",
        shots.len(),
        driver.omissions()
    );
    Ok(())
}
