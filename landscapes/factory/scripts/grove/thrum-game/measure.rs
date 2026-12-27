//! Offscreen frame latency and submission cadence, separate from the film.
//! The simulation advances on a fixed clock. Times come from actual device
//! completion and host work. This is not a windowed frame pacing test.
use crate::{Assets, Result, SkyGame, metrics, walk::Shared};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    time::{Duration, Instant},
};
use thrum_app::offscreen::Offscreen;

#[derive(Default, serde::Deserialize)]
pub(crate) struct Capture {
    pub world: Option<String>,
    pub percent: Option<u32>,
    #[serde(default)]
    pub walk: bool,
    #[serde(default)]
    pub map: bool,
}

fn recording(sample: &thrum_render::runtime::FrameSample) -> Option<Value> {
    let s = sample.command_recording.as_ref()?;
    let pair = |v: &thrum_render::runtime::RecordingSpan| json!({"wallNs":v.wall_ns,"threadNs":v.thread_ns});
    Some(
        json!({"prepare":pair(&s.prepare),"scene":pair(&s.scene),"output":pair(&s.output),
        "finish":pair(&s.finish),"submit":pair(&s.submit),"commands":s.direct_commands,
        "draws":s.prepared_draws,"commandBuffers":s.command_buffers}),
    )
}

pub fn measure(
    driver: &mut Offscreen<SkyGame>,
    clock: &mut impl FnMut() -> Duration,
    count: usize,
    motor: &Shared,
    assets: &Assets,
    cover: &crate::scatter::Monitor,
    out: &Path,
    pipelined: bool,
    caps: &thrum_render::capabilities::DeviceCapabilities,
    capture: &Capture,
    fps: u32,
    output: [u32; 2],
) -> Result<()> {
    let mut samples = Vec::new();
    let mut passes: BTreeMap<String, f64> = BTreeMap::new();
    let mut timed = 0;
    let mut names = Vec::new();
    let mut intervals = Vec::new();
    let warmup = 20;
    let timing = std::env::var_os("GROVE_NO_TIMING").is_none();
    driver.set_timing_requested(timing);
    let omissions = driver.omissions();
    if count == 0 {
        return Err("Expected at least one benchmark frame".into());
    }
    let mut run_start = Instant::now();
    let mut last = run_start;
    let mut submitted = 0;
    let mut pending = std::collections::VecDeque::new();
    let mut polls = 0u64;
    let depth = if pipelined { 2 } else { 1 };
    for i in 0..count + warmup {
        if i == warmup {
            if !pending.is_empty() {
                return Err("Pending warmup work".into());
            }
            motor.lock().unwrap().begin(!capture.walk)?;
            driver.invalidate_history();
            run_start = Instant::now();
            last = run_start;
        }
        let limit = if i < warmup { warmup } else { warmup + count };
        while submitted < limit && pending.len() < depth {
            let t = clock();
            let start = Instant::now();
            let frame = driver.step_at(t)?;
            let sent = start.elapsed();
            if !frame.submitted {
                return Err("Benchmark skipped a submission".into());
            }
            let walk = motor.lock().unwrap();
            let order = driver.last_submission().ok_or("Missing submission")?;
            pending.push_back((
                start,
                sent,
                walk.pose(),
                walk.state(),
                metrics(assets),
                crate::scatter::reading(cover),
                caps.resident_device_bytes(),
                order,
            ));
            submitted += 1;
        }
        let (start, sent, pose, state, draw, live, device_bytes, order) = pending.pop_front().unwrap();
        let sample = loop {
            if let Some(s) = driver.completed()? {
                break s;
            }
            if start.elapsed().as_secs() > 30 {
                return Err("GPU completion timeout".into());
            }
            // A timer wait keeps the owner cool without a scheduler yield that
            // can hold a completed image for an additional scheduling quantum.
            polls += 1;
            std::thread::sleep(Duration::from_micros(110));
        };
        let end = Instant::now();
        if sample.submission_order != order {
            return Err("Sample did not match submitted pose".into());
        }
        if i < warmup {
            continue;
        }
        let latency = end - start;
        let duration = if pipelined { end - last } else { latency };
        last = end;
        let gpu = sample.gpu_pass_ns.as_ref();
        if let Some(steps) = gpu {
            timed += 1;
            if names.is_empty() {
                names = steps.passes().iter().map(|s| s.name.to_string()).collect();
            }
            for step in steps.passes() {
                *passes.entry(step.name.to_string()).or_insert(0.) += step.nanoseconds * 1e-3;
            }
        }
        intervals.push(duration.as_micros() as u64);
        samples.push(json!({"cover":live,"elapsedUs":duration.as_micros() as u64,"submitUs":sent.as_micros() as u64,
            "tick":sample.tick,"order":sample.submission_order,"eye":pose.eye,"at":pose.at,"fov":pose.fov,"move":state,"latencyUs":latency.as_micros() as u64,
            "width":sample.render_extent[0],"height":sample.render_extent[1],
            "residentDeviceBytes":device_bytes,"hostUploadBytes":sample.uploaded_bytes,
            "wallUs":sample.wall.as_micros() as u64,"tickUs":sample.tick_cpu.as_micros() as u64,
            "extractUs":sample.extract_cpu.as_micros() as u64,"uploadUs":sample.upload_cpu.as_micros() as u64,
            "recording":recording(&sample),"gpuPassNs":gpu.map(|g|g.passes().iter().map(|p|p.nanoseconds).collect::<Vec<_>>()),
            "encodeUs":sample.encode_cpu.as_micros() as u64,
            "gpuSpanUs":gpu.and_then(|g|g.timed_pass_span_nanoseconds()).map(|v|v*1e-3),
            "gpuSumUs":gpu.map(|g|g.sum()*1e-3),"timingFault":sample.timing_fault,"draw":draw}));
    }
    for value in passes.values_mut() {
        *value /= f64::from(timed);
    }
    let mut expensive: Vec<_> = passes.iter().collect();
    expensive.sort_by(|x, y| y.1.total_cmp(x.1));
    intervals.sort();
    let (_, bytes, store) = driver.scene_storage();
    let kind = if pipelined {
        "Thrum Metal inter-completion time, two in flight, no image capture"
    } else {
        "Thrum Metal serial completion, no image capture"
    };
    let seconds = (last - run_start).as_secs_f64();
    let summary: Value = json!({
        "recipe":format!("{:?}",caps.recipe()),"output":output,"requestedPercent":capture.percent.unwrap_or(100),
        "speed":if capture.walk {"walk"} else {"sprint"},"simulationHz":fps,
        "kind":kind,"frames":count,"depth":depth,"timestamps":timing,"diagnostics":cfg!(feature="diagnostics"),"polls":polls,"wallSeconds":seconds,"fps":count as f64/seconds,
        "warmup":warmup,"timed":timed,"omissions":driver.omissions()-omissions,
        "p50Us":intervals[count/2],"p95Us":intervals[count*95/100],"p99Us":intervals[count*99/100],
        "maxUs":intervals[count-1],"over16ms67":intervals.iter().filter(|v|**v>16_666).count(),
        "surfaceBytes":bytes,"topPassMeanUs":expensive.into_iter().take(12).collect::<Vec<_>>(),
        "finish":motor.lock().unwrap().state()});
    println!("{}", summary);
    fs::write(
        out.join("measure.json"),
        serde_json::to_string(
            &json!({"renderer":"Thrum Metal offscreen","world":capture.world,"fps":fps,"summary":summary,"storage":store,"passMeanUs":passes,"passNames":names,"samples":samples}),
        )?,
    )?;
    Ok(())
}
