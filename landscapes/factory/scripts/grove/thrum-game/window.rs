// Mac shell evidence. A display record is a surface present notification.
// The data here cannot tell when a physical panel scanned out a picture.
use std::time::Instant;
use thrum_render::runtime::{FrameError, FrameSample, SubmittedImage};

#[derive(Default)]
struct Log {
    display: Vec<Value>,
    completed: Vec<Value>,
    pictures: Vec<Value>,
    error: Option<String>,
    recipe: String,
}
struct Study {
    start: Instant,
    walk: bool,
    playing: bool,
    record: bool,
    request: u64,
    out: std::path::PathBuf,
    log: Arc<Mutex<Log>>,
    monitor: crate::scatter::Monitor,
}
impl Study {
    fn display(&mut self, display: thrum_app::DisplayRecord, motor: &Shared, game: &mut SkyGame) {
        let now = self.start.elapsed().as_micros() as u64;
        let mut log = self.log.lock().unwrap();
        if !self.playing && log.error.is_none() {
            match game.poll_status() {
                Some(crate::ContentStatus::Drawn(_)) => {
                    match motor.lock().unwrap().begin(!self.walk) {
                        Ok(()) => self.playing = true,
                        Err(e) => log.error = Some(e.to_string()),
                    }
                }
                Some(crate::ContentStatus::Failed(e)) => log.error = Some(e),
                _ => {}
            }
        }
        let (pose, state) = {
            let m = motor.lock().unwrap();
            (m.pose(), m.state())
        };
        let cover = crate::scatter::reading(&self.monitor);
        log.display
            .push(json!({"presentUs":now,"submission":display.submission,
            "backing":display.output.backing_extent,"output":display.output.output_extent,
            "playing":self.playing,"eye":pose.eye,"at":pose.at,"fov":pose.fov,
            "move":state,"cover":cover}));
    }
    fn completed(&mut self, s: &FrameSample) {
        let completed = self.start.elapsed().as_micros() as u64;
        self.log.lock().unwrap().completed.push(json!({"finishedUs":completed,
            "submission":s.submission_order,"observationUs":s.observation.as_micros() as u64,
            "wallUs":s.wall.as_micros() as u64,"renderUs":s.render_cpu.as_micros() as u64,
            "tick":s.tick,"presented":s.surface_presented,"timed":s.timing_requested,
            "visualAge":s.visual_age_ticks,"drops":s.dropped_presentation,
            "fault":s.surface_fault.is_some(),"render":s.render_extent,"output":s.output.output_extent,
            "governor":s.governor.as_ref().map(|g|format!("{:?}",g.state))}));
    }
    fn receive(&mut self, id: u64, image: std::result::Result<SubmittedImage, FrameError>) {
        let mut log = self.log.lock().unwrap();
        if id != self.request {
            log.error = Some("Mismatched picture reply".into());
            return;
        }
        match image {
            Ok(p) => {
                let file = format!("{:05}.png", log.pictures.len());
                let elapsed = p.submitted_at.saturating_duration_since(self.start);
                if let Err(e) = crate::png(&self.out.join(&file), &p) {
                    log.error = Some(e.to_string());
                    return;
                }
                log.pictures.push(json!({"file":file,"submission":p.sample.submission_order,
                    "submittedUs":elapsed.as_micros() as u64,"tick":p.sample.tick,"extent":p.extent}));
                self.request += 1;
            }
            Err(e) => log.error = Some(e.to_string()),
        }
    }
}

fn render_scale(percent:Option<u32>)->Result<Option<thrum_render::synthetic::RenderScale>>{
    let scale = if let Some(p) = percent.filter(|n| *n < 100) {
        Some(
            thrum_render::synthetic::RenderScale::STEPS
                .into_iter()
                .find(|s| s.percent() as u32 == p)
                .ok_or("Unsupported Metal scale")?,
        )
    } else {
        None
    };
    Ok(scale)
}
pub fn study(
    sky: SkyGame,
    motor: Shared,
    extent: [u32; 2],
    percent: Option<u32>,
    path: &std::path::Path,
    walk: bool,
    monitor: crate::scatter::Monitor,
    assets: crate::Assets,
) -> Result<()> {
    let mut config = Config::new("grove", "Grove  /  Thrum  ·  Walk");
    config.window_size = extent;
    let log = Arc::new(Mutex::new(Log::default()));
    let record = std::env::var_os("GROVE_PICTURES").is_some();
    let study = Study {
        start: Instant::now(),
        walk,
        playing: false,
        record,
        request: 1,
        out: path.to_path_buf(),
        log: log.clone(),
        monitor,
    };
    let scale=render_scale(percent)?;
    thrum_app::run_until_closed(config, move || {
        Ok::<_, GameError>(Window {
            sky,
            motor,
            study: Some(study),
            scale,
        })
    });
    let log = log.lock().unwrap();
    let report = json!({"renderer":"Thrum / macOS Metal window","recipe":log.recipe,"percent":percent,
      "walk":walk,"record":record,"frames":log.display,"samples":log.completed,"pictures":log.pictures,
      "error":log.error,"draw":crate::metrics(&assets)});
    std::fs::write(path.join("window.json"), serde_json::to_vec(&report)?)?;
    if let Some(error) = &log.error {
        return Err(error.to_owned().into());
    }
    Ok(())
}
