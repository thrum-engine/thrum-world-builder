//! One kinematic motor for the native window and deterministic test drives.
//! Its footprint is independent of the view. Nothing here authors placements.
use crate::{Result, Shot};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
};
use thrum_app::{KeyCode, sky::SkyGame};

include!("support.rs");
#[derive(Deserialize)]
struct Checkpoint {
    knot: usize,
    target: [f64; 2],
    tolerance: f64,
}
impl Checkpoint {
    fn distance(&self, x: f32, z: f32) -> f64 {
        (f64::from(x) - self.target[0]).hypot(f64::from(z) - self.target[1])
    }
}
#[derive(Default, Deserialize)]
pub struct Survey {
    #[serde(default)]
    checkpoints: Vec<Checkpoint>,
}

// Recording cues belong to the observer. They never influence movement,
// level of detail thresholds, eligibility of a cell, or manual controls.
#[derive(Deserialize)]
pub struct Interest {
    at: f32,
    towards: [f32; 3],
    strength: f32,
    radius: f32,
}
fn ease(x: f32, a: f32, b: f32) -> f32 {
    let v = ((x - a) / (b - a)).clamp(0., 1.);
    v * v * (3. - 2. * v)
}
pub type Shared = Arc<Mutex<Motor>>;
// A busy browser can present once for several simulation ticks. During a
// measurement retain the actual camera and foot at each fixed update.
// Match the precision of the JSON status sampled by the host at presentation.
#[cfg(target_arch = "wasm32")]
#[derive(serde::Serialize)]
struct RouteStep {
    ticks: u64,
    metres: f64,
    foot: [f64; 3],
    eye: [f64; 3],
    at: [f64; 3],
    fov: f64,
    blocked: u64,
    grounded: bool,
}

pub struct Motor {
    pub(super) ground: Ground,
    start: [f32; 4],
    x: f32,
    z: f32,
    y: f32,
    head: f32,
    yaw: f32,
    pitch: f32,
    fov: f32,
    continuous: bool,
    survey: Survey,
    reached: Vec<(u64, f32, f32)>,
    looks: Vec<Interest>,
    held: BTreeSet<KeyCode>,
    speed: Option<f32>,
    leg: usize,
    metres: f32,
    wading: f32,
    deepest: f32,
    ticks: u64,
    blocked: u64,
    live: bool,
    mouse: bool,
    pub active: bool,
    #[cfg(target_arch = "wasm32")]
    trace: Option<Vec<RouteStep>>,
}
impl Motor {
    pub fn load(definition: &[u8], data: &[u8], shot: &Shot, live: bool) -> Result<Self> {
        let ground = Ground::from_bytes(definition,data)?;
        let [x, _, z] = shot.eye;
        let y = ground.at(x, z);
        let yaw = (shot.at[0] - x).atan2(z - shot.at[2]);
        let pitch = (shot.at[1] - shot.eye[1]).atan2((shot.at[0] - x).hypot(shot.at[2] - z));
        if live && !ground.admits(x, z, y) {
            return Err("Opening eye is obstructed. Choose a safe landmark".into());
        }
        Ok(Self {
            ground,
            start: [x, z, yaw, pitch],
            x,
            z,
            y,
            head: y,
            yaw,
            pitch,
            fov: shot.fov,
            continuous: false,
            survey: Survey::default(),
            reached: Vec::new(),
            looks: Vec::new(),
            held: BTreeSet::new(),
            speed: None,
            leg: 0,
            metres: 0.,
            wading: 0.,
            deepest: 0.,
            ticks: 0,
            blocked: 0,
            live,
            active: live,
            mouse: live,
            #[cfg(target_arch = "wasm32")]
            trace: None,
        })
    }
    pub fn visit(&mut self, route: Vec<[f32; 2]>, looks: Vec<Interest>, survey: Survey) -> Result<()> {
        if route.len() < 2
            || route.len() > 32000
            || route.iter().flatten().any(|v| !v.is_finite())
            || (self.x - route[0][0]).hypot(self.z - route[0][1]) > 0.02
        {
            return Err("Invalid route at opening landmark".into());
        }
        if looks.iter().any(|q| {
            !q.at.is_finite()
                || q.at < 0.
                || !q.radius.is_normal()
                || q.radius < 0.
                || !(0.0..=1.0).contains(&q.strength)
                || q.towards.iter().any(|v| !v.is_finite())
        }) {
            return Err("Invalid interest along route".into());
        }
        if survey.checkpoints.len() > 128 || survey.checkpoints.iter().enumerate().any(|(i, s)| {
            s.knot >= route.len() || (i > 0 && s.knot < survey.checkpoints[i - 1].knot)
                || !s.tolerance.is_finite() || s.tolerance <= 0.
                || s.target.iter().any(|v| !v.is_finite())
                || s.distance(route[s.knot][0], route[s.knot][1]) > s.tolerance + 0.0001
        }) {
            return Err("Invalid checkpoints along route".into());
        }
        self.survey = survey;
        self.reached.clear();
        self.looks = looks;
        self.ground.path = route;
        self.continuous = true;
        Ok(())
    }
    pub fn begin(&mut self, fast: bool) -> Result<()> {
        if self.leg == 0 {
            if self.ground.path.len() < 2 {
                return Err("No traversable route inside this study".into());
            }
            let [x, z] = self.ground.path[0];
            self.x = x;
            self.z = z;
            self.y = self.ground.at(x, z);
            self.head = self.y;
            if !self.ground.admits(x, z, self.y) {
                return Err("Replay start blocked".into());
            }
            if !self.confirm_stops(0) {
                return Err("Opening misses a required stop".into());
            }
            self.leg = 1;
        }
        self.speed = Some(if fast {
            self.ground.player.sprint_mps
        } else {
            self.ground.player.walk_mps
        });
        self.active = true;
        Ok(())
    }
    // At a turn the normal 46 mm look-ahead can just miss a tight
    // destination. Stay on this leg until the actual foot enters every
    // required disc here, including consecutive stops sharing one knot.
    fn confirm_stops(&mut self, tick: u64) -> bool {
        while let Some(stop) = self.survey.checkpoints.get(self.reached.len()) {
            if stop.knot > self.leg {
                break;
            }
            if stop.distance(self.x, self.z) > stop.tolerance + 0.0001 {
                return false;
            }
            self.reached.push((tick, self.x, self.z));
        }
        true
    }
    // Build the receipt once, outside the measured frame loop.
    pub fn arrivals(&self) -> Value {
        let rows: Vec<_> = self.survey.checkpoints.iter().enumerate().map(|(i, stop)| {
            let arrival = self.reached.get(i).map(|&(tick, x, z)| {
                json!({"tick":tick,"at":[f64::from(x),f64::from(z)],"offset":stop.distance(x,z)})
            });
            json!({"knot":stop.knot,"target":stop.target,"tolerance":stop.tolerance,"arrival":arrival})
        }).collect();
        json!(rows)
    }
    pub fn pose(&self) -> Shot {
        let eye = [self.x, self.head + self.ground.player.eye_height, self.z];
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Shot {
            eye,
            at: [eye[0] + cp * sy, eye[1] + sp, eye[2] - cp * cy],
            fov: self.fov,
            name: "Roam".into(),
            follow: true,
        }
    }
    pub fn state(&self) -> Value {
        json!({"foot":[self.x,self.y,self.z],"travelM":self.metres,"ticks":self.ticks,
            "wadedM":self.wading,"maxDepthM":self.deepest,"leg":self.leg,"knots":self.ground.path.len(),"blocked":self.blocked,
            "grounded":self.ground.admits(self.x,self.z,self.y),"solids":self.ground.solids.len()})
    }
    fn translate(&mut self, dx: f32, dz: f32) {
        let max_step = self.ground.player.radius.min(self.ground.step) * 0.45;
        let n = (dx.hypot(dz) / max_step).ceil().max(1.) as usize;
        let dx = dx / n as f32;
        let dz = dz / n as f32;
        for _ in 0..n {
            let (x, z) = (self.x, self.z);
            for (u, v) in [(dx, dz), (dx, 0.), (0., dz)] {
                if u == 0. && v == 0. {
                    continue;
                }
                if self.ground.admits(x + u, z + v, self.y) {
                    self.x += u;
                    self.z += v;
                    break;
                }
            }
            if self.x == x && self.z == z && (dx != 0. || dz != 0.) {
                self.blocked += 1;
            }
            let stride = (self.x - x).hypot(self.z - z);
            self.metres += stride;
            self.y = self.ground.at(self.x, self.z);
            if let Some([level, fall]) = self.ground.water {
                let depth = level - self.z * fall - self.y;
                if depth > 0. {
                    self.wading += stride;
                    self.deepest = self.deepest.max(depth);
                }
            }
        }
    }
    fn replay(&mut self, dt: f32) {
        let last = self.ground.path.len() - 1;
        let [x, z] = self.ground.path[self.leg];
        let dx = x - self.x;
        let dz = z - self.z;
        let len = dx.hypot(dz);
        let [a, b] = self.ground.path[last.min(self.leg + 6)];
        let t = self.ticks as f32 * dt;
        let mut wanted = (a - self.x).atan2(self.z - b) + 0.155 * (t * 0.474 + 0.86).sin();
        let mut pitch = -0.119 + 0.076 * (t * 0.486).sin() - 0.065 * (t * 0.744 + 0.31).sin();
        if self.continuous {
            let reach = (a - self.x).hypot(b - self.z);
            if reach < 0.24 {
                wanted = self.yaw;
            }
            let rise = self.ground.at(a, b) - self.head;
            pitch += 0.87 * rise.atan2(reach.max(1.7)).clamp(-0.25, 0.68);
            for cue in &self.looks {
                let fade = 1. - ease((self.metres - cue.at).abs(), 0., cue.radius);
                if fade <= 0. {
                    continue;
                }
                let [x, y, z] = cue.towards;
                let horizontal = (x - self.x).hypot(self.z - z);
                let delta = (x - self.x).atan2(self.z - z) - wanted;
                let offset = delta.sin().atan2(delta.cos());
                let weight = cue.strength
                    * fade
                    * ease(horizontal, 0.6, 1.8)
                    * (1. - ease(offset.abs(), 1.69, 2.77));
                wanted += weight * offset;
                let target = (y - self.head - self.ground.player.eye_height).atan2(horizontal);
                pitch += weight * (target - pitch);
            }
        }
        let d = wanted - self.yaw;
        self.yaw = if self.ticks == 0 && !self.continuous {
            wanted
        } else if self.continuous {
            let gain = (1.0 - (-1.73 * dt).exp()) * (t * 0.83).min(1.0);
            let delta = gain * d.sin().atan2(d.cos());
            self.yaw + delta.clamp(-0.74 * dt, 0.74 * dt)
        } else {
            self.yaw + d.sin().atan2(d.cos()) * (1. - (-2.32 * dt).exp())
        };
        self.pitch = if self.continuous {
            let tilt = (pitch.clamp(-0.67, 0.87) - self.pitch) * (1.0 - (-2.44 * dt).exp());
            self.pitch + tilt.clamp(-0.49 * dt, 0.49 * dt)
        } else {
            pitch
        };
        let step = (self.speed.unwrap() * dt).min(len) / len.max(1e-6);
        self.translate(dx * step, dz * step);
        if (x - self.x).hypot(z - self.z) < 0.046 && self.confirm_stops(self.ticks + 1) && self.leg < last {
            self.leg += 1
        }
    }
    fn manual(&mut self, dt: f32) {
        use KeyCode::*;
        let key = |k| u8::from(self.held.contains(&k)) as f32;
        let speed = if key(ShiftLeft) + key(ShiftRight) > 0. {
            self.ground.player.sprint_mps
        } else {
            self.ground.player.walk_mps
        };
        self.yaw += (key(ArrowRight) - key(ArrowLeft)) * 1.6 * dt;
        self.pitch = (self.pitch + (key(ArrowUp) - key(ArrowDown)) * 1.18 * dt).clamp(-1.5, 1.5);
        let (sin, cos) = self.yaw.sin_cos();
        let (u, v) = (key(KeyD) - key(KeyA), key(KeyW) - key(KeyS));
        let scale = speed * dt / u.hypot(v).max(1.);
        self.translate((cos * u + sin * v) * scale, (sin * u - cos * v) * scale);
    }
    pub fn step(&mut self, dt: f32) {
        if !self.active {
            return;
        }
        if self.live {
            self.manual(dt)
        } else {
            self.replay(dt)
        }
        self.head += (self.y - self.head) * (1. - (-16. * dt).exp());
        self.ticks += 1;
    }
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * 0.002;
        self.pitch = (self.pitch - dy * 0.002).clamp(-1.5, 1.5);
    }
    pub fn key(&mut self, k: KeyCode, on: bool) -> bool {
        use KeyCode::*;
        match k {
            KeyR => {
                if on {
                    [self.x, self.z, self.yaw, self.pitch] = self.start;
                    self.y = self.ground.at(self.x, self.z);
                    self.head = self.y;
                }
            }
            KeyM => {
                if on {
                    self.mouse = !self.mouse;
                }
            }
            KeyA | KeyS | KeyD | KeyW | ArrowLeft | ArrowRight | ArrowUp | ArrowDown
            | ShiftLeft | ShiftRight => {
                if on {
                    self.held.insert(k);
                } else {
                    self.held.remove(&k);
                }
            }
            _ => return false,
        }
        true
    }
    pub fn check(&mut self, fast: bool, mut steps: Option<&mut Vec<[f64; 3]>>) -> Result<Value> {
        self.begin(fast)?;
        if let Some(rows) = &mut steps {
            rows.push([self.x, self.y, self.z].map(f64::from));
        }
        for _ in 0..60 * 120 {
            self.step(1. / 60.);
            if let Some(rows) = &mut steps {
                rows.push([self.x, self.y, self.z].map(f64::from));
            }
            let [x, z] = *self.ground.path.last().unwrap();
            // A circuit can finish at its own start or cross the final
            // point much earlier. Distance alone cannot prove arrival.
            if self.leg + 1 == self.ground.path.len()
                && (self.x - x).hypot(self.z - z) < 0.045
                && self.reached.len() == self.survey.checkpoints.len()
            {
                let mut result = self.state();
                if !self.reached.is_empty() {
                    result["checkpoints"] = self.arrivals();
                }
                return Ok(result);
            }
            if self.blocked > 90 {
                break;
            }
        }
        Err(format!("Traversal stalled near {}", self.state()).into())
    }
}
#[cfg(target_arch = "wasm32")]
impl Motor {
    pub fn begin_trace(&mut self) -> Result<()> {
        if self.live || !self.active || self.ticks != 0 || self.trace.is_some() {
            return Err("Begin a tour before measuring its route".into());
        }
        self.trace = Some(Vec::with_capacity(4096));
        self.observe(&self.pose().camera());
        Ok(())
    }

    fn observe(&mut self, camera: &thrum_app::sky::Camera) {
        if let Some(trace) = &mut self.trace {
            if trace.len() < 65_536 {
                trace.push(RouteStep {
                    ticks: self.ticks,
                    metres: self.metres.into(),
                    foot: [self.x, self.y, self.z].map(f64::from),
                    eye: camera.position.map(f64::from),
                    at: camera.target.map(f64::from),
                    fov: camera.vertical_fov_degrees.into(),
                    blocked: self.blocked,
                    grounded: false,
                });
            }
        }
    }

    pub fn end_trace(&mut self) -> Result<String> {
        let mut trace = self.trace.take().ok_or("Missing route measurement")?;
        if self.ticks + 1 != trace.len() as u64 {
            return Err("Route measurement incomplete. Use a shorter benchmark".into());
        }
        // The support surface is immutable. Check each contact and encode
        // the proof after the last timed callback.
        for step in &mut trace {
            let [x, y, z] = step.foot.map(|v| v as f32);
            step.grounded = self.ground.admits(x, z, y);
        }
        Ok(serde_json::to_string(&trace)?)
    }
}
#[cfg(not(target_arch = "wasm32"))]
include!("reach.rs");

pub fn bind(game: SkyGame, motor: Shared, camera: Arc<Mutex<thrum_app::sky::Camera>>) -> SkyGame {
    game.and_fixed_update(move |tick, dt| {
        let mut walk = motor.lock().unwrap();
        if tick > 0 && walk.active {
            walk.step(dt.as_secs_f32());
            let view = walk.pose().camera();
            #[cfg(target_arch = "wasm32")]
            walk.observe(&view);
            *camera.lock().unwrap() = view;
        }
    })
}

// Only platform input is added. The same game, host and clock drive the
// offscreen proof. The user-facing window is opt-in via the play command.
#[cfg(target_os = "macos")]
pub use window::{open,study};
#[cfg(target_os = "macos")]
mod window {
    use super::*;
    use thrum_app::{
        Config, Game, GameError, Gpu, KeyResponse, PointerEvent, Prepared, sky::Controls,
    };
    use thrum_render::runtime::FrameHost;
    include!("window.rs");
    struct Window {
        sky: SkyGame,
        motor: Shared,
        scale: Option<thrum_render::synthetic::RenderScale>,
        study: Option<Study>,
    }
    impl Game for Window {
        type World = <SkyGame as Game>::World;
        type Scene = <SkyGame as Game>::Scene;
        type Edits = <SkyGame as Game>::Edits;
        type Readback = <SkyGame as Game>::Readback;
        async fn prepare<'a>(
            &'a mut self,
            gpu: Gpu<'a>,
            notify: Box<dyn Fn() + Send>,
        ) -> std::result::Result<Prepared<Self::World, Self::Scene>, GameError> {
            if let Some(s)=&self.study{
                s.log.lock().unwrap().recipe=format!("{:?}",gpu.capabilities.recipe());
            }
            let mut ready=self.sky.prepare(gpu, notify).await?;
            if let Some(scale)=self.scale {ready.host.set_render_scale(scale)?;}
            Ok(ready)
        }
        fn observe_display(&mut self,d:thrum_app::DisplayRecord){
            if let Some(s)=&mut self.study {s.display(d,&self.motor,&mut self.sky);}
        }
        fn observe_frame(&mut self,sample:&FrameSample){
            if let Some(s)=&mut self.study {s.completed(sample);}
        }
        fn frame_timing_demand(&self)->Option<bool>{
            if self.study.is_some(){Some(std::env::var_os("GROVE_TIMESTAMPS").is_some())}else{None}
        }
        fn picture_request(&self)->Option<u64>{
            self.study.as_ref().filter(|s|s.record&&s.playing).map(|s|s.request)
        }
        fn observe_picture(&mut self,id:u64,image:std::result::Result<SubmittedImage,FrameError>){
            if let Some(s)=&mut self.study{s.receive(id,image);}
        }
        fn controls(&self) -> &Controls {
            self.sky.controls()
        }
        fn controls_mut(&mut self) -> &mut Controls {
            self.sky.controls_mut()
        }
        fn take_edits(&mut self) -> (Self::Edits, Option<bool>) {
            self.sky.take_edits()
        }
        fn frame_edits(&mut self) -> Self::Edits {
            self.sky.frame_edits()
        }
        fn replay(&self) -> Self::Edits {
            self.sky.replay()
        }
        fn apply(
            host: &mut FrameHost<Self::World, Self::Scene>,
            edits: Self::Edits,
        ) -> std::result::Result<(), GameError> {
            SkyGame::apply(host, edits)
        }
        fn readback(host: &FrameHost<Self::World, Self::Scene>) -> Self::Readback {
            SkyGame::readback(host)
        }
        fn observe(&mut self, val: Self::Readback) {
            self.sky.observe(val)
        }
        fn key(
            &mut self,
            code: KeyCode,
            pressed: bool,
        ) -> std::result::Result<KeyResponse, GameError> {
            Ok(if self.motor.lock().unwrap().key(code, pressed) {
                KeyResponse::Input
            } else {
                KeyResponse::Ignored
            })
        }
        fn pointer_capture(&self) -> Option<bool> {
            Some(self.motor.lock().unwrap().mouse)
        }
        fn pointer_event(&mut self, e: PointerEvent) {
            if let PointerEvent::Motion([dx, dy]) = e {
                let mut w = self.motor.lock().unwrap();
                if w.mouse {
                    w.look(dx, dy);
                }
            }
        }
        fn focus_lost(&mut self) -> std::result::Result<(), GameError> {
            let mut m = self.motor.lock().unwrap();
            m.held.clear();
            m.mouse = false;
            Ok(())
        }
    }
    pub fn open(sky: SkyGame, motor: Shared, extent: [u32; 2], percent:Option<u32>)->Result<()> {
        let mut config = Config::new("grove", "Grove  /  Thrum");
        config.window_size = extent;
        let scale=render_scale(percent)?;
        thrum_app::run_until_closed(config, move || Ok::<_, GameError>(Window { sky, motor, scale, study:None }));
        Ok(())
    }
}
