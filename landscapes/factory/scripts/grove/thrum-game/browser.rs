//! Same world, movement, authored shaders and engine as the Mac playtest.
//! The browser fetches just the selected products from a verified publication.
include!("composition.rs");
use thrum_app::{
    Game, KeyCode,
    web::{self, WebShell},
};
use thrum_asset::{AssetError, BrowserFetch, DevClient, Fetch, FetchReply, ProductKind, Profile};
use thrum_asset_gpu::{CookedSource, RemoteFeed};
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

// The uncompressed fallback is an independently budgeted generation.
// Never download full-resolution RGBA products just to throw them away.
struct Variant {
    portable: bool,
    client: BrowserFetch,
    origin: String,
    prefix: String,
}
impl Fetch for Variant {
    fn get(
        &self,
        url: &str,
    ) -> impl std::future::Future<Output = std::result::Result<FetchReply, AssetError>> + use<>
    {
        let target = if self.portable {
            format!(
                "{url}{}portable=1",
                if url.contains('?') { "&" } else { "?" }
            )
        } else {
            url.to_owned()
        };
        // DevClient intentionally accepts an origin. Resolve its trusted
        // endpoints under the same module directory as the game data.
        let path = target.strip_prefix(&self.origin).unwrap_or(&target);
        self.client.get(&format!("{}{path}", self.prefix))
    }
}
fn js(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
pub struct Valley {
    shell: WebShell<<SkyGame as Game>::World, <SkyGame as Game>::Scene>,
    scene: Scene,
    motor: walk::Shared,
    ready: bool,
    visit: bool,
    names: Vec<Shot>,
}

#[wasm_bindgen]
pub async fn open_valley(
    canvas: HtmlCanvasElement,
    origin: String,
    prefix: String,
    manifest: String,
    format: String,
    allowance: u32,
    plants: Vec<u8>,
    water: Vec<u8>,
    trail: Vec<u8>,
    floor: Vec<u8>,
    visit: bool,
) -> std::result::Result<Valley, JsValue> {
    std::panic::set_hook(Box::new(|err| web_sys::console::error_1(&js(err))));
    let mut spec: Manifest = serde_json::from_str(&manifest).map_err(js)?;
    let names = spec.shots.clone();
    if spec.extent != [canvas.width(), canvas.height()] || names.is_empty() || allowance == 0 {
        return Err(js("Canvas, camera or upload budget missing"));
    }
    let mut motor = walk::Motor::load(&trail, &floor, &names[0], !visit).map_err(js)?;
    if visit && let Some(route) = spec.route.take() {
        motor
            .visit(route, std::mem::take(&mut spec.looks), std::mem::take(&mut spec.survey))
            .map_err(js)?;
    }
    let motor = Arc::new(Mutex::new(motor));
    let choice = match format.as_str() {
        "BC7" => Profile::DesktopBc,
        "ASTC4x4" => Profile::AppleAstc,
        "RGBA8" => Profile::Portable,
        _ => return Err(js("Choose a supported texture profile")),
    };
    if prefix != origin && !prefix.starts_with(&format!("{origin}/")) {
        return Err(js("World data must be relative to this origin"));
    }
    let mut client = DevClient::new(
        Variant {
            portable: choice == Profile::Portable,
            client: BrowserFetch,
            origin: origin.clone(),
            prefix: prefix.clone(),
        },
        &origin,
    )
    .map_err(js)?;
    client.prefer(ProductKind::Texture, &[choice]);
    let generation = client
        .poll()
        .await
        .map_err(js)?
        .ok_or_else(|| js("No published game"))?;
    let source = CookedSource::Remote(RemoteFeed::new(generation));
    drop(client);
    let mut scene = mount(
        spec,
        Some(&motor),
        Contents {
            cover_root: prefix,
            rows: &plants,
            channel: &water,
            source,
            device: Some((choice, allowance as u64)),
        },
    )
    .map_err(js)?;
    drop((plants, water, trail, floor, manifest));
    let shell = web::create_game(
        canvas,
        thrum_render::capabilities::FIRST_DEVICE_GENERATION,
        &mut scene.game,
    )
    .await
    .map_err(js)?;
    Ok(Valley {
        shell,
        scene,
        motor,
        ready: false,
        visit,
        names,
    })
}

#[wasm_bindgen]
impl Valley {
    pub fn frame(&mut self, ms: f64) -> std::result::Result<bool, JsValue> {
        self.shell
            .frame_game(&mut self.scene.game, ms)
            .map_err(js)?;
        if let Some(reason) = self.shell.graphics_fault() {
            return Err(js(reason));
        }
        match self.scene.game.poll_status() {
            Some(ContentStatus::Failed(e)) => return Err(js(e)),
            Some(ContentStatus::Drawn(_)) => self.ready = true,
            _ => {}
        }
        Ok(self.ready)
    }
    pub fn start(&mut self, fast: bool) -> std::result::Result<(), JsValue> {
        if !self.ready {
            return Err(js("Waiting for the first drawn generation"));
        }
        let mut motor = self.motor.lock().map_err(js)?;
        if self.visit {
            motor.begin(fast).map_err(js)?;
        } else {
            motor.active = true;
        }
        *self.scene.camera.lock().map_err(js)? = motor.pose().camera();
        Ok(())
    }
    pub fn begin_trace(&mut self) -> std::result::Result<(), JsValue> {
        self.motor.lock().map_err(js)?.begin_trace().map_err(js)
    }
    pub fn end_trace(&mut self) -> std::result::Result<String, JsValue> {
        self.motor.lock().map_err(js)?.end_trace().map_err(js)
    }
    pub fn arrivals(&self) -> std::result::Result<String, JsValue> {
        Ok(self.motor.lock().map_err(js)?.arrivals().to_string())
    }
    /// Hand presentation to a game that owns the camera and motor.
    pub fn camera(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        a: f32,
        b: f32,
        c: f32,
        fov: f32,
    ) -> std::result::Result<(), JsValue> {
        if ![x, y, z, a, b, c, fov].into_iter().all(f32::is_finite)
            || !(1.0..179.0).contains(&fov)
            || (a - x).hypot(c - z) < 0.0001
        {
            return Err(js("Expected a finite view with a nonvertical direction"));
        }
        self.motor.lock().map_err(js)?.active = false;
        *self.scene.camera.lock().map_err(js)? = Camera::look_at([x, y, z], [a, b, c], fov);
        Ok(())
    }
    pub fn ground(&self) -> String {
        let w = self.motor.lock().unwrap();
        let g = &w.ground;
        json!({"bounds":g.bounds(),"radius":g.radius(),"eyeHeight":g.eye_height(),
               "walkMps":g.walk_speed(),"sprintMps":g.sprint_speed(),
               "trail":g.trail(),"obstacles":g.obstacles()})
        .to_string()
    }
    pub fn height(&self, x: f32, z: f32) -> Option<f32> {
        self.motor.lock().unwrap().ground.height(x, z)
    }
    pub fn water_depth(&self, x: f32, z: f32) -> Option<f32> {
        self.motor.lock().unwrap().ground.water_depth(x, z)
    }
    pub fn support(&self, x: f32, z: f32) -> Option<Vec<f32>> {
        self.motor
            .lock()
            .unwrap()
            .ground
            .support(x, z)
            .map(Vec::from)
    }
    pub fn advance(&self, x: f32, y: f32, z: f32, dx: f32, dz: f32) -> Option<Vec<f32>> {
        self.motor
            .lock()
            .unwrap()
            .ground
            .advance([x, y, z], dx, dz)
            .map(Vec::from)
    }
    pub fn set_view(&mut self, index: usize) -> std::result::Result<(), JsValue> {
        let shot = self
            .names
            .get(index)
            .ok_or_else(|| js("No such viewpoint"))?;
        self.motor.lock().map_err(js)?.active = false;
        *self.scene.camera.lock().map_err(js)? = shot.camera();
        Ok(())
    }
    pub fn look(&mut self, dx: f32, dy: f32) {
        if !self.visit && dx.is_finite() && dy.is_finite() {
            self.motor.lock().unwrap().look(dx, dy)
        }
    }
    pub fn key(&mut self, code: &str, pressed: bool) -> bool {
        use KeyCode::*;
        let value = match code {
            "KeyW" => KeyW,
            "KeyS" => KeyS,
            "KeyA" => KeyA,
            "KeyD" => KeyD,
            "ArrowLeft" => ArrowLeft,
            "ArrowRight" => ArrowRight,
            "ArrowUp" => ArrowUp,
            "ArrowDown" => ArrowDown,
            "ShiftLeft" => ShiftLeft,
            "ShiftRight" => ShiftRight,
            "KeyR" => KeyR,
            _ => return false,
        };
        !self.visit && self.motor.lock().unwrap().key(value, pressed)
    }
    pub fn adaptive(&mut self) -> bool {
        self.shell.enable_governor()
    }
    pub fn quality(&mut self, percent: u32) -> std::result::Result<(), JsValue> {
        use thrum_render::synthetic::RenderScale;
        self.shell
            .set_render_scale(match percent {
                100 => RenderScale::Native,
                85 => RenderScale::Percent85,
                75 => RenderScale::Percent75,
                67 => RenderScale::Percent67,
                50 => RenderScale::Half,
                _ => return Err(js("Unsupported scale")),
            })
            .map_err(js)
    }
    pub fn status(&self) -> String {
        let s = self.shell.status();
        // A fixed review view can be kilometres from the controller.
        // Keep camera telemetry aligned with the actual rendering lens.
        let eye = *self.scene.camera.lock().unwrap();
        let water=self.scene.water.as_ref().map(|w|{
           let r=w.lock().unwrap();
           json!({"kernel":r.kernel_path, "vertices":r.vertices,"indices":r.submitted_surface_indices, "flow":r.flow_bands_ran, "foam":r.foam.as_ref().map(|f|json!({"ticks":f.ticks,"dropped":f.dropped_ticks,"resets":f.resets})),"history":r.submitted_surface_history_valid})
        });
        let quality = self.shell.host().governor_frame().map(|g| {
            json!({
                "scale":format!("{:?}",g.state.scale),
                "tier":g.state.tier,"reason":format!("{:?}",g.state.reason),
                "budgetMs":g.budget.as_secs_f32()*1000.0, "source":format!("{:?}",g.source)
            })
        });
        let cost=self.shell.frame_cost().map(|r|json!({"acquire":r.acquire,"submit":r.submit,"present":r.present,"completion":r.completion}));
        json!({"cover":scatter::reading(&self.scene.cover),"quality":quality,"ready":self.ready,"adapter":s.adapter_name,"canvas":format!("{:?}",s.format),"extent":s.extent,
            "callbacks":s.callbacks,"presented":s.presented,"unavailable":s.unavailable,"overloads":s.overload_events,
            "refused":s.refused_ticks,"clamps":s.timestamp_clamps,"elapsed":s.last_frame.as_secs_f64(),
            "generation":s.generation,"cost":cost,"draw":metrics(&self.scene.assets),"groups":self.scene.count,
            "water":water,"eye":eye.position,"at":eye.target,"fov":eye.vertical_fov_degrees,"player":self.motor.lock().unwrap().state()}).to_string()
    }
    pub fn begin_capture(&mut self, id: u32) -> std::result::Result<(), JsValue> {
        self.shell.begin_submitted_capture(id as u64).map_err(js)
    }
    pub fn end_capture(&mut self) {
        self.shell.end_submitted_capture();
    }
    pub fn read_pixels(&mut self) -> std::result::Result<Option<Vec<u8>>, JsValue> {
        if let Some(image) = self.shell.next_submitted_image().map_err(js)? {
            let rgba = image.rgba.to_vec();
            self.shell.recycle_submitted_image(image);
            return Ok(Some(rgba));
        }
        Ok(None)
    }
    pub fn drain(&mut self) -> std::result::Result<bool, JsValue> {
        self.shell.poll_completed().map_err(js)
    }
}
