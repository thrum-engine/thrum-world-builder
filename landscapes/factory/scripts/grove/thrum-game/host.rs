//! Read a published environment into the receiving game's existing Thrum sky.
//! The caller owns its clock, gameplay, camera, inputs, lighting and surface.
include!("composition.rs");
mod support {
    use super::{Deserialize, Result};
    include!("support.rs");
}
pub use support::Ground;
#[cfg(feature = "npc")]
pub mod sites;
use thrum_asset_gpu::CookedSource;

/// The renderer uses the same scene inputs as the standalone WebGPU and
/// Metal playtests. Network hosts can bring their own verified feed.
pub struct Parts {
    pub scene: Vec<u8>,
    pub plants: Vec<u8>,
    pub channel: Vec<u8>,
    pub walk: Vec<u8>,
    pub floor: Vec<u8>,
    pub source: CookedSource,
    pub cover_root: String,
    pub device: Option<(thrum_asset::Profile, u64)>,
}

pub struct Environment {
    recipe: Manifest,
    ground: Ground,
    data: Parts,
}

/// Read-only counters for a game or an automated playtest.
#[derive(Clone)]
pub struct Observer {
    assets: Assets,
    water: WaterReport,
    cover: scatter::Monitor,
    models: usize,
}

impl Observer {
    pub fn report(&self) -> serde_json::Value {
        json!({"models":self.models,"draw":metrics(&self.assets),
            "cover":scatter::reading(&self.cover),"river":self.water.is_some()})
    }
}

pub struct Mounted {
    pub game: SkyGame,
    pub ground: Ground,
    pub observer: Observer,
}

impl Environment {
    pub fn from_parts(mut data: Parts) -> std::result::Result<Self, Box<dyn Error>> {
        let recipe: Manifest = serde_json::from_slice(&data.scene)?;
        if recipe.shots.is_empty() || recipe.draws.is_empty() {
            return Err("Missing opening or geometry".into());
        }
        let ground = Ground::from_bytes(&data.walk, &data.floor)?;
        data.walk = Vec::new();
        data.floor = Vec::new();
        data.scene = Vec::new();
        Ok(Self {
            recipe,
            ground,
            data,
        })
    }
    pub fn ground(&self) -> &Ground {
        &self.ground
    }
    pub fn extent(&self) -> [u32; 2] {
        self.recipe.extent
    }
    pub fn sun(&self) -> [f32; 2] {
        self.recipe.sun
    }
    pub fn exposure(&self) -> f32 {
        self.recipe.exposure
    }
    /// World-space sources from fitted props and the selected lighting.
    /// Combine these with gameplay lights before attaching the scene.
    /// Attaching an environment leaves the host's lighting in control.
    pub fn local_lights(&self) -> Vec<thrum_app::sky::PointLight> {
        self.recipe.lights.iter().map(Light::point).collect()
    }
    pub fn eye(&self) -> [f32; 3] {
        self.recipe.shots[0].eye
    }
    pub fn sight(&self) -> [f32; 3] {
        self.recipe.shots[0].at
    }
    pub fn field_of_view(&self) -> f32 {
        self.recipe.shots[0].fov
    }

    /// The host may supply its own weather and colour treatment.
    pub fn without_weather(mut self) -> Self {
        self.recipe.weather = None;
        self
    }
    pub fn without_grading(mut self) -> Self {
        self.recipe.look = None;
        self
    }
    /// Separate collision and rendering for games with independent systems.
    pub fn split(self) -> (Ground, Scenery) {
        (
            self.ground,
            Scenery {
                recipe: self.recipe,
                data: self.data,
            },
        )
    }
    pub fn attach(self, game: SkyGame) -> std::result::Result<Mounted, Box<dyn Error>> {
        let (ground, scenery) = self.split();
        let (game, observer) = scenery.attach(game)?;
        Ok(Mounted {
            game,
            ground,
            observer,
        })
    }
}

pub struct Scenery {
    recipe: Manifest,
    data: Parts,
}
impl Scenery {
    pub fn attach(self, game: SkyGame) -> std::result::Result<(SkyGame, Observer), Box<dyn Error>> {
        let Self { recipe, data } = self;
        let scene = compose(
            recipe,
            Contents {
                cover_root: data.cover_root,
                rows: &data.plants,
                channel: &data.channel,
                source: data.source,
                device: data.device,
            },
            Some(game),
        )?;
        let observer = Observer {
            assets: scene.assets,
            water: scene.water,
            cover: scene.cover,
            models: scene.count,
        };
        Ok((scene.game, observer))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod local {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::{
        fs,
        path::{Component, Path, PathBuf},
    };

    #[derive(Deserialize)]
    struct Blob {
        path: PathBuf,
        sha256: String,
    }
    impl Blob {
        fn resolve(&self, base: &Path) -> Result<PathBuf> {
            if self
                .path
                .components()
                .any(|q| !matches!(q, Component::Normal(_)))
            {
                return Err("Expected a game-relative file".into());
            }
            let file = base.join(&self.path).canonicalize()?;
            if !file.starts_with(base) || !file.is_file() {
                return Err("Expected a file inside the game build".into());
            }
            Ok(file)
        }
        fn read(&self, base: &Path) -> Result<Vec<u8>> {
            let bytes = fs::read(self.resolve(base)?)?;
            if format!("{:x}", Sha256::digest(&bytes)) != self.sha256 {
                return Err(format!("Publication mismatch at {}", self.path.display()).into());
            }
            Ok(bytes)
        }
        fn parent(&self, base: &Path) -> Result<PathBuf> {
            self.read(base)?;
            Ok(self
                .resolve(base)?
                .parent()
                .ok_or("Missing directory")?
                .to_owned())
        }
    }
    #[derive(Deserialize)]
    struct Binding {
        schema: u32,
        id: String,
        scene: Blob,
        plants: Blob,
        walk: Blob,
        floor: Blob,
        water: Option<Blob>,
        scatter: Option<Blob>,
        head: Blob,
    }
    impl Environment {
        /// Open the world's current publication (for example build/grove, river-bend).
        /// All placement and terrain data is pinned to one generation.
        pub fn open(base: impl AsRef<Path>, id: &str) -> std::result::Result<Self, Box<dyn Error>> {
            if id.is_empty()
                || !id
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            {
                return Err("Invalid world identifier".into());
            }
            let base = base.as_ref().canonicalize()?;
            let file = base
                .join("mounts")
                .join(format!("{id}.json"))
                .canonicalize()?;
            if !file.starts_with(&base) {
                return Err("Expected a binding inside the build".into());
            }
            let b: Binding = serde_json::from_slice(&fs::read(file)?)?;
            if b.id != id || b.schema != 1 {
                return Err("Unsupported world binding".into());
            }
            let cover_root = if let Some(key) = b.scatter {
                key.parent(&base)?
                    .into_os_string()
                    .into_string()
                    .map_err(|_| "Expected a UTF-8 cache path")?
            } else {
                String::new()
            };
            let channel = b
                .water
                .map(|f| f.read(&base))
                .transpose()?
                .unwrap_or_default();
            let source = CookedSource::Store(b.head.parent(&base)?.into());
            let world = Self::from_parts(Parts {
                source,
                cover_root,
                channel,
                device: None,
                scene: b.scene.read(&base)?,
                plants: b.plants.read(&base)?,
                walk: b.walk.read(&base)?,
                floor: b.floor.read(&base)?,
            })?;
            if world.recipe.scatter.is_some() != !world.data.cover_root.is_empty()
                || world.recipe.water.is_some() != !world.data.channel.is_empty()
            {
                return Err("Incomplete world binding".into());
            }
            Ok(world)
        }
    }
}
