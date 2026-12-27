//! Close detail streams independently of the cooked landscape. A guard
//! band keeps the next cells warm. Neither the route nor the direction
//! the player faces is allowed to change which sites exist.
use crate::{ContentStatus, Result, SkyGame};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use thrum_render::{
    contribution::{
        ContributionFrame, ContributionPasses, SceneContribution, SceneSurface, ShadowBounds,
    },
    runtime::FrameError,
};
#[path = "scatter_gpu.rs"]
mod gpu;

const RECORD: usize = 28;
const BUDGET: usize = 256 * 1024;
const REQUESTS: usize = 6;
const VISIBLE: f32 = 11.5;
const SEEK: f32 = 14.5;
const KEEP: f32 = 17.5;
type Key = (i32, i32);
#[derive(Deserialize, Clone)]
struct Page {
    i: i32,
    j: i32,
    low: f32,
    high: f32,
    hash: String,
    #[serde(deserialize_with = "counts")]
    counts: [u32; 3],
}
fn counts<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<[u32; 3], D::Error> {
    let v = Vec::<u32>::deserialize(d)?;
    match v.as_slice() {
        [one] => Ok([*one, 0, 0]),
        [one, two] => Ok([*one, *two, 0]),
        [one, two, three] => Ok([*one, *two, *three]),
        _ => Err(serde::de::Error::custom(
            "Expected counts for gravel, optional grass and fallen needles",
        )),
    }
}
impl Page {
    fn size(&self) -> usize {
        self.counts.iter().map(|&x| x as usize * RECORD).sum()
    }
    fn bounds(&self, side: f32) -> ShadowBounds {
        let (x, z) = (self.i as f32 * side, self.j as f32 * side);
        ShadowBounds::new(
            [x - 0.59, self.low, z - 0.59],
            [x + side + 0.59, self.high, z + side + 0.59],
        )
        .unwrap()
    }
    fn distance(&self, side: f32, eye: [f32; 3]) -> f32 {
        let dx = (eye[0] - (self.i as f32 + 0.5) * side).abs() - 0.5 * side;
        let dz = (eye[2] - (self.j as f32 + 0.5) * side).abs() - 0.5 * side;
        dx.max(0.).hypot(dz.max(0.))
    }
}
#[derive(Deserialize)]
pub(crate) struct Layer {
    grain: Vec<u8>,
    chart: gpu::shingle::Chart,
    side: f32,
    pages: Vec<Page>,
}

#[derive(Default, Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Stats {
    sequence: usize,
    requests: usize,
    loaded: usize,
    evicted: usize,
    late: usize,
    returns: usize,
    received_bytes: usize,
    sent_bytes: usize,
    max_upload: usize,
    queued: usize,
    pending: usize,
    waiting: usize,
    missing: usize,
    misses_after_start: usize,
    active: usize,
    eye: [f32; 3],
    cells: Vec<Key>,
    extra_textures: usize,
    fixed_buffers: usize,
    bytes: usize,
    peak: usize,
    peak_bytes: usize,
    draws: usize,
    instances: usize,
    stones: usize,
    grasses: usize,
    needles: usize,
    stone_triangles: usize,
    stone_padding: usize,
    run_bytes: usize,
    grass_triangles: usize,
    needle_triangles: usize,
    tiers: [usize; 3],
    triangles: usize,
    current: usize,
    ready: bool,
    error: Option<String>,
}
pub(crate) type Monitor = Option<Arc<Mutex<Stats>>>;
pub(crate) fn reading(m: &Monitor) -> Option<Stats> {
    m.as_ref().map(|v| v.lock().unwrap().clone())
}

type Data = std::result::Result<Vec<u8>, String>;
type Inbox = Arc<Mutex<VecDeque<(Key, Data)>>>;
#[cfg(not(target_arch = "wasm32"))]
struct Fetcher(std::sync::mpsc::Sender<(Key, String)>);
#[cfg(not(target_arch = "wasm32"))]
impl Fetcher {
    fn new(root: String, inbox: Inbox) -> Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<(Key, String)>();
        std::thread::Builder::new()
            .name("ground-cover".into())
            .spawn(move || {
                for (key, hash) in rx {
                    let path = std::path::Path::new(&root).join(format!("{hash}.bin"));
                    let bytes = std::fs::read(path).map_err(|e| e.to_string());
                    inbox.lock().unwrap().push_back((key, bytes));
                }
            })?;
        Ok(Self(tx))
    }
    fn request(&self, key: Key, hash: &str) -> std::result::Result<(), String> {
        self.0
            .send((key, hash.to_owned()))
            .map_err(|e| e.to_string())
    }
}
#[cfg(target_arch = "wasm32")]
struct Fetcher(String, Inbox);
#[cfg(target_arch = "wasm32")]
impl Fetcher {
    fn new(origin: String, inbox: Inbox) -> Result<Self> {
        Ok(Self(origin, inbox))
    }
    fn request(&self, key: Key, hash: &str) -> std::result::Result<(), String> {
        use thrum_asset::{BrowserFetch, Fetch};
        let inbox = self.1.clone();
        let reply = BrowserFetch.get(&format!("{}/scatter/{hash}.bin", self.0));
        wasm_bindgen_futures::spawn_local(async move {
            let result = match reply.await {
                Ok(r) if r.status == 200 => Ok(r.body.to_vec()),
                Ok(r) => Err(format!("Page HTTP {}", r.status)),
                Err(e) => Err(e.to_string()),
            };
            inbox.lock().unwrap().push_back((key, result));
        });
        Ok(())
    }
}

// Group a page once at upload. Tight bounds on the anchors are used for
// distance. Expanded bounds on the deformed geometry are used for sight.
// Retire a draw only after every member has zero area in the shader.
#[derive(Copy, Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Kind {
    Stone,
    Grass,
    Needle,
}
struct Run {
    instances: std::ops::Range<u32>,
    bounds: ShadowBounds,
    lo: [f32; 3],
    hi: [f32; 3],
    far: f32,
    rounding: f32,
    kind: Kind,
}
impl Run {
    fn distance(&self, eye: [f32; 3]) -> f32 {
        let d = |i: usize| (self.lo[i] - eye[i]).max(eye[i] - self.hi[i]).max(0.);
        (d(0).powi(2) + d(1).powi(2) + d(2).powi(2)).sqrt()
    }
}

// Order a subcell by the reach of its largest particles. Adjacent runs
// coalesce into one draw whenever the same geometry covers both of them.
// Interleave cell bits to keep adjacent draws close in memory even on
// pages that straddle a negative world coordinate.
fn interleave(n: i32) -> u64 {
    let mut x = u64::from(n as u32);
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

fn organise(data: &mut [u8], page: &Page, body: [f32; 2]) -> std::result::Result<Vec<Run>, String> {
    let mut groups = BTreeMap::<(Kind, u64, usize, u64), Vec<[u8; RECORD]>>::new();
    let grass_start = page.counts[0] as usize;
    let needle_start = grass_start + page.counts[1] as usize;
    for (i, p) in data.chunks_exact(RECORD).enumerate() {
        let at = |j| f32::from_le_bytes(p[j..j + 4].try_into().unwrap());
        let (x, y, z, scale) = (at(0), at(4), at(8), at(12));
        let kind = if i >= needle_start {
            Kind::Needle
        } else if i >= grass_start {
            Kind::Grass
        } else {
            Kind::Stone
        };
        let valid = match kind {
            Kind::Stone => p[26] < 12,
            Kind::Grass => (12..24).contains(&p[26]),
            Kind::Needle => (24..28).contains(&p[26]) && scale <= 0.14,
        };
        if !x.is_finite()
            || !y.is_finite()
            || !z.is_finite()
            || !(0.001..=0.46).contains(&scale)
            || !valid
        {
            return Err("Invalid ground record".into());
        }
        let size = match kind {
            Kind::Stone => 1.,
            Kind::Grass => 1.,
            Kind::Needle => 2.,
        };
        // Most small gravel fades much sooner than a large river stone.
        // Within each 2 m square, keep neighbouring sizes contiguous,
        // but cull the four one-metre quadrants independently.
        let bin = if kind == Kind::Stone {
            [0.018, 0.027, 0.039, 0.055, 0.083].partition_point(|&r| r <= scale)
        } else {
            0
        };
        let cell =
            (interleave((x / size).floor() as i32) << 1) | interleave((z / size).floor() as i32);
        let key = (kind, cell >> 2, bin, cell & 3);
        groups.entry(key).or_default().push(p.try_into().unwrap());
    }
    let mut next = 0;
    let mut runs = Vec::with_capacity(groups.len());
    for ((kind, _, _, _), records) in groups {
        let start = next;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut radius = 0_f32;
        let mut across = 0_f32;
        let mut up = 0_f32;
        for p in records {
            let at = |j| f32::from_le_bytes(p[j..j + 4].try_into().unwrap());
            for n in 0..3 {
                lo[n] = lo[n].min(at(4 * n));
                hi[n] = hi[n].max(at(4 * n));
            }
            let r = at(12);
            radius = radius.max(r);
            if kind == Kind::Stone {
                let s = |i: usize| f32::from(i16::from_le_bytes([p[i], p[i + 1]])) / 32767.;
                let span = r * body[0] * s(16).hypot(s(18));
                across = across.max(span);
                up = up.max(r * body[1] + span * s(20).hypot(s(22)));
            }
            data[next * RECORD..(next + 1) * RECORD].copy_from_slice(&p);
            next += 1;
        }
        // Include support slope, wind and a small guard for quantisation.
        let (pad, reach) = match kind {
            Kind::Stone => (across + 0.015, 11.45_f32.min(3.8 + radius * 86.)),
            Kind::Grass => (
                gpu::BLADE_BOUND * radius + 0.015,
                9.63_f32.min(3.8 + radius * 36.),
            ),
            // A strip spans a chord up to 140 mm, 20% side bend and 125 mm rise.
            Kind::Needle => (0.18, 5.85),
        };
        runs.push(Run {
            instances: start as u32..next as u32,
            bounds: {
                let tall = if kind == Kind::Stone { up + 0.015 } else { pad };
                ShadowBounds::new(
                    [lo[0] - pad, lo[1] - tall, lo[2] - pad],
                    [hi[0] + pad, hi[1] + tall, hi[2] + pad],
                )
                .unwrap()
            },
            lo,
            hi,
            far: reach + 0.02,
            // A whole run remains subdivided until even its largest stone
            // is flat. Allow for quantisation and the previous frame.
            rounding: (radius * 27.).min(3.2) + 0.12,
            kind,
        });
    }
    Ok(runs)
}
struct Visible {
    key: Key,
    instances: std::ops::Range<u32>,
    indices: std::ops::Range<u32>,
}
struct Block {
    data: wgpu::Buffer,
    size: usize,
    bounds: ShadowBounds,
    runs: Vec<Run>,
}
struct Cover {
    breeze: crate::grove::Breeze,
    grain: Vec<u8>,
    chart: gpu::shingle::Chart,
    body: [f32; 2],
    side: f32,
    index: BTreeMap<Key, Page>,
    pending: BTreeSet<Key>,
    seen: BTreeSet<Key>,
    live: BTreeMap<Key, Block>,
    visible: Vec<Visible>,
    inbox: Inbox,
    fetcher: Fetcher,
    renderer: Option<gpu::Patches>,
    stats: Arc<Mutex<Stats>>,
}

pub(crate) fn attach(
    game: SkyGame,
    layer: Option<Layer>,
    origin: String,
    breeze: crate::grove::Breeze,
) -> Result<(SkyGame, Monitor)> {
    let Some(Layer {
        side,
        pages,
        grain,
        chart,
    }) = layer
    else {
        return Ok((game, None));
    };
    if !chart.valid() {
        return Err("Bad gravel chart".into());
    }
    if !matches!(grain.len(), 4096 | 16384 | 65536) || !(4.0..=32.0).contains(&side) {
        return Err("Bad page dimensions".into());
    }
    let mut index = BTreeMap::new();
    for p in pages {
        if p.high < p.low
            || p.size() == 0
            || p.size() > BUDGET
            || p.hash.len() != 64
            || !p.hash.bytes().all(|c| c.is_ascii_hexdigit())
            || index.insert((p.i, p.j), p).is_some()
        {
            return Err("Bad ground cover index".into());
        }
    }
    let stats = Arc::new(Mutex::new(Stats::default()));
    let inbox = Inbox::default();
    let fetcher = Fetcher::new(origin, inbox.clone())?;
    let cover = Cover {
        body: chart.reach(),
        breeze,
        grain,
        chart,
        side,
        index,
        fetcher,
        inbox,
        live: BTreeMap::new(),
        seen: BTreeSet::new(),
        pending: BTreeSet::new(),
        visible: Vec::new(),
        renderer: None,
        stats: stats.clone(),
    };
    let progress = stats.clone();
    let game = game.with_contribution(Box::new(cover), move || {
        let s = progress.lock().unwrap();
        if let Some(ref reason) = s.error {
            ContentStatus::Failed(reason.clone())
        } else if s.ready {
            ContentStatus::Drawn(1)
        } else {
            ContentStatus::Loading
        }
    });
    Ok((game, Some(stats)))
}

impl Cover {
    fn admit(
        &mut self,
        frame: &ContributionFrame,
        stats: &mut Stats,
    ) -> std::result::Result<(), String> {
        let eye = frame.camera;
        let renderer = self.renderer.as_ref().unwrap();
        let wanted = |k: &Key| self.index[k].distance(self.side, eye);
        self.live.retain(|key, _| {
            let keep = wanted(key) <= KEEP;
            if !keep {
                stats.evicted += 1;
            }
            keep
        });
        let mut uploaded = 0;
        {
            let mut queue = self.inbox.lock().unwrap();
            while let Some((key, result)) = queue.pop_front() {
                let mut data = result?;
                if data.len() > BUDGET {
                    return Err("Excessive page".to_string());
                }
                if uploaded + data.len() > BUDGET {
                    queue.push_front((key, Ok(data)));
                    break;
                }
                self.pending.remove(&key);
                stats.received_bytes += data.len();
                let p = &self.index[&key];
                if data.len() != p.size() || format!("{:x}", Sha256::digest(&data)) != p.hash {
                    return Err(format!("Damaged ground cover at {key:?}"));
                }
                if wanted(&key) > KEEP {
                    stats.late += 1;
                    continue;
                }
                let runs = organise(&mut data, p, self.body)?;
                let buffer = renderer.instances(&data);
                uploaded += data.len();
                stats.loaded += 1;
                if !self.seen.insert(key) {
                    stats.returns += 1;
                }
                self.live.insert(
                    key,
                    Block {
                        data: buffer,
                        size: data.len(),
                        runs,
                        bounds: p.bounds(self.side),
                    },
                );
            }
            stats.queued = queue.len();
        }
        let mut needs = Vec::new();
        let mut missing = 0;
        let mut waiting = 0;
        let r = (SEEK / self.side).ceil() as i32;
        let (x, z) = (
            (eye[0] / self.side).floor() as i32,
            (eye[2] / self.side).floor() as i32,
        );
        for i in x - r..=x + r {
            for j in z - r..=z + r {
                let key = (i, j);
                if self.live.contains_key(&key) || !self.index.contains_key(&key) {
                    continue;
                }
                let d = wanted(&key);
                if d > SEEK {
                    continue;
                }
                waiting += 1;
                if d <= VISIBLE {
                    missing += 1;
                }
                if !self.pending.contains(&key) {
                    needs.push((d, key));
                }
            }
        }
        needs.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, key) in needs
            .into_iter()
            .take(REQUESTS.saturating_sub(self.pending.len()))
        {
            self.fetcher.request(key, &self.index[&key].hash)?;
            self.pending.insert(key);
            stats.requests += 1;
        }
        stats.missing = missing;
        stats.waiting = waiting;
        if stats.ready && missing > 0 {
            stats.misses_after_start += 1;
        }
        if waiting == 0 {
            stats.ready = true;
        }
        stats.pending = self.pending.len();
        stats.sequence += 1;
        stats.current = uploaded;
        stats.sent_bytes += uploaded;
        stats.max_upload = stats.max_upload.max(uploaded);
        stats.active = self.live.len();
        stats.eye = eye;
        stats.cells.clear();
        stats.cells.extend(self.live.keys().copied());
        stats.peak = stats.peak.max(stats.active);
        stats.bytes = self.live.values().map(|b| b.size).sum();
        stats.peak_bytes = stats.peak_bytes.max(stats.bytes);
        self.visible.clear();
        stats.stones = 0;
        stats.stone_triangles = 0;
        stats.stone_padding = 0;
        stats.run_bytes = self
            .live
            .values()
            .map(|b| b.runs.capacity() * std::mem::size_of::<Run>())
            .sum();
        stats.grasses = 0;
        stats.needles = 0;
        stats.grass_triangles = 0;
        stats.triangles = 0;
        stats.tiers = [0; 3];
        for (&key, b) in &self.live {
            if wanted(&key) > VISIBLE || !b.bounds.overlaps_clip(frame.unjittered_view_proj) {
                continue;
            }
            for run in &b.runs {
                let d = run.distance(eye);
                if d >= run.far || !run.bounds.overlaps_clip(frame.unjittered_view_proj) {
                    continue;
                }
                let n = run.instances.len();
                let indices = match run.kind {
                    Kind::Stone => {
                        stats.stones += n;
                        let range = gpu::stones(d < run.rounding);
                        stats.stone_triangles += n * (range.len() / 3);
                        range
                    }
                    Kind::Grass => {
                        let band = if d < 3.19 {
                            2
                        } else if d < 5.96 {
                            1
                        } else {
                            0
                        };
                        stats.tiers[band] += n;
                        stats.grasses += n;
                        stats.grass_triangles += n * gpu::BAND_FACES[band];
                        gpu::grass(band)
                    }
                    Kind::Needle => {
                        stats.needles += n;
                        gpu::needles()
                    }
                };
                if let Some(last) = self.visible.last_mut() {
                    if last.key == key && last.indices == indices {
                        // Only culled runs can separate two visible runs in
                        // this page. Bridge a short gap to avoid one draw.
                        // Count every bridged instance, even at zero area.
                        let skip = (run.instances.start - last.instances.end) as usize;
                        let extra = skip * (indices.len() / 3);
                        if skip == 0
                            || (run.kind == Kind::Stone && extra <= 24 * gpu::shingle::BASE)
                        {
                            stats.stone_padding += skip;
                            stats.stones += skip;
                            stats.stone_triangles += extra;
                            last.instances.end = run.instances.end;
                            continue;
                        }
                    }
                }
                self.visible.push(Visible {
                    key,
                    instances: run.instances.clone(),
                    indices,
                });
            }
        }
        stats.draws = self.visible.len();
        stats.instances = stats.stones + stats.grasses + stats.needles;
        stats.needle_triangles = stats.needles * gpu::NEEDLE_FACES;
        stats.triangles = stats.stone_triangles + stats.grass_triangles + stats.needle_triangles;
        Ok(())
    }
}
impl SceneContribution for Cover {
    fn passes(&self) -> ContributionPasses {
        ContributionPasses {
            upload: true,
            ..Default::default()
        }
    }
    fn rebuild(&mut self, surface: &SceneSurface<'_>) -> std::result::Result<(), FrameError> {
        self.live.clear();
        self.visible.clear();
        self.renderer = Some(gpu::Patches::new(surface, &self.grain, &self.chart));
        let mut stats = self.stats.lock().unwrap();
        stats.ready = false;
        stats.extra_textures = gpu::texture_bytes(self.grain.len());
        stats.fixed_buffers = gpu::FIXED_BYTES;
        Ok(())
    }
    fn encode_upload(&mut self, encoder: &mut wgpu::CommandEncoder, frame: &ContributionFrame) {
        let s = self.stats.clone();
        let mut stats = s.lock().unwrap();
        if stats.error.is_some() {
            return;
        }
        if let Err(e) = self.admit(frame, &mut stats) {
            stats.error = Some(e);
            return;
        }
        self.renderer
            .as_mut()
            .unwrap()
            .frame(encoder, frame, self.breeze);
    }
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.visible.is_empty() {
            return;
        }
        let gpu = self.renderer.as_ref().unwrap();
        gpu.bind(pass);
        for item in &self.visible {
            let block = &self.live[&item.key];
            gpu.draw(
                pass,
                &block.data,
                item.instances.clone(),
                item.indices.clone(),
            );
        }
    }
    fn submitted(&mut self, advance: bool) {
        if let Some(gpu) = &mut self.renderer {
            gpu.submitted(advance);
        }
    }
}
