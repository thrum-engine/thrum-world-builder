// Shared by the vertical slice and the receiving game's own movement code.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Player {
    radius: f32,
    eye_height: f32,
    step_height: f32,
    wading_depth: f32,
    walk_mps: f32,
    sprint_mps: f32,
    max_grade: Option<f32>,
}
// Invert the two mitred cuts in the run's horizontal frame. The same
// station chooses the top face in the fitted GLB and in the route solver.
#[derive(Deserialize)]
struct Deck {
    x: f32,
    z: f32,
    u: f32,
    v: f32,
    half: f32,
    length: f32,
    enter: f32,
    leave: f32,
    count: u32,
    level: f32,
    rise: f32,
}
impl Deck {
    fn valid(&self, player: &Player) -> bool {
        let short = self.length - self.half * (self.leave - self.enter).abs();
        self.count > 0
            && (self.u.hypot(self.v) - 1.).abs() < 1e-5
            && self.half > player.radius
            && short / self.count as f32 >= 0.15 - 1e-6
            && self.rise.abs() <= player.step_height + 1e-6
            && self.rise.abs() * self.count as f32 / short <= player.max_grade.unwrap_or(1.) + 1e-6
    }
    fn top(&self, x: f32, z: f32) -> Option<f32> {
        let (dx, dz) = (x - self.x, z - self.z);
        let side = dz * self.u - dx * self.v;
        if side.abs() > self.half + 1e-5 {
            return None;
        }
        let a = dx * self.u + dz * self.v - self.enter * side;
        let span = self.length + (self.leave - self.enter) * side;
        if a < -1e-5 || a > span + 1e-5 {
            return None;
        }
        let board = ((a / span * self.count as f32) as u32).min(self.count - 1);
        Some(self.level + board as f32 * self.rise)
    }
}
#[derive(Deserialize)]
pub struct Ground {
    bounds: [f32; 4],
    origin: [f32; 2],
    size: [usize; 2],
    step: f32,
    player: Player,
    water: Option<[f32; 2]>,
    solids: Vec<[f32; 5]>,
    path: Vec<[f32; 2]>,
    #[serde(default)]
    decks: Vec<Deck>,
    #[serde(skip)]
    rows: Vec<f32>,
    #[serde(skip)]
    buckets: Vec<Vec<usize>>,
    #[serde(skip)]
    columns: usize,
}

impl Ground {
    pub fn from_bytes(definition: &[u8], data: &[u8]) -> Result<Self> {
        let mut ground: Ground = serde_json::from_slice(definition)?;
        let [w, h] = ground.size;
        if w < 2 || h < 2 || w > 8192 || h > 8192 || data.len() != 4 * w * h || ground.step <= 0. {
            return Err("Invalid play area".into());
        }
        ground.rows = data
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        if !ground.rows.iter().all(|v| v.is_finite()) {
            return Err("Invalid ground sample".into());
        }
        if !ground.decks.iter().all(|deck| deck.valid(&ground.player)) {
            return Err("Invalid walkway profile or player limits".into());
        }
        ground.index()?;
        Ok(ground)
    }
}
#[cfg(any(feature = "game-bridge", target_arch = "wasm32"))]
impl Ground {
    /// Bounds of playable ground, in metres in the game's XZ plane.
    pub fn bounds(&self) -> [f32; 4] {
        self.bounds
    }
    pub fn radius(&self) -> f32 {
        self.player.radius
    }
    pub fn eye_height(&self) -> f32 {
        self.player.eye_height
    }
    pub fn walk_speed(&self) -> f32 {
        self.player.walk_mps
    }
    pub fn sprint_speed(&self) -> f32 {
        self.player.sprint_mps
    }
    pub fn obstacles(&self) -> &[[f32; 5]] {
        &self.solids
    }
    pub fn trail(&self) -> &[[f32; 2]] {
        &self.path
    }
    /// Sample the uppermost tread or the two rendered triangles per cell.
    pub fn height(&self, x: f32, z: f32) -> Option<f32> {
        let [l, t, r, b] = self.bounds;
        (x >= l && x <= r && z >= t && z <= b).then(|| self.at(x, z))
    }
    pub fn water_depth(&self, x: f32, z: f32) -> Option<f32> {
        let h = self.height(x, z)?;
        Some(
            self.water
                .map_or(0., |[level, fall]| (level - z * fall - h).max(0.)),
        )
    }
    /// Test a standing player's space, allowed grade and wading depth.
    pub fn support(&self, x: f32, z: f32) -> Option<[f32; 3]> {
        let y = self.height(x, z)?;
        self.admits(x, z, y).then_some([x, y, z])
    }
    /// Check a short motion from the feet, limiting displacement per test.
    /// The caller still owns steering, velocity and collision response.
    pub fn advance(&self, foot: [f32; 3], dx: f32, dz: f32) -> Option<[f32; 3]> {
        let [x, y, z] = foot;
        if !foot.into_iter().all(f32::is_finite) || !self.admits(x, z, y) {
            return None;
        }
        let n = (dx.hypot(dz) / (self.player.radius * 0.25).min(self.step * 0.25))
            .ceil()
            .max(1.);
        if !dx.is_finite() || !dz.is_finite() || n > 4096. {
            return None;
        }
        let mut next = foot;
        for i in 1..=n as usize {
            let k = i as f32 / n;
            let (u, v) = (x + k * dx, z + k * dz);
            if !self.admits(u, v, next[1]) {
                return None;
            }
            next = [u, self.at(u, v), v];
        }
        Some(next)
    }
}
impl Ground {
    // Collision residency follows the world, independent of plant draw LOD.
    // Index padded capsules once so a controller never scans the whole forest.
    fn key(&self, x: f32, z: f32) -> usize {
        let i = (((x - self.bounds[0]) / 3.).floor() as usize).min(self.columns - 1);
        let j = (((z - self.bounds[1]) / 3.).floor() as usize)
            .min(self.buckets.len() / self.columns - 1);
        j * self.columns + i
    }
    fn index(&mut self) -> Result<()> {
        let [l, t, r, b] = self.bounds;
        let radius = self.player.radius;
        if r <= l
            || b <= t
            || radius <= 0.
            || self.player.walk_mps <= 0.
            || self
                .player
                .max_grade
                .is_some_and(|v| !(0.01..=4.).contains(&v))
        {
            return Err("Bad play area or player".into());
        }
        let cols = ((r - l) / 3.).ceil() as usize;
        let rows = ((b - t) / 3.).ceil() as usize;
        let count = cols
            .checked_mul(rows)
            .filter(|n| *n > 0 && *n <= 1_000_000)
            .ok_or("Excessive play area")?;
        self.buckets = vec![vec![]; count];
        self.columns = cols;
        for (i, &[a, c, u, v, extent]) in self.solids.iter().enumerate() {
            if extent < 0. {
                return Err("Negative obstacle extent".into());
            }
            let pad = radius + extent + 0.001;
            let first = self.key(a.min(u) - pad, c.min(v) - pad);
            let last = self.key(a.max(u) + pad, c.max(v) + pad);
            for z in first / cols..=last / cols {
                for x in first % cols..=last % cols {
                    self.buckets[x + z * cols].push(i);
                }
            }
        }
        Ok(())
    }
    fn grade(&self, x: f32, z: f32) -> f32 {
        let reach = (self.player.radius * 0.46).min(0.126);
        let u = self.soil(x + reach, z) - self.soil(x - reach, z);
        let v = self.soil(x, z + reach) - self.soil(x, z - reach);
        u.hypot(v) / (2. * reach)
    }
    fn deck(&self, x: f32, z: f32) -> Option<f32> {
        self.decks.iter().find_map(|r| r.top(x, z))
    }
    fn at(&self, x: f32, z: f32) -> f32 {
        self.deck(x, z).unwrap_or_else(|| self.soil(x, z))
    }
    fn soil(&self, x: f32, z: f32) -> f32 {
        let [w, h] = self.size;
        let u = ((x - self.origin[0]) / self.step).clamp(0., (w - 1) as f32);
        let v = ((z - self.origin[1]) / self.step).clamp(0., (h - 1) as f32);
        let i = (u as usize).min(w - 2);
        let j = (v as usize).min(h - 2);
        let (u, v) = (u - i as f32, v - j as f32);
        let k = j * w + i;
        self.rows[k] * (1. - u.max(v))
            + self.rows[k + w + 1] * u.min(v)
            + self.rows[k + if u > v { 1 } else { w }] * (u - v).abs()
    }
    fn admits(&self, x: f32, z: f32, y: f32) -> bool {
        let [l, t, r, b] = self.bounds;
        let margin = self.player.radius;
        if x < l + margin || x > r - margin || z < t + margin || z > b - margin {
            return false;
        }
        let deck = self.deck(x, z);
        let height = deck.unwrap_or_else(|| self.soil(x, z));
        if (height - y).abs() > self.player.step_height + 1e-6 {
            return false;
        }
        if let Some([level, fall]) = self.water {
            if height < level - z * fall - self.player.wading_depth {
                return false;
            }
        }
        // A step limit alone lets a slower walker climb an arbitrary slope.
        // Match the footprint and grade rule in the offline route solver.
        // Deck pitch was checked over the shortest edge of each tread.
        // On the bank, exclude the vertical step at the deck entrance.
        if deck.is_none() && self.grade(x, z) > self.player.max_grade.unwrap_or(1.) {
            return false;
        }
        for &idx in &self.buckets[self.key(x, z)] {
            let [a, b, c, d, r] = self.solids[idx];
            let s = r + margin;
            if x < a.min(c) - s || x > a.max(c) + s || z < b.min(d) - s || z > b.max(d) + s {
                continue;
            }
            let (dx, dz) = (c - a, d - b);
            let u = (((x - a) * dx + (z - b) * dz) / (dx * dx + dz * dz).max(1e-8)).clamp(0., 1.);
            if (x - a - u * dx).powi(2) + (z - b - u * dz).powi(2) < s * s {
                return false;
            }
        }
        true
    }
}
