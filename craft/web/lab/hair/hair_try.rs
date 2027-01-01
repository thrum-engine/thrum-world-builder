//! How loose hair moves with a moving head: as one mass, not as single threads.
//!
//! An even sample of the guide hairs is worked out, four at a time; every other guide goes with the three that hang nearest to it, turned as they are turned
//! there. What is worked out has the stiffness of real hair, so nothing curls up more tightly than a hair can, and holds on to its neighbours:
//! - Where hair hangs at rest it is in balance, whatever its shape: what carries it there (the hair beneath, neck, shoulders) pushes back as hard as it is
//!   pressed. In free fall nothing presses, so nothing pushes, and a head that goes up and down does not throw its hair about.
//! - A swing is drawn back by the pull in the hair. Wavy hair lies on its neighbours as much as it hangs on its roots, so only a share of its weight (HANGS)
//!   pulls: that is why a head of hair swings more slowly than a string of its length.
//! - Length is solved exactly along each hair, bending with the stiffness a hair has for its weight.
//! - Neighbours rub against each other: their speeds even out many times a second. They cannot part by more than a share of their distance at rest, nor close up.
//! - Air drags with the square of its speed, as it does on a mass: a walk is nothing, a gale carries it off. Hair underneath feels less of it.
//! - Head and ears push through a distance field, neck, shoulders and clothes through points that move with the body. Every point keeps the gap that the hair
//!   beneath it needs.
//!
//! Build: see build.sh. Metres, seconds, y up. Matrices map the resting body to the world, column by column.

#![allow(static_mut_refs)]

use lane::F;
use std::alloc::{alloc_zeroed, dealloc, Layout};

#[cfg(target_arch = "wasm32")]
mod lane {
    use core::arch::wasm32::*;
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F(v128);
    #[allow(dead_code)]
    impl F {
        #[inline(always)] pub fn all(a: f32) -> F { F(f32x4_splat(a)) }
        #[inline(always)] pub fn from(a: [f32; 4]) -> F { F(f32x4(a[0], a[1], a[2], a[3])) }
        #[inline(always)] pub fn get(self) -> [f32; 4] { [f32x4_extract_lane::<0>(self.0), f32x4_extract_lane::<1>(self.0), f32x4_extract_lane::<2>(self.0), f32x4_extract_lane::<3>(self.0)] }
        #[inline(always)] pub fn min(self, o: F) -> F { F(f32x4_pmin(self.0, o.0)) }
        #[inline(always)] pub fn max(self, o: F) -> F { F(f32x4_pmax(self.0, o.0)) }
        #[inline(always)] pub fn sqrt(self) -> F { F(f32x4_sqrt(self.0)) }
        /// `a` where self < o, else `b`.
        #[inline(always)] pub fn below(self, o: F, a: F, b: F) -> F { F(v128_bitselect(a.0, b.0, f32x4_lt(self.0, o.0))) }
        /// One of the four, four times.
        #[inline(always)] pub fn only<const L: usize>(self) -> F { F(i32x4_shuffle::<L, L, L, L>(self.0, self.0)) }
        /// Four rows of x, y, z, anything become three columns.
        #[inline(always)] pub fn turned(a: F, b: F, c: F, d: F) -> [F; 3] {
            let (p, q) = (i32x4_shuffle::<0, 4, 1, 5>(a.0, b.0), i32x4_shuffle::<0, 4, 1, 5>(c.0, d.0));
            let (r, s) = (i32x4_shuffle::<2, 6, 3, 7>(a.0, b.0), i32x4_shuffle::<2, 6, 3, 7>(c.0, d.0));
            [F(i32x4_shuffle::<0, 1, 4, 5>(p, q)), F(i32x4_shuffle::<2, 3, 6, 7>(p, q)), F(i32x4_shuffle::<0, 1, 4, 5>(r, s))]
        }
    }
    impl core::ops::Add for F { type Output = F; #[inline(always)] fn add(self, o: F) -> F { F(f32x4_add(self.0, o.0)) } }
    impl core::ops::Sub for F { type Output = F; #[inline(always)] fn sub(self, o: F) -> F { F(f32x4_sub(self.0, o.0)) } }
    impl core::ops::Mul for F { type Output = F; #[inline(always)] fn mul(self, o: F) -> F { F(f32x4_mul(self.0, o.0)) } }
    impl core::ops::Div for F { type Output = F; #[inline(always)] fn div(self, o: F) -> F { F(f32x4_div(self.0, o.0)) } }
}

#[cfg(not(target_arch = "wasm32"))]
mod lane {
    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct F([f32; 4]);
    #[allow(dead_code)]
    impl F {
        #[inline(always)] pub fn all(a: f32) -> F { F([a; 4]) }
        #[inline(always)] pub fn from(a: [f32; 4]) -> F { F(a) }
        #[inline(always)] pub fn get(self) -> [f32; 4] { self.0 }
        #[inline(always)] pub fn min(self, o: F) -> F { F(core::array::from_fn(|i| if self.0[i] < o.0[i] { self.0[i] } else { o.0[i] })) }
        #[inline(always)] pub fn max(self, o: F) -> F { F(core::array::from_fn(|i| if self.0[i] > o.0[i] { self.0[i] } else { o.0[i] })) }
        #[inline(always)] pub fn sqrt(self) -> F { F(core::array::from_fn(|i| self.0[i].sqrt())) }
        #[inline(always)] pub fn below(self, o: F, a: F, b: F) -> F { F(core::array::from_fn(|i| if self.0[i] < o.0[i] { a.0[i] } else { b.0[i] })) }
        #[inline(always)] pub fn only<const L: usize>(self) -> F { F([self.0[L]; 4]) }
        #[inline(always)] pub fn turned(a: F, b: F, c: F, d: F) -> [F; 3] { core::array::from_fn(|i| F([a.0[i], b.0[i], c.0[i], d.0[i]])) }
    }
    impl core::ops::Add for F { type Output = F; #[inline(always)] fn add(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] + o.0[i])) } }
    impl core::ops::Sub for F { type Output = F; #[inline(always)] fn sub(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] - o.0[i])) } }
    impl core::ops::Mul for F { type Output = F; #[inline(always)] fn mul(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] * o.0[i])) } }
    impl core::ops::Div for F { type Output = F; #[inline(always)] fn div(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] / o.0[i])) } }
}

/// Three numbers for each of four hairs.
#[derive(Clone, Copy)]
#[repr(C)]
struct V { x: F, y: F, z: F }
#[inline(always)] fn v(x: F, y: F, z: F) -> V { V { x, y, z } }
#[inline(always)] fn all(x: f32, y: f32, z: f32) -> V { V { x: F::all(x), y: F::all(y), z: F::all(z) } }
impl core::ops::Add for V { type Output = V; #[inline(always)] fn add(self, o: V) -> V { v(self.x + o.x, self.y + o.y, self.z + o.z) } }
impl core::ops::Sub for V { type Output = V; #[inline(always)] fn sub(self, o: V) -> V { v(self.x - o.x, self.y - o.y, self.z - o.z) } }
impl core::ops::Mul<F> for V { type Output = V; #[inline(always)] fn mul(self, a: F) -> V { v(self.x * a, self.y * a, self.z * a) } }
#[inline(always)] fn dot(a: V, b: V) -> F { a.x * b.x + a.y * b.y + a.z * b.z }
#[inline(always)] fn cross(a: V, b: V) -> V { v(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x) }
#[inline(always)] fn unit(a: V) -> V { a * (F::all(1.0) / dot(a, a).max(F::all(1e-16)).sqrt()) }
/// Carry `n`, square to `a`, along the smallest turn from `a` to `b`.
#[inline(always)] fn carry(n: V, a: V, b: V) -> V {
    let k = dot(b, n) / (F::all(1.0) + dot(a, b)).max(F::all(0.05));
    let m = n - (a + b) * k;
    unit(m - b * dot(m, b))
}

/// A turn and a shift.
#[derive(Clone, Copy)]
struct Pose { r: [f32; 9], t: [f32; 3] }
impl Pose {
    const STILL: Pose = Pose { r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], t: [0.0; 3] };
    fn read(m: &[f32]) -> Pose { Pose { r: [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]], t: [m[12], m[13], m[14]] } }
    /// Part way between two poses that are close together.
    fn mix(a: &Pose, b: &Pose, s: f32) -> Pose {
        let mut r: [f32; 9] = core::array::from_fn(|i| a.r[i] + (b.r[i] - a.r[i]) * s);
        let n = 1.0 / (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        for k in 0..3 { r[k] *= n }
        let d = r[0] * r[3] + r[1] * r[4] + r[2] * r[5];
        for k in 0..3 { r[3 + k] -= d * r[k] }
        let n = 1.0 / (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt();
        for k in 0..3 { r[3 + k] *= n }
        r[6] = r[1] * r[5] - r[2] * r[4]; r[7] = r[2] * r[3] - r[0] * r[5]; r[8] = r[0] * r[4] - r[1] * r[3];
        Pose { r, t: core::array::from_fn(|i| a.t[i] + (b.t[i] - a.t[i]) * s) }
    }
    #[inline(always)] fn turn(&self, a: V) -> V {
        let r = &self.r;
        v(F::all(r[0]) * a.x + F::all(r[3]) * a.y + F::all(r[6]) * a.z, F::all(r[1]) * a.x + F::all(r[4]) * a.y + F::all(r[7]) * a.z, F::all(r[2]) * a.x + F::all(r[5]) * a.y + F::all(r[8]) * a.z)
    }
    #[inline(always)] fn place(&self, a: V) -> V { self.turn(a) + all(self.t[0], self.t[1], self.t[2]) }
    #[inline(always)] fn back(&self, a: V) -> V {
        let (r, d) = (&self.r, a - all(self.t[0], self.t[1], self.t[2]));
        v(F::all(r[0]) * d.x + F::all(r[1]) * d.y + F::all(r[2]) * d.z, F::all(r[3]) * d.x + F::all(r[4]) * d.y + F::all(r[5]) * d.z, F::all(r[6]) * d.x + F::all(r[7]) * d.y + F::all(r[8]) * d.z)
    }
}

// ---- memory shared with the caller

const ROOMS: usize = 18;
struct Room { at: *mut u8, bytes: usize }
static mut ROOM: [Room; ROOMS] = [const { Room { at: core::ptr::null_mut(), bytes: 0 } }; ROOMS];

/// Cleared memory for `words` four-byte numbers. Asking again for the same room replaces it.
#[no_mangle]
pub extern "C" fn room(id: usize, words: usize) -> *mut u8 {
    unsafe {
        let r = &mut ROOM[id];
        if r.bytes > 0 { dealloc(r.at, Layout::from_size_align_unchecked(r.bytes, 16)) }
        r.bytes = (words * 4 + 15) & !15;
        r.at = if r.bytes > 0 { alloc_zeroed(Layout::from_size_align_unchecked(r.bytes, 16)) } else { core::ptr::null_mut() };
        r.at
    }
}
fn floats(id: usize) -> &'static mut [f32] { unsafe { let r = &ROOM[id]; if r.bytes == 0 { &mut [] } else { core::slice::from_raw_parts_mut(r.at as *mut f32, r.bytes / 4) } } }
fn whole(id: usize) -> &'static mut [u32] { unsafe { let r = &ROOM[id]; if r.bytes == 0 { &mut [] } else { core::slice::from_raw_parts_mut(r.at as *mut u32, r.bytes / 4) } } }

const KNOBS: usize = 0; const REST: usize = 1; const START: usize = 2; const TRAIT: usize = 3; const GUIDE: usize = 4; const SIDE: usize = 5; const BONES: usize = 6; const FIELD: usize = 7;
const SKIN: usize = 8; const SKIN_UP: usize = 9; const SKIN_RING: usize = 10; const AIR: usize = 11; const OUT: usize = 12; const OUT_SIDE: usize = 13; const NEAR: usize = 14; const WALL: usize = 15; const LEAD: usize = 16; const RANK: usize = 17;
// Knobs: how the caller tunes a frame.
const GRAVITY: usize = 0; const AIRY: usize = 1; const PACE: usize = 2; const RUB: usize = 3; const TOP: usize = 4; const TOGETHER: usize = 5; const STIFF: usize = 6; const BODY: usize = 7; const CALM: usize = 8; const LEAST: usize = 9; const CUSHION: usize = 10; const VOLUME: usize = 11;
const PART: usize = 12; const GRIP: usize = 13; const HANGS: usize = 23; const PUSH: usize = 14; // and 15: what pushes everything back when she sets off, to her left and forward, m/s2
const GRID: usize = 16; // x, y, z of the corner, cell, then three counts
const WIND: usize = 24; // the same for the air
const HEAD_WIND: usize = 31; // the wind of her own going, the same everywhere: forward, m/s
const FAR: f32 = 0.11; // metres; hairs further than this from any skin look around for it less often
const BESIDE: f32 = 0.024; // a patch of skin counts as the wall for what lies no further to its side; its neighbours are 11 mm apart

const LINKS: usize = 4; // neighbours that each worked-out hair holds on to
const LEADS: usize = 3; // worked-out hairs that each of the others goes with
const HAIR: f32 = 1.2e-3; // stiffness of a hair against bending for its weight, m4/s2: 5 GPa, 70 micrometres thick, 1.3 g/cm3
const REACH: f32 = 0.06; // metres; hairs further apart than this at rest have nothing to do with each other

struct Hair {
    points: usize, blocks: usize, all: usize, guides: usize, total: usize, shells: usize,
    x: Vec<V>, p: Vec<V>, v: Vec<V>, push: Vec<V>,
    home: Vec<V>, shape: Vec<V>, side: Vec<V>, len: Vec<F>, neck: Vec<F>, carried: Vec<V>,
    lies: Vec<F>, bend: Vec<F>, gap: Vec<F>, open: Vec<F>, air: Vec<V>,
    link: Vec<[u32; 4]>, apart: Vec<F>,
    node: Vec<[F; 4]>, with: Vec<F>, whom: Vec<u32>,
    wall: Vec<V>, off: Vec<F>, by: Vec<V>, up: Vec<V>, from: Vec<V>, on: Vec<F>, id: Vec<u32>, far: Vec<u8>, stuck: Vec<f32>,
    old: [Pose; 2], shell_old: Vec<f32>, tick: u32, fresh: bool,
    middle: [f32; 3], went: [f32; 3], speed: [f32; 3], load: f32, bob: f32,
}
static mut HAIR_: Option<Hair> = None;
fn hair() -> &'static mut Hair { unsafe { HAIR_.as_mut().unwrap() } }

fn gather(a: &[f32], g: usize, p: usize, points: usize, guides: usize) -> (V, F) {
    let mut o = [[0f32; 4]; 4];
    for l in 0..4 { let k = 4 * ((g * 4 + l).min(guides - 1) * points + p); for c in 0..4 { o[c][l] = a[k + c] } }
    (v(F::from(o[0]), F::from(o[1]), F::from(o[2])), F::from(o[3]))
}
type P3 = [f32; 3];
fn sub3(a: P3, b: P3) -> P3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot3(a: P3, b: P3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn len3(a: P3) -> f32 { dot3(a, a).sqrt() }
fn lane3(a: &V, l: usize) -> P3 { [a.x.get()[l], a.y.get()[l], a.z.get()[l]] }

/// Read what the caller put in the rooms. The first `guides` hairs are worked out, all others in the rooms go with them; `points` a hair, `shells` points of skin.
#[no_mangle]
pub extern "C" fn ready(guides: usize, points: usize, shells: usize) {
    let total = floats(GUIDE).len() / 4;
    let guides = (guides & !3).max(4).min(total);
    let (blocks, all) = ((guides + 3) / 4, (total + 3) / 4);
    let n = all * points;
    let (zero, none) = (self::all(0.0, 0.0, 0.0), F::all(0.0));
    let mut h = Hair {
        points, blocks, all, guides, total, shells, x: vec![zero; n], p: vec![zero; n], v: vec![zero; n], push: vec![zero; blocks * points],
        home: vec![zero; n], shape: vec![zero; blocks * points], side: vec![zero; all], len: vec![none; all], neck: vec![none; all], carried: vec![zero; blocks * points],
        lies: vec![none; n], bend: vec![none; blocks], gap: vec![none; n], open: vec![none; n], air: vec![zero; n],
        link: vec![[0; 4]; LINKS * blocks * points], apart: vec![none; LINKS * blocks * points],
        node: vec![[none; 4]; guides * points], with: vec![none; 2 * LEADS * (total - guides) * points], whom: vec![0; 2 * LEADS * (total - guides) * points],
        wall: vec![zero; n], off: vec![none; n], by: vec![zero; n], up: vec![zero; n], from: vec![zero; n], on: vec![none; n], id: vec![u32::MAX; 4 * n], far: vec![0; 4 * n], stuck: vec![0.0; 4 * blocks],
        old: [Pose::STILL; 2], shell_old: vec![], tick: 0, fresh: true, middle: [0.0; 3], went: [0.0; 3], speed: [0.0; 3], load: 1.0, bob: 1.0,
    };
    for b in 0..all {
        let mut g = [[0f32; 4]; 2];
        for l in 0..4 { let k = 4 * (b * 4 + l).min(total - 1); g[0][l] = floats(GUIDE)[k]; g[1][l] = floats(GUIDE)[k + 1] }
        h.len[b] = F::from(g[0]);
        h.neck[b] = F::from(g[1]);
        h.side[b] = gather(floats(SIDE), b, 0, 1, total).0;
        for i in 0..points {
            let k = b * points + i;
            h.home[k] = gather(floats(START), b, i, points, total).0;
            let (t, w) = gather(floats(TRAIT), b, i, points, total);
            h.gap[k] = t.z; h.open[k] = w;
            let mut lies = [0f32; 4];
            for l in 0..4 { lies[l] = floats(RANK)[2 * ((b * 4 + l).min(total - 1) * points + i) + 1] }
            h.lies[k] = F::from(lies);
        }
    }
    for b in 0..blocks { let l = h.len[b]; h.bend[b] = F::all(HAIR) / (l * l * l * l); }
    shape(&mut h);
    carry_at_rest(&mut h);
    tie(&mut h);
    bind(&mut h);
    // The middle of what hangs: where the pull of a moving head is taken.
    let (mut sum, mut c) = ([0f32; 3], 0f32);
    for g in 0..guides { for i in 2..points { let k = g / 4 * points + i; if h.lies[k].get()[g % 4] < 0.5 { let q = lane3(&h.home[k], g % 4); for a in 0..3 { sum[a] += q[a] } c += 1.0 } } }
    h.middle = core::array::from_fn(|a| sum[a] / c.max(1.0));
    unsafe { HAIR_ = Some(h) }
}
#[no_mangle]
pub extern "C" fn reshape() {}

/// Resting angles: where each segment points, as seen from the one before it.
fn shape(h: &mut Hair) {
    for b in 0..h.blocks {
        let o = b * h.points;
        let mut t = unit(h.home[o + 1] - h.home[o]);
        let mut n = h.side[b];
        n = unit(n - t * dot(n, t));
        for i in 1..h.points - 1 {
            let to = unit(h.home[o + i + 1] - h.home[o + i]);
            let d = to * h.len[b];
            h.shape[o + i] = v(dot(d, t), dot(d, n), dot(d, cross(t, n)));
            n = carry(n, t, to);
            t = to;
        }
    }
}

/// What carries each point at rest: its weight and the pull of what hangs below it, less what the hair above it holds.
fn carry_at_rest(h: &mut Hair) {
    let n = h.points;
    let fall = all(0.0, -1.0, 0.0);
    for b in 0..h.blocks {
        let o = b * n;
        let way = |i: usize| unit(h.home[o + i + 1] - h.home[o + i]);
        let mut pull = F::all(0.0);
        for i in (2..n).rev() {
            let mut f = fall;
            if i < n - 1 { f = f + way(i) * pull }
            let above = way(i - 1);
            pull = dot(f, above).max(F::all(0.0));
            h.carried[o + i] = above * pull - f;
        }
    }
}

/// The hairs beside each worked-out one, on as many sides of it as there are, and which of their points hang beside which of its own.
fn tie(h: &mut Hair) {
    let n = h.points;
    let at = |g: usize, i: usize| lane3(&h.home[g / 4 * n + i], g % 4);
    let hangs = |g: usize, i: usize| h.lies[g / 4 * n + i].get()[g % 4] < 0.5;
    for g in 0..h.guides {
        let mine: Vec<usize> = (2..n).filter(|i| hangs(g, *i)).collect();
        if mine.is_empty() { continue }
        // How far each other hair is on average, and which way.
        let mut others: Vec<(f32, P3, usize)> = vec![];
        for q in 0..h.guides {
            if q == g { continue }
            let (mut sum, mut way) = (0f32, [0f32; 3]);
            for &i in &mine {
                let p = at(g, i);
                let (mut best, mut j) = (f32::MAX, 0);
                for k in 1..n { let d = len3(sub3(at(q, k), p)); if d < best { best = d; j = k } }
                let d = sub3(at(q, j), p);
                sum += best;
                for a in 0..3 { way[a] += d[a] }
            }
            let l = len3(way).max(1e-9);
            others.push((sum / mine.len() as f32, [way[0] / l, way[1] / l, way[2] / l], q));
        }
        let mut chosen: Vec<(P3, usize)> = vec![];
        for _ in 0..LINKS {
            let mut best = (f32::MAX, 0);
            for (k, (d, way, q)) in others.iter().enumerate() {
                if chosen.iter().any(|c| c.1 == *q) { continue }
                let same = chosen.iter().map(|c| dot3(c.0, *way)).fold(0f32, f32::max);
                let cost = d * (1.0 + 2.0 * same * same);
                if cost < best.0 { best = (cost, k) }
            }
            if best.0 > 1.5 * REACH { break }
            chosen.push((others[best.1].1, others[best.1].2));
        }
        for (r, (_, q)) in chosen.iter().enumerate() {
            for &i in &mine {
                let p = at(g, i);
                let (mut best, mut j) = (f32::MAX, 0);
                for k in 2..n { let d = len3(sub3(at(*q, k), p)); if d < best { best = d; j = k } }
                // Past the other's end there is nothing to hold on to.
                if j == n - 1 && dot3(sub3(p, at(*q, j)), sub3(at(*q, j), at(*q, j - 1))) > 0.6 * len3(sub3(at(*q, j), at(*q, j - 1))).powi(2) { continue }
                if best > REACH { continue }
                let k = LINKS * (g / 4 * n + i) + r;
                h.link[k][g % 4] = ((q / 4 * n + j) * 12 + q % 4) as u32;
                let mut a = h.apart[k].get();
                a[g % 4] = best.max(0.004);
                h.apart[k] = F::from(a);
            }
        }
    }
}

/// Each hair that is not worked out goes with the three nearest that are: where its points lie beside theirs, as seen along those.
fn bind(h: &mut Hair) {
    let (n, first) = (h.points, h.guides);
    let home = h.home.clone();
    let at = |g: usize, i: usize| lane3(&home[g / 4 * n + i], g % 4);
    frames(h, &home, &Pose::STILL.r, true);
    for g in first..h.total {
        let mut near: Vec<(f32, usize)> = (0..h.guides).map(|q| {
            let mut sum = 0f32;
            for i in 0..n { let p = at(g, i); let mut best = f32::MAX; for j in 0..n { let d = sub3(at(q, j), p); best = best.min(dot3(d, d)) } sum += best.sqrt() }
            (sum, q)
        }).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        // The place on each of the three beside each point, never back along it.
        let mut place = vec![[0f32; LEADS]; n];
        let mut apart = vec![[0f32; LEADS]; n];
        for k in 0..LEADS {
            let q = near[k].1;
            for i in 0..n {
                let p = at(g, i);
                let mut best = (f32::MAX, 0f32);
                for j in 0..n - 1 {
                    let (a, b) = (at(q, j), at(q, j + 1));
                    let d = sub3(b, a);
                    let t = (dot3(sub3(p, a), d) / dot3(d, d).max(1e-12)).clamp(0.0, 1.0);
                    let e = sub3(p, [a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t]);
                    let e = dot3(e, e);
                    if e < best.0 { best = (e, j as f32 + t) }
                }
                place[i][k] = best.1;
                apart[i][k] = best.0.sqrt();
            }
            for i in 1..n { place[i][k] = place[i][k].max(place[i - 1][k]) }
        }
        for i in 0..n {
            let mut w = [0f32; LEADS];
            for k in 0..LEADS {
                let (mut d, mut c) = (0f32, 0f32);
                for j in i.saturating_sub(3)..(i + 4).min(n) { let e = 4.0 - (j as f32 - i as f32).abs(); d += e * apart[j][k]; c += e }
                w[k] = 1.0 / ((d / c).powi(2) + 0.006f32.powi(2)).powi(2);
            }
            let sum: f32 = w.iter().sum();
            for k in 0..LEADS {
                let q = near[k].1;
                let j = (place[i][k] as usize).min(n - 2);
                let f = place[i][k] - j as f32;
                for (e, share) in [(0, 1.0 - f), (1, f)] {
                    let o = &h.node[q * n + j + e];
                    let to = o.map(|c| { let c = c.get(); [c[0], c[1], c[2]] });
                    let d = sub3(at(g, i), to[0]);
                    let s = share * w[k] / sum;
                    let r = 2 * (LEADS * ((g - first) * n + i) + k) + e;
                    h.whom[r] = (q * n + j + e) as u32;
                    h.with[r] = F::from([dot3(d, to[1]) * s, dot3(d, to[2]) * s, dot3(d, to[3]) * s, s]);
                }
            }
        }
    }
}

/// The frame at every point of the worked-out hairs: where it is, which way it goes, and two ways to the side that turn with it and no more than it.
fn frames(h: &mut Hair, x: &Vec<V>, r: &[f32; 9], keep: bool) {
    let n = h.points;
    let m = Pose { r: *r, t: [0.0; 3] };
    let one = |a: &V| { let (x, y, z) = (a.x.get(), a.y.get(), a.z.get()); core::array::from_fn::<F, 4, _>(|l| F::from([x[l], y[l], z[l], 0.0])) };
    if !keep { return }
    for b in 0..h.blocks {
        let o = b * n;
        let mut t = unit(x[o + 1] - x[o]);
        let mut s = m.turn(h.side[b]);
        s = unit(s - t * dot(s, t));
        for i in 0..n {
            if i > 0 {
                let to = if i < n - 1 { unit(x[o + i + 1] - x[o + i - 1]) } else { unit(x[o + i] - x[o + i - 1]) };
                s = carry(s, t, to);
                t = to;
            }
            let (p, a, c, u) = (one(&x[o + i]), one(&t), one(&s), one(&cross(t, s)));
            for l in 0..4 { h.node[(4 * b + l) * n + i] = [p[l], a[l], c[l], u[l]] }
        }
    }
}

/// Put every hair where START says, on the bones as they are now, at rest.
#[no_mangle]
pub extern "C" fn reset() {
    let h = hair();
    let m = [Pose::read(&floats(BONES)[0..16]), Pose::read(&floats(BONES)[16..32])];
    for b in 0..h.all {
        for i in 0..h.points {
            let k = b * h.points + i;
            h.x[k] = seat(&m, h.home[k], h.neck[b]);
            h.p[k] = h.x[k];
            h.v[k] = all(0.0, 0.0, 0.0);
        }
    }
    h.old = m;
    h.fresh = true;
    h.load = 1.0;
    h.bob = 1.0;
    h.went = middle(h, &m[0]);
    h.speed = [0.0; 3];
    write(h, 0, h.all);
}
fn middle(h: &Hair, m: &Pose) -> P3 { let q = h.middle; core::array::from_fn(|c| m.r[c] * q[0] + m.r[3 + c] * q[1] + m.r[6 + c] * q[2] + m.t[c]) }

#[inline(always)]
fn seat(m: &[Pose; 2], a: V, neck: F) -> V { let p = m[0].place(a); p + (m[1].place(a) - p) * neck }

/// Numbers on a regular grid in one of the rooms.
struct Grid { corner: [f32; 3], per: f32, n: [usize; 3], s: &'static [f32] }
impl Grid {
    fn new(knob: usize, id: usize) -> Grid {
        let k = &floats(KNOBS)[knob..knob + 7];
        Grid { corner: [k[0], k[1], k[2]], per: 1.0 / k[3].max(1e-9), n: [k[4] as usize, k[5] as usize, k[6] as usize], s: floats(id) }
    }
}

/// Distance to the head and the way out, at a point of the resting body.
#[inline(always)]
fn field(g: &Grid, p: [f32; 3]) -> (f32, [f32; 3]) {
    const OUTSIDE: (f32, [f32; 3]) = (1.0, [0.0, 1.0, 0.0]);
    let n = g.n;
    if n[0] == 0 { return OUTSIDE }
    let mut i = [0usize; 3];
    let mut f = [0f32; 3];
    for c in 0..3 {
        let a = (p[c] - g.corner[c]) * g.per;
        if !(a >= 0.0) || a >= (n[c] - 1) as f32 { return OUTSIDE }
        i[c] = a as usize;
        f[c] = a - i[c] as f32;
    }
    let row = |y: usize, z: usize| { let a = ((i[2] + z) * n[1] + i[1] + y) * n[0] + i[0]; let r = &g.s[a..a + 2]; (r[0], r[1]) };
    let ((a, b), (c, d), (e, h), (q, r)) = (row(0, 0), row(1, 0), row(0, 1), row(1, 1));
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let (ab, cd, eg, qr) = (mix(a, b, f[0]), mix(c, d, f[0]), mix(e, h, f[0]), mix(q, r, f[0]));
    let (lo, hi) = (mix(ab, cd, f[1]), mix(eg, qr, f[1]));
    let gx = mix(mix(b - a, d - c, f[1]), mix(h - e, r - q, f[1]), f[2]);
    let gy = mix(cd - ab, qr - eg, f[2]);
    let gz = hi - lo;
    let l = 1.0 / (gx * gx + gy * gy + gz * gz).sqrt().max(1e-9);
    (mix(lo, hi, f[2]), [gx * l, gy * l, gz * l])
}

#[inline(always)]
fn wind(g: &Grid, p: [f32; 3]) -> [f32; 3] {
    let n = g.n;
    if n[0] == 0 { return [0.0; 3] }
    let mut i = [0usize; 3];
    let mut f = [0f32; 3];
    for c in 0..3 { let a = ((p[c] - g.corner[c]) * g.per).clamp(0.0, (n[c] - 1) as f32 - 1e-3); i[c] = a as usize; f[c] = a - i[c] as f32 }
    let mut o = F::all(0.0);
    for q in 0..4 {
        let (y, z) = (q & 1, q >> 1);
        let w = (if y == 1 { f[1] } else { 1.0 - f[1] }) * (if z == 1 { f[2] } else { 1.0 - f[2] });
        let a = 4 * (((i[2] + z) * n[1] + i[1] + y) * n[0] + i[0]);
        let r = &g.s[a..a + 8];
        o = o + F::from([r[0], r[1], r[2], 0.0]) * F::all(w * (1.0 - f[0])) + F::from([r[4], r[5], r[6], 0.0]) * F::all(w * f[0]);
    }
    let o = o.get();
    [o[0], o[1], o[2]]
}

/// Move on by `dt` seconds to the bones, skin and air now in the rooms.
#[no_mangle]
pub extern "C" fn frame(dt: f32) {
    let h = hair();
    let k = floats(KNOBS);
    let now = [Pose::read(&floats(BONES)[0..16]), Pose::read(&floats(BONES)[16..32])];
    if h.fresh { h.shell_old = floats(SKIN)[..4 * h.shells].to_vec() }
    if dt <= 0.0 { return }
    let steps = ((dt * k[PACE] - 0.01).ceil() as usize).max(1);
    let s = dt / steps as f32;
    h.tick = h.tick.wrapping_add(1);
    // How heavy the hair is just now: 1 at rest, 2 when a landing stops the head, 0 while she falls.
    let to = middle(h, &now[0]);
    let speed: P3 = core::array::from_fn(|c| (to[c] - h.went[c]) / dt);
    if h.fresh { h.speed = speed }
    let r = &now[0].r;
    let pull: P3 = core::array::from_fn(|c| -(speed[c] - h.speed[c]) / dt + [k[PUSH], -k[GRAVITY], k[PUSH + 1]][c]);
    let want = (-(r[3] * pull[0] + r[4] * pull[1] + r[5] * pull[2]) / k[GRAVITY].max(1e-3)).clamp(0.0, 3.0);
    h.load += (want - h.load) * (1.0 - (-dt / 0.02).exp());
    // The same straight down, and less than nothing when the head is thrown down faster than hair falls.
    h.bob += ((-pull[1] / k[GRAVITY].max(1e-3)).clamp(-1.0, 3.0) - h.bob) * (1.0 - (-dt / 0.02).exp());
    h.went = to;
    h.speed = speed;
    touch(h, &now, dt);
    let was = h.old;
    for i in 0..steps {
        beside(h, s);
        step(h, &was, &now, i, steps, s);
    }
    mend(h, &now);
    lead_out(h, &was, &now, dt);
    let x = core::mem::take(&mut h.x);
    frames(h, &x, &now[0].r, true);
    h.x = x;
    others(h, &now, dt);
    h.old = now;
    h.shell_old.copy_from_slice(&floats(SKIN)[..4 * h.shells]);
    h.fresh = false;
    write(h, 0, h.all);
}

/// Neighbours: their speeds even out, and they neither part nor close up by more than a share of their distance at rest.
fn beside(h: &mut Hair, s: f32) {
    let k = floats(KNOBS);
    let n = h.points;
    let zero = all(0.0, 0.0, 0.0);
    let (nil, one) = (F::all(0.0), F::all(1.0));
    let (rub, far, close, pull) = (F::all(1.0 - (-k[TOGETHER] * s).exp()), F::all(k[PART]), F::all(1.0 / k[PART]), F::all(0.25 / s));
    let (x, w) = (h.x.as_ptr() as *const f32, h.v.as_ptr() as *const f32);
    // Four hairs' neighbours, each somewhere else.
    let pick = |a: *const f32, at: &[u32; 4]| unsafe {
        let g = |c: usize| F::from([*a.add(at[0] as usize + c), *a.add(at[1] as usize + c), *a.add(at[2] as usize + c), *a.add(at[3] as usize + c)]);
        v(g(0), g(4), g(8))
    };
    for b in 0..h.blocks {
        for i in 2..n {
            let j = b * n + i;
            let (me, mine) = (h.x[j], h.v[j]);
            let (mut to, mut speed, mut count) = (zero, zero, nil);
            for r in 0..LINKS {
                let (at, rest) = (&h.link[LINKS * j + r], h.apart[LINKS * j + r]);
                let on = nil.below(rest, one, nil);
                let d = pick(x, at) - me;
                let l = dot(d, d).max(F::all(1e-12)).sqrt();
                let off = ((l - rest * far).max(nil) - (rest * close - l).max(nil)) * on;
                to = to + d * (off / l);
                speed = speed + (pick(w, at) - mine) * on;
                count = count + on;
            }
            h.push[j] = speed * (rub / count.max(one)) + to * pull;
        }
    }
}

fn step(h: &mut Hair, was: &[Pose; 2], now: &[Pose; 2], turn: usize, steps: usize, s: f32) {
    let k = floats(KNOBS);
    let (a, b) = (turn as f32 / steps as f32, (turn + 1) as f32 / steps as f32);
    let before = [Pose::mix(&was[0], &now[0], a), Pose::mix(&was[1], &now[1], a)];
    let m = [Pose::mix(&was[0], &now[0], b), Pose::mix(&was[1], &now[1], b)];
    let (one, nil) = (F::all(1.0), F::all(0.0));
    let (hh, dt, back) = (F::all(s * s), F::all(s), F::all(1.0 / s));
    let hangs = k[HANGS];
    let fall = all(k[PUSH] * s, k[GRAVITY] * s * ((1.0 - hangs) * h.bob - 1.0), k[PUSH + 1] * s);
    let load = F::all(h.load * k[GRAVITY] * s * hangs);
    let (airy, calm, rub, top, least) = (F::all(k[AIRY] * s), F::all(k[CALM] * s), F::all(k[RUB]), F::all(k[TOP] * s), F::all(k[LEAST]));
    let (stiff, volume) = (F::all(k[STIFF]), F::all(k[VOLUME]));
    let last = (h.points - 1) as f32;
    let cushion = { let c = k[CUSHION] * s * s; F::all(c / (1.0 + c)) };
    let n = h.points;
    let (mut c1, mut d1) = ([nil; 64], [nil; 64]);
    let mut way = [all(0.0, 0.0, 0.0); 64];
    for q in 0..h.blocks {
        let o = q * n;
        let neck = h.neck[q];
        let len = h.len[q];
        for i in 0..2 { h.p[o + i] = h.x[o + i]; h.x[o + i] = seat(&m, h.home[o + i], neck) }
        // No point goes further in one step, against its root, than the length solve can bring back.
        let (shift, reach) = (h.x[o] - h.p[o], len * F::all(1.5));
        for i in 2..n {
            let j = o + i;
            h.p[j] = h.x[j];
            let u_ = i as f32 / last;
            let place = seat(&m, h.home[j], neck);
            let along = (place - seat(&before, h.home[j], neck)) * back;
            // Hair on the head goes with it. What hangs is slowed by the hair it lies in, most where it leaves the head.
            let lies = h.lies[j];
            let g = F::all(k[GRIP] * s * (1.0 - 0.7 * u_)) + lies * F::all(20.0 * s);
            // What carries it has gone when it has swung away from there.
            let away = h.x[j] - seat(&before, h.home[j], neck);
            let bears = one - ((dot(away, away).sqrt() - F::all(0.03)) * F::all(1.0 / 0.07)).max(nil).min(one);
            let up = m[0].turn(h.carried[j]) * (load * bears);
            let v0 = h.v[j] + h.push[j];
            let wind = h.air[j] - v0;
            // Drag is taken at the end of the step, so a gale cannot throw a hair past the speed of the air.
            let d = airy * h.open[j] * dot(wind, wind).sqrt();
            let u = (v0 + fall + up + h.air[j] * d + along * g) * (one / (one + d + calm + g));
            let go = u * dt - shift;
            let far = dot(go, go).max(F::all(1e-16)).sqrt();
            let mut x = h.x[j] + shift + go * (reach / far).min(one);
            let c = (lies * F::all(4000.0) + F::all(k[BODY] * (1.0 - 0.6 * u_))) * hh;
            x = x + (place - x) * (c / (one + c));
            h.x[j] = x;
        }
        // Resting angles, from the root out.
        let mut t = unit(h.x[o + 1] - h.x[o]);
        let mut side = m[0].turn(h.side[q]);
        side = unit(side - t * dot(side, t));
        let f_ = { let c = h.bend[q] * stiff * hh; c / (one + c) * F::all(0.5) };
        for i in 1..n - 1 {
            let j = o + i;
            let e = h.shape[j];
            let want = h.x[j] + t * e.x + side * e.y + cross(t, side) * e.z;
            let f = (want - h.x[j + 1]) * f_;
            // As much one way as the other: what is left over would be a push from nowhere that turns with the hair, and its tip would never rest.
            h.x[j + 1] = h.x[j + 1] + f;
            if i > 1 { h.x[j] = h.x[j] - f }
            let to = unit(h.x[j + 1] - h.x[j]);
            side = carry(side, t, to);
            t = to;
        }
        // Length, all segments of a hair at once.
        for i in 1..n - 1 {
            let d = h.x[o + i + 1] - h.x[o + i];
            let l = dot(d, d).max(F::all(1e-16)).sqrt();
            way[i] = d * (one / l);
            d1[i] = l - len; // for now: how much too long
        }
        for i in 1..n - 1 {
            let c = d1[i];
            let main = F::all(if i == 1 { 1.0 } else { 2.0 } + 1e-4);
            let next = if i < n - 2 { nil - dot(way[i], way[i + 1]) } else { nil };
            if i == 1 { c1[1] = next / main; d1[1] = c / main }
            else {
                let low = nil - dot(way[i - 1], way[i]);
                let den = one / (main - low * c1[i - 1]);
                c1[i] = next * den;
                d1[i] = (c - low * d1[i - 1]) * den;
            }
        }
        // A strand folded back on itself makes this solve overshoot. No point needs to move further than it can have gone in one step, so the pull
        // in a segment is at most that for every point beyond it.
        let most = |a: F, beyond: usize| { let m = reach * F::all(beyond as f32); a.min(m).max(nil - m) };
        let near = |d: V| d * (reach / dot(d, d).max(F::all(1e-16)).sqrt()).min(one);
        let mut pull = most(d1[n - 2], 1);
        h.x[o + n - 1] = h.x[o + n - 1] - near(way[n - 2] * pull);
        for i in (1..n - 2).rev() {
            let mine = most(d1[i] - c1[i] * pull, n - 1 - i);
            h.x[o + i + 1] = h.x[o + i + 1] + near(way[i + 1] * pull - way[i] * mine);
            pull = mine;
        }
        // Walls. None pushes further than most of a segment at once: a deep point comes out over a few steps instead of tearing the strand.
        let most = len * F::all(0.6);
        for i in 2..n {
            let j = o + i;
            let mut x = h.x[j];
            let gap = h.gap[j] * volume;
            let hard = least.min(gap);
            {
                let w = m[0].turn(h.wall[j]);
                let at = m[0].back(x);
                let d = h.off[j] + dot(h.wall[j], at);
                let push = (hard - d).max(nil).min(most);
                let soft = (gap - d.max(hard)).max(nil) * cushion;
                x = x + w * (push + soft);
                let slip = x - h.p[j] - (m[0].place(at) - before[0].place(at));
                let flat = slip - w * dot(slip, w);
                let l = dot(flat, flat).max(F::all(1e-16)).sqrt();
                x = x - flat * (rub * (push + soft) / l).min(one);
            }
            {
                let place = h.from[j] + (h.by[j] - h.from[j]) * F::all(b);
                let r = x - place;
                let d = dot(r, h.up[j]);
                let wide = dot(r, r) - d * d;
                let on = wide.below(F::all(BESIDE * BESIDE), h.on[j], nil);
                let push = (hard - d).max(nil).min(most) * on;
                let soft = (gap - d.max(hard)).max(nil) * cushion * on;
                x = x + h.up[j] * (push + soft);
                let slip = x - h.p[j] - (h.by[j] - h.from[j]) * F::all(1.0 / steps as f32);
                let flat = slip - h.up[j] * dot(slip, h.up[j]);
                let l = dot(flat, flat).max(F::all(1e-16)).sqrt();
                x = x - flat * (rub * (push + soft) / l).min(one);
            }
            let u = x - h.p[j];
            let l = dot(u, u).max(F::all(1e-16)).sqrt();
            h.x[j] = x;
            h.v[j] = u * (back * (top / l).min(one));
        }
    }
}

/// All other hairs: beside the ones they go with, at their own length, and clear of the skin.
fn others(h: &mut Hair, now: &[Pose; 2], dt: f32) {
    let n = h.points;
    let (one, nil) = (F::all(1.0), F::all(0.0));
    let k = floats(KNOBS);
    let least = F::all(k[LEAST]);
    let back = F::all(1.0 / dt);
    for b in h.blocks..h.all {
        let o = b * n;
        let mut was = all(0.0, 0.0, 0.0);
        for i in 0..n {
            let j = o + i;
            h.p[j] = h.x[j];
            if i < 2 { h.x[j] = seat(now, h.home[j], h.neck[b]); was = h.x[j]; continue }
            let mut q = [nil; 4];
            for l in 0..4 {
                let g = (4 * b + l).min(h.total - 1) - h.guides;
                let r = 2 * LEADS * (g * n + i);
                let mut a = nil;
                for e in r..r + 2 * LEADS {
                    let (w, c) = unsafe { (*h.with.get_unchecked(e), h.node.get_unchecked(*h.whom.get_unchecked(e) as usize)) };
                    a = a + c[0] * w.only::<3>() + c[1] * w.only::<0>() + c[2] * w.only::<1>() + c[3] * w.only::<2>();
                }
                q[l] = a;
            }
            let [x, y, z] = F::turned(q[0], q[1], q[2], q[3]);
            let to = v(x, y, z);
            let d = to - was;
            was = to;
            h.x[j] = h.x[j - 1] + d * (h.len[b] / dot(d, d).max(F::all(1e-16)).sqrt());
        }
        for i in 2..n {
            let j = o + i;
            let mut x = h.x[j];
            let hard = least.min(h.gap[j]).max(h.gap[j] * F::all(0.5));
            let w = now[0].turn(h.wall[j]);
            x = x + w * (hard - h.off[j] - dot(h.wall[j], now[0].back(x))).max(nil);
            let r = x - h.by[j];
            let d = dot(r, h.up[j]);
            let on = (dot(r, r) - d * d).below(F::all(BESIDE * BESIDE), h.on[j], nil);
            x = x + h.up[j] * ((hard - d).max(nil) * on);
            h.x[j] = x;
            h.v[j] = (x - h.p[j]) * back;
        }
        let _ = one;
    }
}

/// Points and frames for drawing.
fn write(h: &mut Hair, first: usize, end: usize) {
    let (out, side, wall) = (floats(OUT), floats(OUT_SIDE), floats(WALL));
    let m = Pose::read(&floats(BONES)[0..16]);
    let n = h.points;
    for b in first..end {
        let o = b * n;
        let mut t = unit(h.x[o + 1] - h.x[o]);
        let mut s = m.turn(h.side[b]);
        s = unit(s - t * dot(s, t));
        for i in 0..n {
            if i > 0 {
                // The frame at a point halves the bend there.
                let to = if i < n - 1 { unit(h.x[o + i + 1] - h.x[o + i - 1]) } else { unit(h.x[o + i] - h.x[o + i - 1]) };
                s = carry(s, t, to);
                t = to;
            }
            let (x, y, z, sx, sy, sz) = (h.x[o + i].x.get(), h.x[o + i].y.get(), h.x[o + i].z.get(), s.x.get(), s.y.get(), s.z.get());
            // The skin beside this point as a plane, so that whatever is drawn near the hair can stay outside it too. A patch that is off to the
            // side, or that the hair itself lies well behind, says nothing about the skin here.
            let (away, r) = (h.up[o + i], h.x[o + i] - h.by[o + i]);
            let d = dot(r, away);
            let (on, wide, deep) = (h.on[o + i].get(), (dot(r, r) - d * d).get(), d.get());
            let (wx, wy, wz, wd) = (away.x.get(), away.y.get(), away.z.get(), dot(away, h.by[o + i]).get());
            for l in 0..4 {
                let g = 4 * b + l;
                if g >= h.total { break }
                let a = 4 * (g * n + i);
                out[a] = x[l]; out[a + 1] = y[l]; out[a + 2] = z[l];
                side[a] = sx[l]; side[a + 1] = sy[l]; side[a + 2] = sz[l];
                if a + 3 < wall.len() {
                    let k = on[l] * ((BESIDE - wide[l].max(0.0).sqrt()) / 0.008).clamp(0.0, 1.0) * ((deep[l] + 0.008) / 0.004).clamp(0.0, 1.0);
                    wall[a] = k * wx[l]; wall[a + 1] = k * wy[l]; wall[a + 2] = k * wz[l]; wall[a + 3] = k * wd[l];
                }
            }
        }
    }
}
/// The page asks for this after a frame in which not all were worked out; here that has been done.
#[no_mangle]
pub extern "C" fn follow(_total: usize) {}
#[no_mangle]
pub extern "C" fn load() -> f32 { hair().load }

/// Walls push last in a step, and may leave a segment too long. Draw every segment that is more than SLACK times its length back to that, from the
/// root out, and move what lies beyond along with it. The more it is off the more it moves, so nothing ever jumps, and a strand that hooked itself
/// around something lets go. One that is no longer a number starts again from its style.
fn mend(h: &mut Hair, m: &[Pose; 2]) {
    let n = h.points;
    for b in 0..h.blocks {
        let o = b * n;
        let limit = h.len[b] * F::all(SLACK);
        let mut worst = F::all(0.0);
        for i in 1..n - 1 {
            let d = h.x[o + i + 1] - h.x[o + i];
            let l = dot(d, d);
            worst = worst + (l - limit * limit).max(F::all(0.0)) + l * F::all(0.0); // the last term keeps what is not a number
        }
        let worst = worst.get();
        if worst.iter().all(|w| *w <= 0.0) { continue }
        let lost: [bool; 4] = std::array::from_fn(|l| !(worst[l] < 1.0));
        if lost.contains(&true) {
            unsafe { TORN += lost.iter().filter(|t| **t).count() as u32 }
            let pick = |old: F, new: F| { let (mut a, c) = (old.get(), new.get()); for l in 0..4 { if lost[l] { a[l] = c[l] } } F::from(a) };
            for i in 0..n {
                let k = o + i;
                let (x, y) = (h.x[k], seat(m, h.home[k], h.neck[b]));
                h.x[k] = v(pick(x.x, y.x), pick(x.y, y.y), pick(x.z, y.z));
                let (x, y) = (h.v[k], F::all(0.0));
                h.v[k] = v(pick(x.x, y), pick(x.y, y), pick(x.z, y));
            }
        }
        let mut shift = all(0.0, 0.0, 0.0);
        for i in 1..n - 1 {
            let k = o + i + 1;
            let x = h.x[k] + shift;
            let d = x - h.x[k - 1];
            let to = h.x[k - 1] + d * (limit / dot(d, d).max(F::all(1e-16)).sqrt()).min(F::all(1.0));
            shift = shift + to - x;
            h.x[k] = to;
        }
        for i in 0..n { h.p[o + i] = h.x[o + i] }
    }
}
/// A jump of the head, as at a cut from one scene to another, can throw a strand right through it. Then both ends pull it out on their own side and
/// it never leaves. One that has been deep inside for a while is led back to its style.
fn lead_out(h: &mut Hair, was: &[Pose; 2], now: &[Pose; 2], dt: f32) {
    let n = h.points;
    let back = F::all(1.0 / dt);
    for b in 0..h.blocks {
        let o = b * n;
        let mut least = F::all(0.0);
        for k in o + 2..o + n { least = least.min(h.off[k] + dot(h.wall[k], now[0].back(h.x[k]))) }
        let least = least.get();
        let mut share = [0f32; 4];
        for l in 0..4 {
            let t = &mut h.stuck[4 * b + l];
            *t = if *t >= STUCK || least[l] < -INSIDE { *t + dt } else { 0.0 };
            if *t >= STUCK { share[l] = (dt / (STUCK + LEADING - *t).max(dt)).min(1.0) }
            if *t >= STUCK + LEADING { *t = 0.0; unsafe { LED += 1 } }
        }
        if share == [0.0; 4] { continue }
        let share = F::from(share);
        for k in o + 2..o + n {
            let (to, from) = (seat(now, h.home[k], h.neck[b]), seat(was, h.home[k], h.neck[b]));
            h.x[k] = h.x[k] + (to - h.x[k]) * share;
            h.v[k] = h.v[k] + ((to - from) * back - h.v[k]) * share;
        }
    }
}
const INSIDE: f32 = 0.006; // metres; nothing that merely brushes the head gets as deep
const STUCK: f32 = 0.15; // seconds
const LEADING: f32 = 0.35;
static mut LED: u32 = 0;
/// How many strands were led out since the beginning.
#[no_mangle]
pub extern "C" fn led_out() -> u32 { unsafe { LED } }

const SLACK: f32 = 1.15;
static mut TORN: u32 = 0;
/// How many strands were lost and started again since the beginning.
#[no_mangle]
pub extern "C" fn torn() -> u32 { unsafe { TORN } }

/// What each point may run into, as flat walls: one from the head, one from the nearest skin. Looked up afresh for half of the hairs each frame,
/// for where they will be in the middle of the two; the skin itself is followed every frame.
fn touch(h: &mut Hair, now: &[Pose; 2], dt: f32) {
    let (skin, up, ring) = (floats(SKIN), floats(SKIN_UP), whole(SKIN_RING));
    let (room, air_room) = (Grid::new(GRID, FIELD), Grid::new(WIND, AIR));
    let ahead = F::all(dt * if h.fresh { 0.7 } else { 1.1 });
    let own = [0.0, 0.0, floats(KNOBS)[HEAD_WIND]];
    for b in 0..h.all {
        let afresh = h.fresh || (h.tick as usize + b) % 2 == 0;
        for i in 2..h.points {
            let k = b * h.points + i;
            if afresh {
                let p = h.x[k] + h.v[k] * ahead;
                let q = now[0].back(p);
                let (qx, qy, qz, px, py, pz) = (q.x.get(), q.y.get(), q.z.get(), p.x.get(), p.y.get(), p.z.get());
                let (mut n, mut o, mut air) = ([[0f32; 4]; 3], [0f32; 4], [[0f32; 4]; 3]);
                for l in 0..4 {
                    let (d, g) = field(&room, [qx[l], qy[l], qz[l]]);
                    for c in 0..3 { n[c][l] = g[c] }
                    o[l] = d - (g[0] * qx[l] + g[1] * qy[l] + g[2] * qz[l]);
                    // The nearest point of skin, walked to from the last one; those far from any skin look around less often.
                    let j = 4 * k + l;
                    if h.shells > 0 && (h.id[j] == u32::MAX || h.far[j] == 0 || (h.tick / 2 + i as u32) % 4 == 0) {
                        let dist = |s: usize| { let a = 4 * s; let (x, y, z) = (skin[a] - px[l], skin[a + 1] - py[l], skin[a + 2] - pz[l]); x * x + y * y + z * z };
                        let mut at = h.id[j] as usize;
                        if at >= h.shells { at = (0..h.shells).min_by(|a, b| dist(*a).total_cmp(&dist(*b))).unwrap() }
                        let mut best = dist(at);
                        for _ in 0..8 {
                            let mut next = at;
                            for r in 0..8 { let c = ring[8 * at + r] as usize; if c < h.shells { let e = dist(c); if e < best { best = e; next = c } } }
                            if next == at { break }
                            at = next;
                        }
                        h.id[j] = at as u32;
                        h.far[j] = (best > FAR * FAR) as u8;
                    }
                    let w = wind(&air_room, [px[l], py[l], pz[l]]);
                    for c in 0..3 { air[c][l] = w[c] + own[c] }
                }
                let f = |a: [[f32; 4]; 3]| v(F::from(a[0]), F::from(a[1]), F::from(a[2]));
                h.wall[k] = f(n); h.off[k] = F::from(o); h.air[k] = f(air);
            }
            let (mut by, mut to, mut from, mut on) = ([[0f32; 4]; 3], [[0f32; 4]; 3], [[0f32; 4]; 3], [0f32; 4]);
            let mut some = false;
            for l in 0..4 {
                let j = 4 * k + l;
                if h.shells > 0 && h.far[j] == 0 {
                    let a = 4 * h.id[j] as usize;
                    for c in 0..3 { by[c][l] = skin[a + c]; to[c][l] = up[a + c]; from[c][l] = h.shell_old[a + c] }
                    on[l] = 1.0;
                    some = true;
                }
            }
            h.on[k] = F::from(on);
            if some { let f = |a: [[f32; 4]; 3]| v(F::from(a[0]), F::from(a[1]), F::from(a[2])); h.by[k] = f(by); h.up[k] = f(to); h.from[k] = f(from) }
        }
    }
}

