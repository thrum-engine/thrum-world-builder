//! Long hair on a moving head: a few hundred guide hairs, four at a time. The same code settles a style offline (Python, as a
//! native library) and moves it live (browser), so what was approved offline is what the page starts from.
//!
//! Small steps of position-based dynamics, one pass each:
//! - Length is solved exactly along each hair (one tridiagonal system), so hair does not stretch however hard the head turns.
//! - Each segment wants to sit at its resting angle to the one before it, stiff at the root and soft at the tip, and each point is drawn
//!   to a place on the head. Those places were solved for with gravity on, so standing still is a balance and nothing sags when the page opens.
//! - Hair lies in other hair, and rubs against that far more than against the air: its speed evens out with that of the head.
//! - Head and ears push through a distance field, neck and shoulders through skin points that move with the body. Every point keeps the
//!   gap the hair beneath it needs, which is what gives hair its volume without testing hair against hair.
//! - Air drags every point toward its own speed; hair underneath feels less of it.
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
    }
    impl core::ops::Add for F { type Output = F; #[inline(always)] fn add(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] + o.0[i])) } }
    impl core::ops::Sub for F { type Output = F; #[inline(always)] fn sub(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] - o.0[i])) } }
    impl core::ops::Mul for F { type Output = F; #[inline(always)] fn mul(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] * o.0[i])) } }
    impl core::ops::Div for F { type Output = F; #[inline(always)] fn div(self, o: F) -> F { F(core::array::from_fn(|i| self.0[i] / o.0[i])) } }
}

/// Three numbers for each of four hairs.
#[derive(Clone, Copy)]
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
const SKIN: usize = 8; const SKIN_UP: usize = 9; const SKIN_RING: usize = 10; const AIR: usize = 11; const OUT: usize = 12; const OUT_SIDE: usize = 13; const NEAR: usize = 14; const WALL: usize = 15; const LEAD: usize = 16; const HAND: usize = 17;
// Knobs: how the caller tunes a frame.
const GRAVITY: usize = 0; const DRAG: usize = 1; const PACE: usize = 2; const RUB: usize = 3; const TOP: usize = 4; const TOGETHER: usize = 5; const STIFF: usize = 6; const HOLD: usize = 7; const CALM: usize = 8; const LEAST: usize = 9; const CUSHION: usize = 10; const VOLUME: usize = 11;
const ANGLES: usize = 12; // 1: resting angles are those of START, how the hair hangs. 0: those of the places it is drawn to
const GRIP: usize = 13;
const GRID: usize = 16; // x, y, z of the corner, cell, then three counts
const WIND: usize = 24; // the same for the air
const FAR: f32 = 0.11; // metres; hairs further than this from any skin look around for it less often
const PART: f32 = 0.025; // seconds
const HANDS: usize = 4; // fingers and brushes at once, 12 numbers each: one end and how thick, the other end and whether it is there, how fast it moves and how much hair clings to it
const SETS: f32 = 0.12; // seconds in which hair under a hand takes on the place and the shape it is brushed into
const BESIDE: f32 = 0.024; // a patch of skin counts as the wall for what lies no further to its side; its neighbours are 11 mm apart

struct Hair {
    points: usize, blocks: usize, guides: usize, shells: usize,
    x: Vec<V>, p: Vec<V>, v: Vec<V>,
    rest: Vec<V>, shape: Vec<V>, side: Vec<V>, len: Vec<F>, neck: Vec<F>,
    lift: Vec<V>, held: Vec<u8>, // how much higher hair is drawn than it hangs; which hairs a hand has touched in this frame
    hold: Vec<F>, bend: Vec<F>, gap: Vec<F>, open: Vec<F>, air: Vec<V>,
    wall: Vec<V>, off: Vec<F>, by: Vec<V>, up: Vec<V>, from: Vec<V>, on: Vec<F>, id: Vec<u32>, far: Vec<u8>, stuck: Vec<f32>,
    old: [Pose; 2], shell_old: Vec<f32>, tick: u32, fresh: bool,
    later: f32, // seconds from the end of this part to the end of the frame
}
static mut HAIR: Option<Hair> = None;

fn gather(a: &[f32], g: usize, p: usize, points: usize, guides: usize) -> (V, F) {
    let mut o = [[0f32; 4]; 4];
    for l in 0..4 { let k = 4 * ((g * 4 + l).min(guides - 1) * points + p); for c in 0..4 { o[c][l] = a[k + c] } }
    (v(F::from(o[0]), F::from(o[1]), F::from(o[2])), F::from(o[3]))
}

/// Read what the caller put in the rooms. `guides` hairs of `points` points, `shells` points of skin.
#[no_mangle]
pub extern "C" fn ready(guides: usize, points: usize, shells: usize) {
    let blocks = (guides + 3) / 4;
    let n = blocks * points;
    let zero = all(0.0, 0.0, 0.0);
    let one = F::all(0.0);
    let mut h = Hair {
        points, blocks, guides, shells, x: vec![zero; n], p: vec![zero; n], v: vec![zero; n], rest: vec![zero; n], shape: vec![zero; n], side: vec![zero; blocks], len: vec![one; blocks], neck: vec![one; blocks],
        lift: vec![zero; n], held: vec![0; 4 * blocks], hold: vec![one; n], bend: vec![one; n], gap: vec![one; n], open: vec![one; n], air: vec![zero; n], wall: vec![zero; n], off: vec![one; n], by: vec![zero; n], up: vec![zero; n], from: vec![zero; n], on: vec![one; n],
        id: vec![u32::MAX; 4 * n], far: vec![0; 4 * n], stuck: vec![0.0; 4 * blocks], old: [Pose::STILL; 2], shell_old: vec![], tick: 0, fresh: true, later: 0.0,
    };
    for b in 0..blocks {
        let mut g = [[0f32; 4]; 2];
        for l in 0..4 { let k = 4 * (b * 4 + l).min(guides - 1); g[0][l] = floats(GUIDE)[k]; g[1][l] = floats(GUIDE)[k + 1] }
        h.len[b] = F::from(g[0]);
        h.neck[b] = F::from(g[1]);
        h.side[b] = gather(floats(SIDE), b, 0, 1, guides).0;
        for i in 0..points {
            let k = b * points + i;
            h.rest[k] = gather(floats(REST), b, i, points, guides).0;
            h.x[k] = gather(floats(START), b, i, points, guides).0;
            h.lift[k] = h.rest[k] - h.x[k];
            let (t, w) = gather(floats(TRAIT), b, i, points, guides);
            h.hold[k] = t.x; h.bend[k] = t.y; h.gap[k] = t.z; h.open[k] = w;
        }
    }
    unsafe { HAIR = Some(h) }
    reshape();
}

/// Take resting angles and traits again, after the caller changed them.
#[no_mangle]
pub extern "C" fn reshape() {
    let h = unsafe { HAIR.as_mut().unwrap() };
    let model = if floats(KNOBS)[ANGLES] > 0.5 { START } else { REST };
    for b in 0..h.blocks {
        let o = b * h.points;
        let (points, guides) = (h.points, h.guides);
        let hangs = |i: usize| gather(floats(model), b, i, points, guides).0;
        for i in 0..h.points {
            h.rest[o + i] = gather(floats(REST), b, i, h.points, h.guides).0;
            let (t, w) = gather(floats(TRAIT), b, i, h.points, h.guides);
            h.hold[o + i] = t.x; h.bend[o + i] = t.y; h.gap[o + i] = t.z; h.open[o + i] = w;
        }
        let mut t = unit(hangs(1) - hangs(0));
        let mut n = h.side[b];
        n = unit(n - t * dot(n, t));
        for i in 1..h.points - 1 {
            // Only the way it points. A resting piece longer than the real one would push along the hair and set its tip whipping, like a loose hose.
            let to = unit(hangs(i + 1) - hangs(i));
            let d = to * h.len[b];
            h.shape[o + i] = v(dot(d, t), dot(d, n), dot(d, cross(t, n)));
            n = carry(n, t, to);
            t = to;
        }
    }
}

/// Put every hair where START says, on the bones as they are now, at rest.
#[no_mangle]
pub extern "C" fn reset() {
    let h = unsafe { HAIR.as_mut().unwrap() };
    let m = [Pose::read(&floats(BONES)[0..16]), Pose::read(&floats(BONES)[16..32])];
    for b in 0..h.blocks {
        for i in 0..h.points {
            let k = b * h.points + i;
            let a = gather(floats(START), b, i, h.points, h.guides).0;
            h.x[k] = seat(&m, a, h.neck[b]);
            h.p[k] = h.x[k];
            h.v[k] = all(0.0, 0.0, 0.0);
        }
    }
    h.old = m;
    h.fresh = true;
    write();
}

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

/// Move on by `dt` seconds to the bones, skin and air now in the rooms. What hair touches is looked up once for every part of a frame, so a slow page takes its long frames in several.
#[no_mangle]
pub extern "C" fn frame(dt: f32) {
    let h = unsafe { HAIR.as_mut().unwrap() };
    let now = [Pose::read(&floats(BONES)[0..16]), Pose::read(&floats(BONES)[16..32])];
    if h.fresh { h.shell_old = floats(SKIN)[..4 * h.shells].to_vec() }
    if dt <= 0.0 { return }
    let was = h.old;
    let parts = ((dt / PART).ceil() as usize).clamp(1, 5);
    for j in 1..=parts {
        let m = if j == parts { now } else { core::array::from_fn(|i| Pose::mix(&was[i], &now[i], j as f32 / parts as f32)) };
        h.later = dt * (parts - j) as f32 / parts as f32;
        part(h, m, dt / parts as f32);
    }
    write();
}

fn part(h: &mut Hair, now: [Pose; 2], dt: f32) {
    let k = floats(KNOBS);
    let steps = ((dt * k[PACE]).ceil() as usize).max(1);
    let s = dt / steps as f32;
    h.tick = h.tick.wrapping_add(1);
    touch(h, &now, dt);
    if k[TOGETHER] > 0.0 { together(h, k[TOGETHER]) }
    let was = h.old;
    for c in h.held.iter_mut() { *c = 0 }
    for i in 0..steps { step(h, &was, &now, i, steps, s) }
    mend(h, &now);
    brushed(h, &now, dt);
    lead_out(h, &was, &now, dt);
    h.old = now;
    h.shell_old.copy_from_slice(&floats(SKIN)[..4 * h.shells]);
    h.fresh = false;
}

/// Hair stays where a hand puts it: what it is drawn to, and how it bends, goes along while it is touched. Hair that nobody touches keeps its style.
fn brushed(h: &mut Hair, m: &[Pose; 2], dt: f32) {
    let n = h.points;
    let much = 1.0 - (-dt / SETS).exp();
    for b in 0..h.blocks {
        let on: [f32; 4] = core::array::from_fn(|l| if h.held[4 * b + l] > 0 { much } else { 0.0 });
        if on == [0.0; 4] { continue }
        let (o, share, neck) = (b * n, F::from(on), h.neck[b]);
        let zero = all(0.0, 0.0, 0.0);
        let unturn = |a: V| { let p = m[0].back(a) - m[0].back(zero); p + ((m[1].back(a) - m[1].back(zero)) - p) * neck };
        for i in 2..n {
            let j = o + i;
            let off = h.x[j] - seat(m, h.rest[j] - h.lift[j], neck);
            // What held it up in its style holds it no longer: it hangs by its own weight.
            h.rest[j] = h.rest[j] + unturn(off) * share - h.lift[j] * share;
            h.lift[j] = h.lift[j] * (F::all(1.0) - share);
            // And it lies as close to the skin as it was pressed.
            let over = h.off[j] + dot(h.wall[j], m[0].back(h.x[j]));
            h.gap[j] = h.gap[j] + (h.gap[j].min(over.max(F::all(0.0016))) - h.gap[j]) * share;
        }
        let mut t = unit(h.x[o + 1] - h.x[o]);
        let mut side = m[0].turn(h.side[b]);
        side = unit(side - t * dot(side, t));
        for i in 1..n - 1 {
            let to = unit(h.x[o + i + 1] - h.x[o + i]);
            let d = to * h.len[b];
            let bent = v(dot(d, t), dot(d, side), dot(d, cross(t, side)));
            h.shape[o + i] = h.shape[o + i] + (bent - h.shape[o + i]) * share;
            side = carry(side, t, to);
            t = to;
        }
    }
}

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
                let (x, y) = (h.x[k], seat(m, gather(floats(START), b, i, n, h.guides).0, h.neck[b]));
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
            let (to, from) = (seat(now, h.rest[k], h.neck[b]), seat(was, h.rest[k], h.neck[b]));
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
    for b in 0..h.blocks {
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
                    for c in 0..3 { air[c][l] = w[c] }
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

/// Neighbours drag each other along, as hairs in one head of hair do.
fn together(h: &mut Hair, share: f32) {
    let near = whole(NEAR);
    let n = h.points;
    let read = |v: &Vec<V>, g: usize, i: usize| { let q = &v[g / 4 * n + i]; let l = g % 4; [q.x.get()[l], q.y.get()[l], q.z.get()[l]] };
    let old = h.v.clone();
    for b in 0..h.blocks {
        for i in 2..n {
            let mut m = [[0f32; 4]; 3];
            for l in 0..4 {
                let g = (4 * b + l).min(h.guides - 1);
                let (mut s, mut c) = ([0f32; 3], 0f32);
                for r in 0..4 { let o = near[4 * g + r] as usize; if o < h.guides { let q = read(&old, o, i); for a in 0..3 { s[a] += q[a] } c += 1.0 } }
                let me = read(&old, g, i);
                for a in 0..3 { m[a][l] = if c > 0.0 { s[a] / c } else { me[a] } }
            }
            let k = b * n + i;
            h.v[k] = old[k] + (v(F::from(m[0]), F::from(m[1]), F::from(m[2])) - old[k]) * F::all(share);
        }
    }
}

fn step(h: &mut Hair, was: &[Pose; 2], now: &[Pose; 2], turn: usize, steps: usize, s: f32) {
    let k = floats(KNOBS);
    let (a, b) = (turn as f32 / steps as f32, (turn + 1) as f32 / steps as f32);
    let before = [Pose::mix(&was[0], &now[0], a), Pose::mix(&was[1], &now[1], a)];
    let m = [Pose::mix(&was[0], &now[0], b), Pose::mix(&was[1], &now[1], b)];
    let one = F::all(1.0);
    let (hh, dt, back) = (F::all(s * s), F::all(s), F::all(1.0 / s));
    let fall = all(0.0, -k[GRAVITY] * s, 0.0);
    let (drag, calm, rub, top, least) = (F::all(k[DRAG] * s), F::all(k[CALM] * s), F::all(k[RUB]), F::all(k[TOP] * s), F::all(k[LEAST]));
    let (stiff, firm, volume) = (F::all(k[STIFF]), F::all(k[HOLD]), F::all(k[VOLUME]));
    let last = (h.points - 1) as f32;
    let grip = |i: usize| F::all(k[GRIP] * s * (1.0 - 0.6 * i as f32 / last));
    let cushion = { let c = k[CUSHION] * s * s; F::all(c / (1.0 + c)) };
    let n = h.points;
    let hand = floats(HAND);
    let (mut c1, mut d1) = ([F::all(0.0); 64], [F::all(0.0); 64]);
    let mut way = [all(0.0, 0.0, 0.0); 64];
    for q in 0..h.blocks {
        let o = q * n;
        let neck = h.neck[q];
        let len = h.len[q];
        for i in 0..2 { h.p[o + i] = h.x[o + i]; h.x[o + i] = seat(&m, h.rest[o + i], neck) }
        // No point goes further in one step, against its root, than the length solve can bring back. Short hair feels that in a gale.
        let (shift, reach) = (h.x[o] - h.p[o], len * F::all(1.5));
        for i in 2..n {
            let j = o + i;
            h.p[j] = h.x[j];
            // Drag is taken at the end of the step, so a gale cannot throw a hair past the speed of the air.
            let d = drag * h.open[j];
            let place = seat(&m, h.rest[j], neck);
            let g = grip(i);
            let along = (place - seat(&before, h.rest[j], neck)) * back;
            let u = (h.v[j] + fall + h.air[j] * d + along * g) * (one / (one + d + calm + g));
            let go = u * dt - shift;
            let far = dot(go, go).max(F::all(1e-16)).sqrt();
            let mut x = h.x[j] + shift + go * (reach / far).min(one);
            let c = h.hold[j] * firm * hh;
            x = x + (place - x) * (c / (one + c));
            h.x[j] = x;
        }
        // Resting angles, from the root out.
        let mut t = unit(h.x[o + 1] - h.x[o]);
        let mut side = m[0].turn(h.side[q]);
        side = unit(side - t * dot(side, t));
        for i in 1..n - 1 {
            let j = o + i;
            let e = h.shape[j];
            let want = h.x[j] + t * e.x + side * e.y + cross(t, side) * e.z;
            let c = h.bend[j] * stiff * hh;
            let f = (want - h.x[j + 1]) * (c / (one + c));
            // As much one way as the other: what is left over would be a push from nowhere that turns with the hair, and its tip would never rest.
            h.x[j + 1] = h.x[j + 1] + f * F::all(0.5);
            if i > 1 { h.x[j] = h.x[j] - f * F::all(0.5) }
            let to = unit(h.x[j + 1] - h.x[j]);
            side = carry(side, t, to);
            t = to;
        }
        // Length, all segments of a hair at once.
        for i in 1..n - 1 {
            let d = h.x[o + i + 1] - h.x[o + i];
            let l = dot(d, d).max(F::all(1e-16)).sqrt();
            way[i] = d * (one / l);
            let c = l - len;
            let (w0, w1) = (if i == 1 { 0.0 } else { 1.0 }, 1.0);
            let main = F::all(w0 + w1 + 1e-4);
            if i == 1 { c1[1] = F::all(0.0); d1[1] = c / main; if n > 3 { let ahead = unit(h.x[o + 3] - h.x[o + 2]); c1[1] = F::all(-1.0) * dot(way[1], ahead) / main } }
            else {
                let low = F::all(-1.0) * dot(way[i - 1], way[i]);
                let den = one / (main - low * c1[i - 1]);
                if i < n - 2 { let ahead = unit(h.x[o + i + 2] - h.x[o + i + 1]); c1[i] = F::all(-1.0) * dot(way[i], ahead) * den }
                d1[i] = (c - low * d1[i - 1]) * den;
            }
        }
        // A strand folded back on itself makes this solve overshoot. No point needs to move further than it can have gone in one step, so the pull
        // in a segment is at most that for every point beyond it.
        let most = |a: F, beyond: usize| { let m = reach * F::all(beyond as f32); a.min(m).max(F::all(-1.0) * m) };
        let near = |d: V| d * (reach / dot(d, d).max(F::all(1e-16)).sqrt()).min(one);
        let mut pull = most(d1[n - 2], 1);
        h.x[o + n - 1] = h.x[o + n - 1] - near(way[n - 2] * pull);
        for i in (1..n - 2).rev() {
            let mine = most(d1[i] - c1[i] * pull, n - 1 - i);
            h.x[o + i + 1] = h.x[o + i + 1] + near(way[i + 1] * pull - way[i] * mine);
            pull = mine;
        }
        // Hands. A finger is finer than the pieces of a guide are long, so it is the pieces that it meets and not only their ends.
        for c in hand.chunks_exact(12).take(HANDS) {
            if c[7] <= 0.0 { continue }
            let go = all(c[8], c[9], c[10]);
            // It is where the caller put it at the end of the frame.
            let from = all(c[0], c[1], c[2]) + go * F::all(-(1.0 - b) * s * steps as f32 - h.later);
            let along = all(c[4] - c[0], c[5] - c[1], c[6] - c[2]);
            let long = dot(along, along).max(F::all(1e-8));
            let (none, wide, cling) = (F::all(0.0), F::all(c[3]), F::all(c[11]));
            for i in 1..n - 1 {
                let (j, k) = (o + i, o + i + 1);
                let piece = h.x[k] - h.x[j];
                let r = h.x[j] - from;
                let (e, f, g, both) = (dot(piece, piece).max(F::all(1e-8)), dot(along, r), dot(piece, r), dot(piece, along));
                let mut u = ((both * f - g * long) / (e * long - both * both).max(F::all(1e-12))).max(none).min(one);
                let t = ((both * u + f) / long).max(none).min(one);
                u = ((both * t - g) / e).max(none).min(one);
                let near = r + piece * u - along * t;
                let d = dot(near, near).max(F::all(1e-12)).sqrt();
                let push = (wide - d).max(none).min(len * F::all(0.6));
                let on = none.below(push, one, none);
                let lanes = on.get();
                if lanes == [0.0; 4] { continue }
                for l in 0..4 { if lanes[l] > 0.0 { h.held[4 * q + l] = 1 } }
                let (wa, wb) = (if i == 1 { none } else { one - u }, u);
                let share = one / (wa * wa + wb * wb).max(F::all(0.1));
                let out = near * (push / d * share);
                h.x[j] = h.x[j] + out * wa;
                h.x[k] = h.x[k] + out * wb;
                // Hair clings to it: what slides along it is held back.
                let slip = (h.x[j] - h.p[j]) * (one - u) + (h.x[k] - h.p[k]) * u - go * dt;
                h.x[j] = h.x[j] - slip * (on * cling * wa);
                h.x[k] = h.x[k] - slip * (on * cling * wb);
            }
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
                let push = (hard - d).max(F::all(0.0)).min(most);
                let soft = (gap - d.max(hard)).max(F::all(0.0)) * cushion;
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
                let on = wide.below(F::all(BESIDE * BESIDE), h.on[j], F::all(0.0));
                let push = (hard - d).max(F::all(0.0)).min(most) * on;
                let soft = (gap - d.max(hard)).max(F::all(0.0)) * cushion * on;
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

/// Guides that are not worked out themselves: each keeps its own shape, turned with the head, and moves with the one that leads it. The solved ones
/// come first; `total` counts both.
#[no_mangle]
pub extern "C" fn follow(total: usize) {
    let h = unsafe { HAIR.as_ref().unwrap() };
    let (lead, start, out, side, wall) = (whole(LEAD), floats(START), floats(OUT), floats(OUT_SIDE), floats(WALL));
    let r = Pose::read(&floats(BONES)[0..16]).r;
    let n = h.points;
    for g in h.guides..total {
        let q = lead[g] as usize;
        for i in 0..n {
            let (a, b) = (4 * (g * n + i), 4 * (q * n + i));
            let d: [f32; 3] = core::array::from_fn(|c| start[a + c] - start[b + c]);
            for c in 0..3 {
                out[a + c] = out[b + c] + r[c] * d[0] + r[3 + c] * d[1] + r[6 + c] * d[2];
                side[a + c] = side[b + c];
            }
            wall.copy_within(b..b + 4, a);
        }
    }
}

/// Points and frames for drawing.
fn write() {
    let h = unsafe { HAIR.as_mut().unwrap() };
    let (out, side, wall) = (floats(OUT), floats(OUT_SIDE), floats(WALL));
    let m = Pose::read(&floats(BONES)[0..16]);
    let n = h.points;
    for b in 0..h.blocks {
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
                if g >= h.guides { break }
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
