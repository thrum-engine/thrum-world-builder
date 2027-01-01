//! Flesh on a moving skeleton, one row per skin point.
//!
//! `pose`   joints from the clip, seated where this body's own skin says they are, with twist spread along each limb
//! `goal`   where a slow body would be: shapes solved offline for bent joints and working muscles, carried by dual quaternions
//! `live`   how the skin lags behind that: a layered shell in the resting frame. Fat and muscle hold it, the skin joins it, volume is kept
//! `finish` normals, turns, stretch
//! `tell`   the outcome as one small move and tilt a point, in the resting frame
//! `lay`    puts such moves on the bones as they stand now. All the page itself has to do while the rest runs in a worker
//!
//! Built to WebAssembly for the page and natively for the offline solves and tests, so all of them share one set of numbers.
//! No dependencies and one thread; written to move into the engine as it is.

#![allow(static_mut_refs, clippy::missing_safety_doc)]

use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};

#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(C, align(16))]
pub struct V(pub [f32; 4]);
/// Four numbers at a time. The browser's compiler does not find these by itself.
#[cfg(target_arch = "wasm32")]
mod wide {
    use super::V;
    use core::arch::wasm32::*;
    #[inline(always)] fn v(a: V) -> v128 { unsafe { core::mem::transmute(a) } }
    #[inline(always)] fn of(a: v128) -> V { unsafe { core::mem::transmute(a) } }
    #[inline(always)] pub fn add(a: V, b: V) -> V { of(f32x4_add(v(a), v(b))) }
    #[inline(always)] pub fn sub(a: V, b: V) -> V { of(f32x4_sub(v(a), v(b))) }
    #[inline(always)] pub fn mul(a: V, k: f32) -> V { of(f32x4_mul(v(a), f32x4_splat(k))) }
    #[inline(always)] pub fn dot(a: V, b: V) -> f32 { let p = f32x4_mul(v(a), v(b)); f32x4_extract_lane::<0>(p) + f32x4_extract_lane::<1>(p) + f32x4_extract_lane::<2>(p) }
    #[inline(always)] pub fn dot4(a: V, b: V) -> f32 { let p = f32x4_mul(v(a), v(b)); let q = f32x4_add(p, i32x4_shuffle::<2, 3, 0, 1>(p, p)); f32x4_extract_lane::<0>(q) + f32x4_extract_lane::<1>(q) }
    #[inline(always)] pub fn w(a: V, w: f32) -> V { of(f32x4_replace_lane::<3>(v(a), w)) }
    /// `a` times `k`, turned round if `a` and `lead` point apart; and `b` the same way.
    #[inline(always)] pub fn along(a: V, b: V, k: f32, lead: V) -> (V, V) {
        let p = f32x4_mul(v(a), v(lead));
        let p = f32x4_add(p, i32x4_shuffle::<2, 3, 0, 1>(p, p));
        let p = f32x4_add(p, i32x4_shuffle::<1, 0, 3, 2>(p, p));
        let k = v128_xor(f32x4_splat(k), v128_and(p, i32x4_splat(1 << 31)));
        (of(f32x4_mul(v(a), k)), of(f32x4_mul(v(b), k)))
    }
    #[inline(always)] pub fn back(a: V) -> V { of(v128_xor(v(a), u32x4(1 << 31, 1 << 31, 1 << 31, 0))) }
    #[inline(always)] pub fn at(x: f32, y: f32, z: f32) -> V { of(f32x4_replace_lane::<2>(f32x4_replace_lane::<1>(f32x4_replace_lane::<0>(f32x4_splat(0.), x), y), z)) }
    #[inline(always)] pub fn cross(a: V, b: V) -> V {
        let (a, b) = (v(a), v(b));
        let c = f32x4_sub(f32x4_mul(a, i32x4_shuffle::<1, 2, 0, 3>(b, b)), f32x4_mul(i32x4_shuffle::<1, 2, 0, 3>(a, a), b));
        of(i32x4_shuffle::<1, 2, 0, 3>(c, c))
    }
    /// Product of two turns.
    #[inline(always)] pub fn times(a: V, b: V) -> V {
        let (a, b) = (v(a), v(b));
        let x = f32x4_mul(i32x4_shuffle::<0, 0, 0, 0>(a, a), v128_xor(i32x4_shuffle::<3, 2, 1, 0>(b, b), u32x4(0, 1 << 31, 0, 1 << 31)));
        let y = f32x4_mul(i32x4_shuffle::<1, 1, 1, 1>(a, a), v128_xor(i32x4_shuffle::<2, 3, 0, 1>(b, b), u32x4(0, 0, 1 << 31, 1 << 31)));
        let z = f32x4_mul(i32x4_shuffle::<2, 2, 2, 2>(a, a), v128_xor(i32x4_shuffle::<1, 0, 3, 2>(b, b), u32x4(1 << 31, 0, 0, 1 << 31)));
        of(f32x4_add(f32x4_add(f32x4_mul(i32x4_shuffle::<3, 3, 3, 3>(a, a), b), x), f32x4_add(y, z)))
    }
}
#[cfg(not(target_arch = "wasm32"))]
mod wide {
    use super::V;
    macro_rules! each { ($f:expr) => { V([$f(0), $f(1), $f(2), $f(3)]) } }
    #[inline(always)] pub fn add(a: V, b: V) -> V { each!(|i: usize| a.0[i] + b.0[i]) }
    #[inline(always)] pub fn sub(a: V, b: V) -> V { each!(|i: usize| a.0[i] - b.0[i]) }
    #[inline(always)] pub fn mul(a: V, k: f32) -> V { each!(|i: usize| a.0[i] * k) }
    #[inline(always)] pub fn dot(a: V, b: V) -> f32 { a.0[0] * b.0[0] + a.0[1] * b.0[1] + a.0[2] * b.0[2] }
    #[inline(always)] pub fn dot4(a: V, b: V) -> f32 { dot(a, b) + a.0[3] * b.0[3] }
    #[inline(always)] pub fn w(a: V, w: f32) -> V { V([a.0[0], a.0[1], a.0[2], w]) }
    #[inline(always)] pub fn along(a: V, b: V, k: f32, lead: V) -> (V, V) { let k = if dot4(a, lead) < 0. { -k } else { k }; (mul(a, k), mul(b, k)) }
    #[inline(always)] pub fn back(a: V) -> V { V([-a.0[0], -a.0[1], -a.0[2], a.0[3]]) }
    #[inline(always)] pub fn at(x: f32, y: f32, z: f32) -> V { V([x, y, z, 0.]) }
    #[inline(always)] pub fn cross(a: V, b: V) -> V { let (a, b) = (a.0, b.0); V([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], 0.]) }
    #[inline(always)] pub fn times(a: V, b: V) -> V { let (a, b) = (a.0, b.0); V([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]]) }
}
impl Add for V { type Output = V; #[inline(always)] fn add(self, o: V) -> V { wide::add(self, o) } }
impl Sub for V { type Output = V; #[inline(always)] fn sub(self, o: V) -> V { wide::sub(self, o) } }
impl Mul<f32> for V { type Output = V; #[inline(always)] fn mul(self, k: f32) -> V { wide::mul(self, k) } }
impl AddAssign for V { #[inline(always)] fn add_assign(&mut self, o: V) { *self = *self + o } }
impl SubAssign for V { #[inline(always)] fn sub_assign(&mut self, o: V) { *self = *self - o } }
impl V {
    pub const ZERO: V = V([0.; 4]);
    #[inline(always)] pub fn at(x: f32, y: f32, z: f32) -> V { wide::at(x, y, z) }
    #[inline(always)] pub fn dot(self, o: V) -> f32 { wide::dot(self, o) }
    #[inline(always)] pub fn dot4(self, o: V) -> f32 { wide::dot4(self, o) }
    #[inline(always)] pub fn cross(self, o: V) -> V { wide::cross(self, o) }
    #[inline(always)] pub fn len(self) -> f32 { self.dot(self).sqrt() }
    #[inline(always)] pub fn unit(self) -> V { self * (1. / self.len().max(1e-12)) }
    #[inline(always)] pub fn w(self, w: f32) -> V { wide::w(self, w) }
    // As quaternions, x y z w.
    #[inline(always)] pub fn times(self, o: V) -> V { wide::times(self, o) }
    #[inline(always)] pub fn back(self) -> V { wide::back(self) }
    #[inline(always)] pub fn turn(self, v: V) -> V { let t = self.cross(v) * 2.; (v + t * self.0[3] + self.cross(t)).w(0.) }
    /// Where this turn takes the three axes.
    #[inline(always)] pub fn axes(self) -> [V; 3] {
        let [x, y, z, w] = self.0;
        let (a, b, c) = (x + x, y + y, z + z);
        let (xx, xy, xz, yy, yz, zz, wx, wy, wz) = (x * a, x * b, x * c, y * b, y * c, z * c, w * a, w * b, w * c);
        [V::at(1. - yy - zz, xy + wz, xz - wy), V::at(xy - wz, 1. - xx - zz, yz + wx), V::at(xz + wy, yz - wx, 1. - xx - yy)]
    }
    #[inline(always)] pub fn norm4(self) -> V { self * (1. / self.dot4(self).sqrt().max(1e-12)) }
}
/// Shortest turn from one unit direction to another.
fn arc(a: V, b: V) -> V {
    let d = a.dot(b);
    if d < -0.99999 { let s = if a.0[0].abs() < 0.8 { V::at(1., 0., 0.) } else { V::at(0., 1., 0.) }; return a.cross(s).unit().w(0.) }
    a.cross(b).w(1. + d).norm4()
}
fn about(axis: V, angle: f32) -> V { let (s, c) = (angle * 0.5).sin_cos(); (axis * s).w(c) }
/// How far a turn rolls about `axis`, read from a middle direction so that no reachable pose is near the half turn where roll loses its meaning.
fn roll(q: V, axis: V, middle: V) -> f32 {
    let a = middle.turn(axis);
    let read = |q: V| { let t = 2. * q.dot(a).atan2(q.0[3]); if t > std::f32::consts::PI { t - 2. * std::f32::consts::PI } else if t < -std::f32::consts::PI { t + 2. * std::f32::consts::PI } else { t } };
    let t = read(q.times(middle.back())) - read(middle.back());
    let full = 2. * std::f32::consts::PI;
    t - (t / full).round() * full
}

/// A bone whose flesh shares out the roll at both of its ends.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Limb { bone: u32, child: u32, parent: u32, first: u32, axis: V, mid_in: V, mid_out: V, reach: [f32; 4] } // reach: roll in is done by reach[0]; roll out starts at [1], ends at [2]
/// Offline shapes as a function of where a bone points and how it is rolled, seen from another bone.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Driver { from: u32, bone: u32, count: u32, data: u32, shape: u32, roll: f32, round: f32, side: f32, axis: V, middle: V }
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Flesh { mass: f32, area: f32, fat: f32, muscle: f32, thick: f32, damp: f32, bulk: f32, live: f32 } // kg, m², m/Pa, m/Pa, m, 0..1, Pa, 0 or 1
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Hand { point: V, push: V, grab: V } // w: on, force in newtons, how firmly it holds in N/m
/// A piece of skin on something hard. `out`: the way off it in the world, and how far along that way the skin has to be at least. `way`: the same in the resting frame, for this
/// substep. `give`: where one metre of shortfall moves the point; `firm`: newtons for each metre of it; `loose`: metres one newton of friction holds back; `stay`: where it was, if it did not slip.
#[derive(Clone, Copy)]
struct Bear { k: u32, out: V, way: V, give: V, stay: V, firm: f32, loose: f32, press: f32 }
/// A point of skin where two parts of the body are close: where it is, how it faces without dents, how soft it is, and its number among the live ones.
struct Spot { x: V, n: V, rest: V, soft: f32, live: u32 }
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Link { pull: V, give: V } // pull.w is the neighbour's number, as bits; give.w how firmly the flesh below holds on to it, N/m

/// A shoulder blade under the skin of the back. It turns up and slides round the ribs with the arm, and the skin does not go with it.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Blade { chest: u32, arm: u32, from: u32, to: u32, axis: V, hub: V, size: [f32; 4] } // hub: inner end of its ridge; w: +1 on the left. size: ribs' axis z, their radius there, length of the blade, unused

pub const STEPS: usize = 5;

// What a caller may ask of one piece of skin. Pascals: a tight belt gives 3,000, compression stockings up to 6,000.
const MOST: f32 = 5000.;
const FORTH: f32 = 0.6;  // measured under water: weight takes a breast 26 mm down and 15 back
const PULL: f32 = 1000.; // outward: nothing that lies on skin pulls it harder
const DRAG: f32 = 0.6;   // sideways, as a share of the press: cloth slips on skin beyond that. A little is always allowed, for wind and water
const SOON: f32 = 0.03;  // seconds over which a change comes in
const CALM: f32 = 0.4;   // how much of the way hardening goes to where it should be, each frame
const ODD: u32 = 0b111111000111000; // parts of the body, by number, that look for others in every second frame: arms, and the right leg. The rest in between
const STIFF_KNEE: f32 = 0.05; // m of leg length for one radian of bend: below that a knee is too straight to make up a missing length by bending
const FREE: f32 = 1.;    // m, no part of the body near
const JERK: f32 = 5. * 9.81; // m/s². What bones do beyond this, flesh does not feel. Clips from film hold stops of ten g and more that last one picture
const BLUNT: f32 = 0.02; // seconds a push takes to come through from the bone. The push stays whole, but a tremble at the film's picture rate cancels out
const APART: f32 = 0.045; // m. Skin that lies nearer than this at rest is one fold, and none of `meet`'s business
const NEAR_BY: f32 = 0.03; // m. Skin that comes this close to a board within a frame may touch it
const LIFT: f32 = 0.0012; // m between a board and the skin on it: room for a layer of cloth
const STICK: f32 = 0.45;  // friction of clothed skin on wood
const DRAWN: f32 = 0.7;  // neighbours part by this share of the distance between them and no further. Skin gives easily at first and then hardly at all
const HABIT: f32 = 0.12; // how fast the memory of what neighbours take follows; from 0.4 on, crumpled skin feeds on it

macro_rules! rooms { ($($name:ident: $t:ty = $id:expr;)*) => {
    #[derive(Default)] pub struct Rooms { $($name: Vec<$t>,)* }
    /// Clear space for `count` entries of a table and give its address.
    #[no_mangle] pub extern "C" fn room(id: u32, count: usize) -> *mut u8 { let r = &mut all().r; match id { $($id => { r.$name = vec![unsafe { std::mem::zeroed() }; count]; r.$name.as_mut_ptr() as *mut u8 })* _ => std::ptr::null_mut() } }
    /// Where a table is now, and how many entries it has. `ready` makes some of them itself.
    #[no_mangle] pub extern "C" fn of(id: u32) -> *const u8 { let r = &all().r; match id { $($id => r.$name.as_ptr() as *const u8,)* _ => std::ptr::null() } }
    #[no_mangle] pub extern "C" fn count(id: u32) -> usize { let r = &all().r; match id { $($id => r.$name.len(),)* _ => 0 } }
}}
rooms! {
    knobs: f32 = 0; turn: V = 1; root: V = 2; feet: V = 3; pivot: V = 4; parent: i32 = 5; limb: Limb = 6;
    rest: V = 7; bind_start: u32 = 8; bind_joint: u32 = 9; bind_weight: f32 = 10;
    shape_start: u32 = 11; shape_point: u32 = 12; shape_move: f32 = 13; amount: f32 = 14; driver: Driver = 15; driver_data: f32 = 16;
    flesh: Flesh = 20; quad: [u32; 4] = 21; muscle: V = 22; work: f32 = 23; load: V = 24; push: f32 = 25; grip: f32 = 26; hand: Hand = 27; along: V = 28;
    goal: V = 30; point: V = 31; speed: V = 32; spin: V = 33; normal: V = 34; feel: V = 35; soft: f32 = 36; joint: [V; 2] = 37; place: V = 38; shift: V = 39; report: f32 = 40; carry: V = 41;
    face: V = 42; bends: u32 = 43; stiff: u32 = 44; moves: V = 45; dents: V = 46;
    swell: V = 47;      // what others add on the page's side, one row a point of `bends`, metres in the resting frame: breath
    part: u32 = 48;     // which part of the body each point belongs to, from 1; 0 meets nobody. Parts can press on each other
    blade: Blade = 49; blade_point: u32 = 50; blade_high: f32 = 51; // shoulder blades: which points lie over one, and how much of it shows there, m
    hang: V = 52;       // metres: how far a point may be pulled aside before what holds it is twice as firm; how far it hangs below where it would be without weight; how deep the soft part is. And the share of it that is breast
    held: f32 = 53;     // 0..1, the share of its swing that clothes take away
    bench: V = 54;      // what the body rests on, three rows each: the middle of a board, and 1 if it is there; half its size, and how round its edges are; its turn
    borne: V = 55;      // what those boards bear of each part of the body, two rows a part: the push on it in newtons; where it is, times its size, and its size
}

macro_rules! knobs { ($($name:ident = $id:expr;)*) => { $(const $name: usize = $id;)* } }
knobs! {
    GRAVITY = 0;   // m/s²
    SHAPES = 1;    // 0..1, offline shapes for bent joints
    ROLL = 2;      // 0..1, spread twist along limbs
    LIVE = 3;      // 0..1, lag and wobble
    SWEEPS = 4;    // passes a substep; two, there and back, because a single one can ring
    RATE = 5;      // substeps a second
    SKIN = 6;      // skin stiffness, N/m
    TENSE = 7;     // how much stiffer a muscle gets when it works fully
    KEEP = 8;      // 0..1, volume keeping
    FLOOR = 9;     // height of the ground; below -100 there is none
    COLLAR = 10;   // 0..1, collar bone follows a raised arm
    REACH = 11;    // radius of a fingertip, m
    PLAIN = 12;    // 1 blends matrices instead, for comparison
    SHEAR = 13;    // 0..1, how much a column of flesh holds on to the ones beside it
    MEET = 15;     // 0 or 1, parts of the body press on each other
    LEAST = 14;    // m. Skin that would lag less than this at three times gravity stays with its bone. For slow machines; needs `ready`
    LOUD = 16;     // how strongly flesh feels its bones. 1 is natural, 2 shows everybody what moves
}

/// A breast as one bag. Its skin, each point with its place among the live ones: first its `own`, then the ring round them. The pieces between them, how much each point belongs to it, and an outer ring held at its posed goal.
#[derive(Default)]
struct Bag { skin: Vec<(u32, u32)>, own: usize, quad: Vec<[u32; 4]>, share: Vec<f32>, x: Vec<V>, slope: Vec<V> }
impl Bag {
    /// What it holds with its skin at `x`, and in `slope` how much more for each metre a point moves.
    fn measure(&mut self) -> f32 {
        self.slope.fill(V::ZERO);
        let mut v = 0.;
        for q in &self.quad {
            let [a, b, c, d] = q.map(|e| self.x[e as usize]);
            let (ab, bc, cd) = (a.cross(b), b.cross(c), c.cross(d)); // two triangles, a b c and a c d
            v += a.dot(bc) + a.dot(cd);
            self.slope[q[0] as usize] += bc + cd;
            self.slope[q[1] as usize] += c.cross(a);
            self.slope[q[2] as usize] += ab + d.cross(a);
            self.slope[q[3] as usize] += a.cross(c);
        }
        v / 6.
    }
}

#[derive(Default)]
pub struct All {
    pub r: Rooms,
    live: Vec<u32>, slot: Vec<u32>, before: Vec<V>, begun: bool,
    // One entry a live point, in the resting frame unless it says otherwise.
    u: Vec<V>,          // how far the skin is from its goal
    was: Vec<V>, coast: Vec<V>, force: Vec<V>, lean: Vec<V>, // last substep's u; where it would drift to; newtons; gravity against the resting pose
    hold: Vec<V>,       // mass / h², drag, hold sideways, extra hold up and down
    alone: Vec<V>, held_by: Vec<V>, // where each point would settle in this substep without neighbours, and how far they usually keep it from there
    anchor: Vec<f32>, inv: Vec<[V; 3]>, axes: Vec<[V; 3]>,
    way: Vec<V>,        // the direction in which each piece of flesh resists being drawn out or flattened. At a breast it leans down
    slung: Vec<V>, taut: Vec<[f32; 3]>, // where the skin rests against where it would be without weight; 1 / the length that makes its slings twice as firm, squared, in w. And how firm they are: bare, as the matrix has it, at rest
    here: Vec<V>, rate: Vec<V>, last: Vec<V>, pace: Vec<V>, due: Vec<V>, // world: place, speed, last frame's goal, how fast that went, and what of its pushes is still to be felt
    // Volume: what gathers must rise.
    reach: Vec<f32>,
    own: Vec<V>, swell: Vec<f32>, block: Vec<[V; 2]>,
    start: Vec<u32>, link: Vec<Link>, long: Vec<f32>, calm: Vec<f32>, // how far the two ends of each link may part, squared; how far each point may go before that can happen, squared
    fit: Vec<V>, fit_at: Vec<u32>, fit_start: Vec<u32>,
    pinch: [Vec<(u32, f32, V)>; 2],
    // What others ask, once it is made safe: force and hold on each point, newtons and N/m, and how much of the hold is asked to go in.
    asked: Vec<V>, firm: Vec<[f32; 2]>, pass: Vec<(V, [f32; 2])>, asking: bool,
    // Where parts of the body meet: how far out each point may come before it touches the other part, and what it takes to find out.
    cap: Vec<f32>, step: Vec<[f32; 2]>, meeting: bool, odd: bool, parts: Vec<Vec<u32>>, now: Vec<V>, grid: Vec<u32>, sorted: Vec<u32>, need: Vec<(f32, f32)>,
    bags: Vec<Bag>,
    bears: Vec<Bear>, on: Vec<u32>, // skin on a board, and for each live point its number there from 1, 0 for none
    heaved: Vec<V>, stood: Vec<V>, heaving: Vec<u32>, swells: usize, // on the page's side: how far each point is swollen, and its normal without that
    bent: Vec<[f32; 3]>, // how far each point counts as flattened and as sheared, and how deep last frame's press alone would settle
    // Skin that only ever goes with one bone needs no new normals: `r.bends` are the points that can change shape, `ring` the quads round them.
    ring: Vec<[u32; 4]>, turn: usize,
}
static mut ALL: Option<Box<All>> = None;
pub fn all() -> &'static mut All { unsafe { ALL.get_or_insert_with(Default::default) } }

// ---------------------------------------------------------------- joints

fn set(joint: &mut [V; 2], turn: V, pivot: V, now: V) {
    let t = now - turn.turn(pivot);
    joint[0] = turn;
    joint[1] = t.w(0.).times(turn) * 0.5;
}

/// Bones from the clip's world turns and the place of the hips. Feet, hands and head are where the clip has them, and legs and arms reach them.
#[no_mangle]
pub extern "C" fn pose() {
    let a = all();
    let r = &mut a.r;
    let n = r.parent.len();
    let mut turn = r.turn.clone();
    // Lifting an arm past about thirty degrees takes the collar bone and shoulder blade along, one degree for every two of the arm.
    if r.knobs[COLLAR] > 0. {
        for d in r.driver.iter().filter(|d| d.side != 0.) {
            let collar = r.parent[d.bone as usize] as usize;
            let chest = turn[d.from as usize];
            let set_by_clip = (chest.back().times(turn[collar])).0[3].abs() < 0.9999;
            if set_by_clip { continue }
            let dir = chest.back().times(turn[d.bone as usize]).turn(d.axis);
            // Counted from the resting arm, so that the resting shape stays as it was sculpted.
            let k = r.knobs[COLLAR];
            turn[collar] = chest.times(follow(dir, d.side, k)).times(follow(d.axis, d.side, k).back());
        }
    }
    let mut now = vec![V::ZERO; n];
    let mut longer = vec![V::ZERO; n]; // how far a bone's lower end is from where its length would put it
    for j in 0..n {
        let p = r.parent[j];
        now[j] = if p < 0 { r.root[0].w(0.) } else { let p = p as usize; now[p] + turn[p].turn(r.pivot[j] - r.pivot[p]) };
        if r.feet.len() > 2 && r.feet[2].0[3] as usize == j && j > 0 { now[j] = r.feet[2].w(0.) } // the head: eyes and teeth hang on the clip's own bone
        // A leg: after its foot is placed, turn thigh and shin the little it takes to reach the clip's ankle. An arm the same way: nails hang on the
        // clip's own bones, and a hand that rests somewhere has to stay there.
        for s in [0, 1, 3, 4] {
            let Some(&f) = r.feet.get(s) else { continue };
            if f.0[3] <= 0. || f.0[3] as usize != j { continue }
            let (foot, shin) = (j, r.parent[j] as usize);
            let thigh = r.parent[shin] as usize;
            let (h, goal) = (now[thigh], f.w(0.));
            let (up, low) = (r.pivot[shin] - r.pivot[thigh], r.pivot[foot] - r.pivot[shin]);
            // The knee keeps the bend the clip gives it. What the ankle then lacks is made up by bending, as far as the leg is bent, and the last
            // millimetres by letting thigh and shin grow evenly. Bending alone has no answer near a straight leg: the knee would snap through it.
            let hinge = r.limb.iter().find(|l| l.bone as usize == thigh).map_or(V::at(1., 0., 0.), |l| l.mid_out.w(0.).unit());
            let bent = turn[thigh].back().times(turn[shin]);
            let (shank, to) = (bent.turn(low), turn[thigh].back().turn(goal - h));
            let (line, far) = (up + shank, to.len().max(1e-6));
            let gain = line.dot(hinge.cross(shank)) / line.len(); // m of length for one radian
            let more = about(hinge, ((far - line.len()) * gain / (gain * gain + STIFF_KNEE * STIFF_KNEE)).clamp(-0.5, 0.5));
            let line = up + more.turn(shank);
            let grow = far / line.len();
            turn[thigh] = turn[thigh].times(arc(line.unit(), to * (1. / far))).norm4();
            turn[shin] = turn[thigh].times(more).times(bent).norm4();
            let knee = h + turn[thigh].turn(up) * grow;
            longer[thigh] = turn[thigh].turn(up) * (grow - 1.);
            longer[shin] = turn[shin].turn(low) * (grow - 1.);
            now[shin] = knee;
            now[foot] = goal;
            set(&mut r.joint[thigh], turn[thigh], r.pivot[thigh], h);
            set(&mut r.joint[shin], turn[shin], r.pivot[shin], knee);
        }
        r.place[j] = now[j];
        set(&mut r.joint[j], turn[j], r.pivot[j], now[j]);
    }
    for j in 0..n { r.place[j] = now[j] }
    for l in &r.limb {
        let (b, c, p) = (l.bone as usize, l.child as usize, l.parent as usize);
        let into = roll(turn[p].back().times(turn[b]), l.axis, l.mid_in) * r.knobs[ROLL];
        let out = roll(turn[b].back().times(turn[c]), l.axis, l.mid_out) * r.knobs[ROLL];
        for k in 0..STEPS {
            let t = k as f32 / (STEPS - 1) as f32;
            let f = (t / l.reach[0].max(1e-3)).min(1.);
            let g = ((t - l.reach[1]) / (l.reach[2] - l.reach[1]).max(1e-3)).clamp(0., 1.);
            set(&mut r.joint[l.first as usize + k], turn[b].times(about(l.axis, g * out - (1. - f) * into)), r.pivot[b], now[b] + longer[b] * t);
        }
    }
    // Which offline shapes this pose calls for.
    for d in &r.driver {
        let q = turn[d.from as usize].back().times(turn[d.bone as usize]);
        let dir = q.turn(d.axis);
        let me = dir.w(d.roll * roll(q, d.axis, d.middle));
        let m = d.count as usize;
        let x = &r.driver_data[d.data as usize..];
        let mut near = [0f32; 33];
        for i in 0..m { let e = me - V([x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]]); near[i] = (e.dot4(e) + d.round * d.round).sqrt() }
        near[m] = 1.;
        let b = &x[4 * m..];
        for k in 1..m {
            let w: f32 = (0..=m).map(|i| b[k * (m + 1) + i] * near[i]).sum();
            r.amount[d.shape as usize + k - 1] = w.clamp(-0.35, 1.25) * r.knobs[SHAPES];
        }
    }
}
/// Turn of the collar bone for an arm that points this way, seen from the chest.
fn follow(dir: V, side: f32, k: f32) -> V {
    let rise = dir.0[1].clamp(-1., 1.).asin() + std::f32::consts::FRAC_PI_2; // 0 hanging, half a turn straight up
    let up = 0.5 * smooth((rise - 0.5) / 2.1) * k;
    let fore = dir.0[2] * 0.22 * smooth((rise - 0.3) / 1.0) * k;
    about(V::at(0., 0., 1.), up * side).times(about(V::at(0., 1., 0.), -fore * side))
}
fn smooth(t: f32) -> f32 { let t = t.clamp(0., 1.); t * t * (3. - 2. * t) }

// ---------------------------------------------------------------- where a slow body would be

#[no_mangle]
pub extern "C" fn goal() {
    let a = all();
    let r = &mut a.r;
    let n = r.rest.len();
    r.shift.fill(V::ZERO);
    for s in 0..r.amount.len() {
        let w = r.amount[s];
        if w.abs() < 1e-3 { continue }
        let (from, to) = (r.shape_start[s] as usize, r.shape_start[s + 1] as usize);
        for (p, d) in r.shape_point[from..to].iter().zip(r.shape_move[3 * from..3 * to].chunks_exact(3)) {
            let o = &mut r.shift[*p as usize].0;
            o[0] += w * d[0]; o[1] += w * d[1]; o[2] += w * d[2];
        }
    }
    if r.knobs[PLAIN] > 0.5 {
        for i in 0..n {
            let mut m = V::ZERO;
            for k in r.bind_start[i] as usize..r.bind_start[i + 1] as usize { let [q, d] = r.joint[r.bind_joint[k] as usize]; m += (q.turn(r.rest[i] + r.shift[i]) + d.times(q.back()) * 2.) * r.bind_weight[k] }
            r.spin[i] = blend(r, i).0;
            r.goal[i] = m.w(0.);
        }
        return
    }
    for i in 0..n {
        let (q, t) = blend(r, i);
        r.spin[i] = q;
        r.goal[i] = (q.turn(r.rest[i] + r.shift[i]) + t).w(0.);
    }
    if r.knobs[SHAPES] > 0. { blades(r) }
}
/// Adds what the shoulder blades push out now that they do not push out at rest. The resting back stays as it was sculpted.
fn blades(r: &mut Rooms) {
    for b in 0..r.blade.len() {
        let l = r.blade[b];
        let (c, side) = (l.chest as usize, l.hub.0[3]);
        let back = r.turn[c].back();
        let dir = back.times(r.turn[l.arm as usize]).turn(l.axis);
        // Above thirty degrees or so it turns up one degree for every two of the arm; reaching forward takes it round the ribs, pulling back brings it in.
        let rise = |d: V| d.0[1].clamp(-1., 1.).asin() + std::f32::consts::FRAC_PI_2;
        let up = (rise(dir) - rise(l.axis).max(0.45)).max(0.);
        let turn = 1.0 * smooth(up / 2.5);
        let fore = (dir.0[2] - l.axis.0[2]).clamp(-1., 1.);
        let round = if fore > 0. { 0.035 * fore } else { 0.03 * fore } * (l.size[2] / 0.15);
        let shows = smooth(up / 0.9).max(smooth(fore.abs() / 0.55 - 0.15)) * r.knobs[SHAPES];
        if shows < 1e-3 { continue }
        let (sin, cos) = turn.sin_cos();
        for k in l.from as usize..l.to as usize {
            let i = r.blade_point[k] as usize;
            // Where on the ribs this skin lies now, along them and up, from the inner end of the blade's ridge.
            let on = |p: V| [(p.0[0] * side).atan2(l.size[0] - p.0[2]) * l.size[1], p.0[1] - l.hub.0[1]];
            let hub = on(l.hub)[0];
            let seen = back.turn(r.goal[i] - r.place[c]) + r.pivot[c];
            let [u, v] = on(seen);
            let (u, v) = (u - hub - round, v - 0.012 * smooth(up / 2.));
            let was = on(r.rest[i]);
            let high = plate(u * cos + v * sin, v * cos - u * sin, l.size[2]) - 0.35 * plate(was[0] - hub, was[1], l.size[2]);
            let d = r.face[i] * (high * shows * r.blade_high[k]);
            r.shift[i] += d;
            r.goal[i] += r.spin[i].turn(d);
        }
    }
}
/// How far the blade lifts what lies over it: a plate that thins outward under the muscle, its inner edge, its ridge and its lower tip.
fn plate(u: f32, v: f32, long: f32) -> f32 {
    let k = long / 0.15;
    let (u, v) = (u / k, v / k);
    let edge = |x: f32| 1. / (1. + (-x / 0.0055).exp());
    let within = edge(u) * edge(v + 0.112 - 0.25 * u.max(0.)) * edge(0.034 - v);
    let bell = |x: f32, w: f32| (-(x / w) * (x / w)).exp();
    let across = (v - 0.42 * u) / 1.085; // the ridge climbs outward to the shoulder
    let ridge = bell(across, 0.013) * edge(u) * edge(0.095 - u) * 0.45;
    let tip = bell(u - 0.012, 0.020) * bell(v + 0.100, 0.022) * 0.45;
    within * (0.35 + 0.65 * bell(u, 0.055)) * 0.75 + ridge + tip
}
/// How this point's bones turn and move it together: dual quaternions, so that flesh keeps its thickness round a twist.
#[inline(always)]
fn blend(r: &Rooms, i: usize) -> (V, V) {
    // Written by `room` from tables whose numbers were made together.
    unsafe {
        let (from, to) = (*r.bind_start.get_unchecked(i) as usize, *r.bind_start.get_unchecked(i + 1) as usize);
        let joint = |k: usize| *r.joint.get_unchecked(*r.bind_joint.get_unchecked(k) as usize);
        let lead = joint(from);
        if to - from == 1 { return (lead[0], lead[1].times(lead[0].back()) * 2.) }
        let w = *r.bind_weight.get_unchecked(from);
        let (mut q, mut d) = (lead[0] * w, lead[1] * w);
        for k in from + 1..to {
            let [jq, jd] = joint(k);
            let (a, b) = wide::along(jq, jd, *r.bind_weight.get_unchecked(k), lead[0]);
            q += a;
            d += b;
        }
        let l = 1. / q.dot4(q).max(1e-24);
        (q * l.sqrt(), d.times(q.back()) * (2. * l))
    }
}

// ---------------------------------------------------------------- lag, wobble and touch

/// Everything that depends only on the resting body.
#[no_mangle]
pub extern "C" fn ready() {
    let a = all();
    let r = &mut a.r;
    let n = r.rest.len();
    for (v, c) in [(&mut r.goal, n), (&mut r.point, n), (&mut r.speed, n), (&mut r.spin, n), (&mut r.normal, n), (&mut r.feel, n), (&mut r.shift, n), (&mut r.load, n), (&mut r.carry, n), (&mut r.place, r.parent.len())] { if v.len() != c { *v = vec![V::ZERO; c] } }
    for v in [&mut r.push, &mut r.grip, &mut r.soft] { if v.len() != n { *v = vec![0.; n] } }
    let shapes = r.shape_start.len().max(1) - 1;
    if r.amount.len() != shapes { r.amount = vec![0.; shapes] }
    let joints = r.parent.len() + STEPS * r.limb.len();
    if r.joint.len() != joints { r.joint = vec![[V::ZERO; 2]; joints] }
    if r.feet.len() < 2 { r.feet = vec![V::ZERO; 3] }
    if r.hand.len() != 2 { r.hand = vec![Hand { point: V::ZERO, push: V::ZERO, grab: V::ZERO }; 2] }
    if r.report.len() != 8 { r.report = vec![0.; 8] }
    if r.part.len() != n { r.part = vec![0; n] }
    if r.held.len() != n { r.held = vec![0.; n] }
    if r.hang.len() != n { r.hang = vec![V::ZERO; n] }
    for (h, f) in r.hang.iter_mut().zip(&r.flesh) { if h.0[0] <= 0. { h.0[0] = (0.4 * f.thick).max(0.002) } } // files from before the flesh hung
    r.face = vec![V::ZERO; n];
    r.feel.fill(V([1., 1., 0., 0.]));
    normals(&r.rest, &r.quad, &mut r.face);
    let least = r.knobs.get(LEAST).copied().unwrap_or(0.) / (3. * 9.81);
    a.live = (0..n as u32).filter(|&i| r.flesh.get(i as usize).map_or(false, |f| f.live > 0. && f.mass / (f.area * slide(f, 0., 0.)) > least)).collect();
    a.slot = vec![u32::MAX; n];
    for (k, &i) in a.live.iter().enumerate() { a.slot[i as usize] = k as u32 }
    a.before = vec![V::ZERO; n];
    a.begun = false;
    let mut soft: Vec<bool> = (0..n).map(|i| a.slot[i] != u32::MAX || r.bind_start.get(i + 1).map_or(true, |e| e - r.bind_start[i] > 1)).collect();
    for &p in &r.shape_point { soft[p as usize] = true }
    a.ring = r.quad.iter().filter(|q| q.iter().any(|&i| soft[i as usize])).copied().collect();
    // The outermost ring keeps its own normal, because not all of its quads are counted.
    r.bends = (0..n as u32).filter(|&i| soft[i as usize]).collect();
    r.stiff = (0..n as u32).filter(|&i| !soft[i as usize]).collect();
    r.moves = vec![V::ZERO; r.bends.len()];
    r.dents = vec![V([0., 0., 0., 1.]); r.bends.len()];
    if a.live.is_empty() { return }
    // Neighbours across every quad: its sides carry the skin's pull, its diagonals only help to read the stretch.
    let mut near: Vec<Vec<(u32, f32)>> = vec![vec![]; n];
    for q in &r.quad {
        let x: Vec<V> = q.iter().map(|&i| r.rest[i as usize]).collect();
        let area = 0.5 * (x[2] - x[0]).cross(x[3] - x[1]).len();
        for (i, j, share) in [(0, 1, 0.5f32), (1, 2, 0.5), (2, 3, 0.5), (3, 0, 0.5), (0, 2, 0.), (1, 3, 0.)] {
            for (p, s) in [(q[i], q[j]), (q[j], q[i])] {
                match near[p as usize].iter_mut().find(|e| e.0 == s) { Some(e) => e.1 += share * area, None => near[p as usize].push((s, share * area)) }
            }
        }
    }
    let m = a.live.len();
    // The slope of a field over the tangent plane, by weighted least squares; its trace is how much the skin gathers.
    let mut slope: Vec<Vec<V>> = Vec::with_capacity(m); // for each live point: one row a neighbour, then its own
    a.fit.clear(); a.fit_at.clear(); a.fit_start = vec![0];
    for &i in &a.live {
        let i = i as usize;
        let nrm = r.face[i];
        let guide = r.along.get(i).copied().unwrap_or(V::at(0., 1., 0.));
        let mut t = guide - nrm * guide.dot(nrm);
        if t.len() < 0.2 { let g = V::at(0., 0., 1.); t = g - nrm * g.dot(nrm); if t.len() < 0.2 { let g = V::at(1., 0., 0.); t = g - nrm * g.dot(nrm) } }
        let t = t.unit();
        let b = nrm.cross(t);
        let (mut g, mut h) = ([0f32; 3], [[0f64; 3]; 3]);
        let mut rows = vec![];
        for &(j, share) in &near[i] {
            let d = r.rest[j as usize] - r.rest[i];
            let (x, y) = (d.dot(t), d.dot(b));
            let w = if share > 0. { 1. / d.dot(d).max(1e-9) } else { 0. };
            g[0] += w * x * x; g[1] += w * x * y; g[2] += w * y * y;
            rows.push((x, y, w));
            // Stretch: squared lengths of the ring against a symmetric 2 by 2 metric.
            let c = bearing(x, y);
            for p in 0..3 { for q in 0..3 { h[p][q] += c[p] * c[q] } }
        }
        let det = (g[0] * g[2] - g[1] * g[1]).max(1e-9);
        let (ia, ib, ic) = (g[2] / det, -g[1] / det, g[0] / det);
        let mut own = V::ZERO;
        let mut out = vec![];
        for &(x, y, w) in &rows { let c = t * (w * (ia * x + ib * y)) + b * (w * (ib * x + ic * y)); out.push(c); own -= c }
        out.push(own);
        slope.push(out);
        for p in 0..3 { h[p][p] += 1e-3 }
        let inv = inverse3(h);
        for (&(j, _), &(x, y, _)) in near[i].iter().zip(&rows) {
            let l = (r.rest[j as usize] - r.rest[i]).len().max(1e-6);
            let c = bearing(x, y);
            let k: Vec<f32> = (0..3).map(|p| (0..3).map(|q| inv[p][q] * c[q]).sum::<f64>() as f32).collect();
            a.fit.push(V([k[0], k[1], k[2], 1. / (l * l)]));
            a.fit_at.push(j);
        }
        a.fit_start.push(a.fit.len() as u32);
    }
    // Flesh is hard to draw out or flatten along its own depth, and easy to move aside. Its depth runs straight in from the skin, as that would lie
    // without its small folds. A breast has one direction for all of it, or its sides would hold it fast.
    let mut out: Vec<V> = a.live.iter().map(|&i| r.face[i as usize]).collect();
    for _ in 0..12 {
        let last = out.clone();
        for k in 0..m { for &(j, _) in &near[a.live[k] as usize] { let s = a.slot[j as usize]; if s != u32::MAX { out[k] += last[s as usize] } } out[k] = out[k].unit() }
    }
    let mut middle = [V::ZERO; 2];
    for &i in &a.live { let i = i as usize; middle[(r.rest[i].0[0] < 0.) as usize] += r.face[i] * r.hang[i].0[3] }
    for k in 0..m { let i = a.live[k] as usize; let s = r.hang[i].0[3]; if s > 0. { out[k] = (out[k] * (1. - s) + middle[(r.rest[i].0[0] < 0.) as usize].unit() * s).unit() } }
    // Without weight a breast sits higher and further forward: what rises by one comes out by `FORTH`.
    a.way = a.live.iter().zip(&out).map(|(&i, &n)| {
        let up = V::at(0., 1., 0.) - n * n.0[1];
        n - up * (FORTH * r.hang[i as usize].0[3])
    }).collect();
    // Volume: skin that gathers must lift, skin that sinks must spread. swell = lift / thickness + gathering, times the root of its stiffness.
    a.own = vec![V::ZERO; m];
    let keep = r.knobs[KEEP].max(0.);
    let root: Vec<f32> = a.live.iter().map(|&i| { let f = r.flesh[i as usize]; (keep * f.bulk * f.area * f.thick.max(0.004)).sqrt() }).collect();
    for k in 0..m {
        let i = a.live[k] as usize;
        a.own[k] = (*slope[k].last().unwrap() + a.way[k] * (1. / r.flesh[i].thick.max(0.004))) * root[k];
    }
    a.bags = [1f32, -1.].iter().map(|side| {
        let mine = |i: usize| r.hang[i].0[3] > 0.02 && r.rest[i].0[0] * side > 0. && a.slot[i] != u32::MAX;
        let mut b = Bag { skin: a.live.iter().filter(|&&i| mine(i as usize)).map(|&i| (i, a.slot[i as usize])).collect(), ..Default::default() };
        b.own = b.skin.len();
        let mut at: std::collections::HashMap<u32, u32> = b.skin.iter().enumerate().map(|(e, s)| (s.0, e as u32)).collect();
        for q in r.quad.iter().filter(|q| q.iter().any(|&i| mine(i as usize))) {
            b.quad.push(q.map(|i| *at.entry(i).or_insert_with(|| { b.skin.push((i, a.slot[i as usize])); b.skin.len() as u32 - 1 })));
        }
        b.share = b.skin.iter().map(|s| r.hang[s.0 as usize].0[3]).collect();
        b.x = vec![V::ZERO; b.skin.len()];
        b.slope = vec![V::ZERO; b.skin.len()];
        b
    }).filter(|b| b.own > 0).collect();
    a.start = vec![0]; a.link.clear(); a.long.clear();
    a.block = Vec::with_capacity(m);
    // Skin over a breast is slack to begin with, and lets it go.
    let skin = |i: usize| r.knobs[SKIN].max(0.) * (1. - 0.75 * r.hang[i].0[3]);
    // Movement fades towards the bone, so a column holds its neighbours with a third of its depth times its shear stiffness. Below about
    // four centimetres a small press is not felt any more, and a deeper layer adds nothing.
    let shear = r.knobs[SHEAR].max(0.);
    let beside = |i: usize| { let f = r.flesh[i]; let h = f.thick / (1. + (f.thick / 0.045) * (f.thick / 0.045)).sqrt(); shear * h * f.thick / (3. * (f.fat + f.muscle).max(1e-7)) };
    for k in 0..m {
        let i = a.live[k] as usize;
        let (mut d, mut sum) = ([[0f32; 3]; 3], 0.);
        let mut add = |v: V| for p in 0..3 { for s in 0..3 { d[p][s] += v.0[p] * v.0[s] } };
        add(a.own[k]);
        for &(j, area) in near[i].iter().filter(|e| e.1 > 0.) {
            let e = r.rest[j as usize] - r.rest[i];
            let s = a.slot[j as usize];
            let pull = e.unit() * (0.5 * (skin(i) + skin(j as usize)) * area / e.dot(e).max(1e-9)).sqrt();
            let give = if s == u32::MAX { V::ZERO } else { near[j as usize].iter().position(|e| e.0 == i as u32).map_or(V::ZERO, |p| slope[s as usize][p] * root[s as usize]) };
            add(pull); add(give);
            let tie = if s == u32::MAX { beside(i) } else { 0.5 * (beside(i) + beside(j as usize)) } * area / e.dot(e).max(1e-9);
            sum += tie;
            a.link.push(Link { pull: pull.w(f32::from_bits(s.min(m as u32))), give: give.w(tie) });
            a.long.push(DRAWN * DRAWN * e.dot(e));
        }
        a.block.push([V([d[0][0] + sum, d[0][1], d[0][2], d[1][1] + sum]), V([d[1][2], d[2][2] + sum, 0., 0.])]);
        a.start.push(a.link.len() as u32);
    }
    for v in [&mut a.was, &mut a.coast, &mut a.force, &mut a.lean, &mut a.hold, &mut a.alone, &mut a.held_by, &mut a.here, &mut a.rate, &mut a.last, &mut a.pace, &mut a.due] { *v = vec![V::ZERO; m] }
    a.u = vec![V::ZERO; m + 1]; // one more, always still, stands for every neighbour that does not move
    a.swell = vec![0.; m + 1];
    a.anchor = vec![0.; m];
    a.calm = a.start.windows(2).map(|w| 0.25 * a.long[w[0] as usize..w[1] as usize].iter().fold(1e9f32, |l, &x| l.min(x))).collect();
    a.slung = a.live.iter().map(|&i| {
        let (h, n) = (r.hang[i as usize].0, r.face[i as usize]);
        let d = V::at(0., -h[1].max(0.), 0.);
        (d - n * d.dot(n)).w(1. / (h[0] * h[0]).max(1e-8))
    }).collect();
    a.taut = vec![[0.; 3]; m];
    a.asked = vec![V::ZERO; m];
    a.firm = vec![[0.; 2]; m];
    a.pass = vec![(V::ZERO, [0.; 2]); m + 1];
    a.asking = false;
    a.bent = vec![[0.; 3]; m];
    a.cap = vec![FREE; m];
    a.on = vec![0; m];
    a.bears = Vec::with_capacity(m);
    a.step = vec![[0.6, 0.]; m];
    a.meeting = false;
    a.parts = vec![vec![]; r.part.iter().max().map_or(0, |&p| p as usize + 1)];
    for i in 0..n { if r.part[i] > 0 { a.parts[r.part[i] as usize].push(i as u32) } }
    a.reach = a.live.iter().map(|&i| 0.004 + 0.85 * r.flesh[i as usize].thick.max(r.hang[i as usize].0[2])).collect();
    a.inv = vec![[V::ZERO; 3]; m];
    a.axes = vec![[V::ZERO; 3]; m];
    for i in 0..n {
        let f = r.flesh[i];
        r.soft[i] = if f.area > 0. { 1. / lift(&f, 0.) } else { 0. };
    }
}

/// How a small step in this direction weighs the three numbers of a symmetric 2 by 2 metric.
fn bearing(x: f32, y: f32) -> [f64; 3] { let l = (x * x + y * y).sqrt().max(1e-9); let (c, s) = ((x / l) as f64, (y / l) as f64); [c * c, 2. * c * s, s * s] }

fn inverse3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |a: usize, b: usize, c: usize, d: usize| m[a][b] * m[c][d] - m[a][d] * m[c][b];
    let k = [[c(1, 1, 2, 2), -c(0, 1, 2, 2), c(0, 1, 1, 2)], [-c(1, 0, 2, 2), c(0, 0, 2, 2), -c(0, 0, 1, 2)], [c(1, 0, 2, 1), -c(0, 0, 2, 1), c(0, 0, 1, 1)]];
    let d = m[0][0] * k[0][0] + m[0][1] * k[1][0] + m[0][2] * k[2][0];
    let mut o = [[0.; 3]; 3];
    for i in 0..3 { for j in 0..3 { o[i][j] = k[i][j] / d } }
    o
}

/// Sideways stiffness of a column of fat over muscle, Pa/m. Working muscle is stiffer.
#[inline(always)] fn slide(f: &Flesh, work: f32, tense: f32) -> f32 { 1. / (f.fat + f.muscle / (1. + tense * work)).max(1e-7) }
/// Stiffness against a press about five centimetres wide. A layer that is thin beside the press has nowhere to go: skin on bone is hard.
#[inline(always)] fn lift(f: &Flesh, work: f32) -> f32 { let h = f.thick.max(0.002); let q = 0.024 / h; 3. * slide(f, work, 5.) * (1. + 0.5 * q * q) }

/// How far a point can sink: flesh that is flattened to four tenths gives no more.
#[inline(always)] fn give(f: &Flesh) -> f32 { (0.62 * f.thick).max(0.001) }

fn normals(x: &[V], quad: &[[u32; 4]], out: &mut [V]) {
    out.fill(V::ZERO);
    for q in quad {
        let c = (x[q[2] as usize] - x[q[0] as usize]).cross(x[q[3] as usize] - x[q[1] as usize]);
        for &i in q { out[i as usize] += c }
    }
    for n in out.iter_mut() { *n = n.w(0.).unit() }
}

/// Take and give back this much memory, so that later work never has to grow it. Growing moves every table the page is looking at.
#[no_mangle]
pub extern "C" fn spare(bytes: usize) -> usize { let v: Vec<u8> = vec![1; bytes]; v[bytes / 2] as usize }

/// Start again with no lag, at the present goal.
#[no_mangle]
pub extern "C" fn rest() { all().begun = false }

#[no_mangle]
pub extern "C" fn live(dt: f32) {
    let a = all();
    let m = a.live.len();
    let on = a.r.knobs[LIVE] > 0. && m > 0;
    if !(dt > 1e-4) && a.begun { // two pictures of one moment: nothing has had time to swing, so the lag moves along with its bones
        for i in 0..a.r.goal.len() { a.r.point[i] = a.r.goal[i]; a.r.speed[i] = V::ZERO }
        for k in 0..m {
            let g = a.r.goal[a.live[k] as usize];
            if on { a.here[k] += g - a.last[k]; a.r.point[a.live[k] as usize] = a.here[k].w(0.); a.r.speed[a.live[k] as usize] = a.rate[k].w(0.) } else { a.here[k] = g }
            a.last[k] = g;
        }
        a.before.copy_from_slice(&a.r.goal);
        return a.sane()
    }
    let dt = dt.max(1e-4);
    if a.begun && m > 0 { // a jump cut is not a movement
        let i = a.live[m / 2] as usize;
        if (a.r.goal[i] - a.before[i]).len() > 0.4 { a.begun = false }
    }
    let begun = a.begun;
    for i in 0..a.r.goal.len() {
        a.r.speed[i] = if begun { (a.r.goal[i] - a.before[i]) * (1. / dt) } else { V::ZERO };
        a.r.point[i] = a.r.goal[i];
    }
    if !begun || !on {
        for k in 0..m { a.last[k] = a.r.goal[a.live[k] as usize]; a.here[k] = a.last[k]; a.rate[k] = V::ZERO; a.pace[k] = V::ZERO; a.due[k] = V::ZERO; a.u[k] = V::ZERO; a.held_by[k] = V::ZERO }
    } else {
        let (most, now, loud) = (JERK * dt, 1. - (-dt / BLUNT).exp(), a.r.knobs[LOUD]);
        for k in 0..m {
            let i = a.live[k] as usize;
            let pace = a.r.speed[i];
            let d = pace - a.pace[k];
            a.pace[k] = pace;
            let far = d.dot(d);
            let push = if far > most * most { d * (most / far.sqrt()) } else { d };
            let due = a.due[k] + push;
            let felt = due * now;
            a.due[k] = due - felt;
            a.rate[k] += d - felt * loud; // for the rest it is carried along, as if it were bone
        }
    }
    a.before.copy_from_slice(&a.r.goal);
    a.begun = true;
    if !on { return }

    let steps = ((dt * a.r.knobs[RATE]).round() as usize).clamp(1, 10);
    let h = dt / steps as f32;
    a.meet();
    a.brace(h, dt);
    a.rest();
    let floor = a.r.knobs[FLOOR];
    for s in 0..steps {
        let t = (s + 1) as f32 / steps as f32;
        // Where each point would coast to, in the resting frame, and a first answer: its own balance and, where something presses, less what its
        // neighbours usually take. Two sweeps from there are enough for a held press as well as for movement.
        for k in 0..m {
            let g = a.last[k] + (a.r.goal[a.live[k] as usize] - a.last[k]) * t;
            let mut p = a.here[k] + a.rate[k] * h;
            if p.0[1] < floor { p.0[1] = floor }
            let d = p - g;
            let [x, y, z] = a.axes[k];
            let to = V::at(d.dot(x), d.dot(y), d.dot(z)) + a.lean[k] * (h * h);
            let c = a.hold[k].0;
            // Slings tighten the further they are pulled from where the flesh would be without weight, so it rises easily and goes down against
            // a growing hold. The matrix has them as firm as they were when the frame began. What they have become since is put into where the
            // point would coast to, so that alone it lands exactly where slings of that firmness would let it: no jolt can overshoot.
            let (n, slung, [bare, had, rest]) = (a.r.face[a.live[k] as usize], a.slung[k], a.taut[k]);
            let side = |v: V| v - n * v.dot(n);
            let w = (side(a.u[k]) + slung).w(0.);
            let now = bare * (1. + w.dot(w) * slung.0[3]);
            let all = side(to * c[0] + a.u[k] * c[1] + a.force[k]);
            let more = now - had;
            let to = to - (all * (more / (c[0] + c[1] + c[2] + more)) + slung.w(0.) * ((now - rest) * (c[0] + c[1] + c[2]) / (c[0] + c[1] + c[2] + more))) * (1. / c[0]);
            a.coast[k] = to;
            a.was[k] = a.u[k];
            a.alone[k] = (to * c[0] + a.was[k] * c[1] + a.force[k]) * (1. / (c[0] + c[1] + c[2]));
            a.u[k] = a.alone[k] + a.held_by[k];
        }
        for b in &mut a.bears {
            let k = b.k as usize;
            let g = a.last[k] + (a.r.goal[a.live[k] as usize] - a.last[k]) * t;
            let ([x, y, z], d) = (a.axes[k], a.here[k] - g);
            b.way = b.way.w(b.out.0[3] - b.out.dot(g));
            b.stay = V::at(d.dot(x), d.dot(y), d.dot(z));
            let short = b.way.0[3] - a.u[k].dot(b.way);
            if short > 0. { a.u[k] += b.give * short }
        }
        a.swell.fill(0.);
        for k in 0..m {
            let u = a.u[k];
            a.swell[k] += a.own[k].dot(u);
            for e in &a.link[a.start[k] as usize..a.start[k + 1] as usize] { unsafe { *a.swell.get_unchecked_mut(e.pull.0[3].to_bits() as usize) += e.give.dot(u) } }
        }
        for w in 0..a.r.knobs[SWEEPS].max(1.) as usize {
            if w % 2 == 0 { for k in 0..m { a.relax(k) } } else { for k in (0..m).rev() { a.relax(k) } }
        }
        a.fill(t);
        a.draw();
        for k in 0..m {
            let g = a.last[k] + (a.r.goal[a.live[k] as usize] - a.last[k]) * t;
            // Flesh cannot leave its bone: however hard it is thrown, it stops at about its own thickness.
            let (far, most) = (a.u[k].dot(a.u[k]), a.reach[k]);
            if far > most * most { a.u[k] = a.u[k] * (most / far.sqrt()) }
            let miss = a.u[k] - a.alone[k] - a.held_by[k];
            a.held_by[k] = if a.force[k] == V::ZERO { a.held_by[k] * 0.7 } else { a.held_by[k] + miss * HABIT };
            let ([x, y, z], u) = (a.axes[k], a.u[k].0);
            let mut p = g + x * u[0] + y * u[1] + z * u[2];
            if p.0[1] < floor { p.0[1] = floor }
            a.rate[k] = (p - a.here[k]) * (1. / h);
            a.here[k] = p;
        }
    }
    for k in 0..m {
        let i = a.live[k] as usize;
        a.r.point[i] = a.here[k].w(0.);
        a.r.speed[i] = a.rate[k].w(0.);
        a.last[k] = a.r.goal[i];
    }
    a.weigh();
    a.sane()
}

impl All {
    /// What is not a number, from a bone or a hand, spreads to everything it meets and never leaves by itself. Then start again from the bones.
    fn sane(&mut self) {
        if self.here.iter().chain(&self.asked).chain(&self.held_by).fold(0f32, |s, v| s + v.0[0] + v.0[1] + v.0[2]).is_finite() && self.firm.iter().fold(0f32, |s, f| s + f[0] + f[1]).is_finite() { return }
        self.begun = false;
        self.asked.fill(V::ZERO);
        self.firm.fill([0.; 2]);
        self.cap.fill(FREE);
        for h in &mut self.pinch { h.clear() }
        for n in &mut self.r.normal { *n = V::ZERO }
    }

    /// Stiffness, damping, load and the small matrix that answers for each point this frame.
    fn brace(&mut self, h: f32, dt: f32) {
        let (tense, down) = (self.r.knobs[TENSE], V::at(0., -self.r.knobs[GRAVITY], 0.));
        self.force.fill(V::ZERO);
        self.anchor.fill(0.);
        self.touch(h);
        let pressed = self.take(dt);
        let touched = self.r.hand.iter().any(|h| h.point.0[3] > 0.);
        let down = down.0[1];
        for k in 0..self.live.len() {
            let i = self.live[k] as usize;
            let f = self.r.flesh[i];
            let mus = self.r.muscle.get(i).copied().unwrap_or(V::ZERO).0;
            let work = if self.r.work.is_empty() { 0. } else { (mus[1] * self.r.work[mus[0] as usize] + mus[3] * self.r.work[mus[2] as usize]).min(1.) };
            let (n, u) = (self.r.face[i], self.u[k]);
            let up = u.dot(n);
            // Flesh hardens as it is sheared or flattened, so nothing can be pushed through the bone. The hardening follows the point only part
            // of the way each frame: a point that is hard because it was deep, comes up, turns soft and sinks again would flutter for ever.
            let [mut sink, mut side, last] = self.bent[k];
            let room = give(&f);
            let slung = self.slung[k];
            let w = (u - n * up + slung).w(0.);
            let (far, low) = (w.dot(w) * slung.0[3], slung.dot(slung) * slung.0[3]);
            side += CALM * (far - side);
            sink += CALM * ((-up / room).clamp(0., 0.93) - sink);
            // `ks` is how firm the flesh is as it rests, for a small move up or down.
            let ks = slide(&f, work, tense) * f.area;
            let bare = ks / (1. + 3. * low);
            let own = bare * (1. + side);
            self.taut[k] = [bare, own, bare * (1. + low)];
            // Cloth that takes away half of the swing is as firm as the flesh itself.
            let held = self.r.held[i];
            let tied = if held > 0. { let h = held.min(0.97); ks * h / (1. - h) } else { 0. };
            let kt = own + tied;
            let kn = lift(&f, work) * f.area;
            let ks = ks + tied;
            let damp = f.damp + (0.8 - f.damp).max(0.) * work;
            // The time step damps by itself; only what is missing is added.
            let ct = 2. * ((ks * f.mass).sqrt() * damp - 0.5 * h * ks).max(0.) / h;
            let [grip, ask] = self.firm[k];
            let axes = self.r.spin[i].axes();
            let mut soon = 0.;
            if pressed || touched {
                let l = self.asked[k];
                self.force[k] += V::at(l.dot(axes[0]), l.dot(axes[1]), l.dot(axes[2])) - n * ask;
                // How deep this press would settle by itself, from the law F = k s room / (1 - s)², so that a sudden one does not overshoot.
                let press = -self.force[k].dot(n) - ask;
                if press > 0. { let b = 2. * press + kn * room; soon = (b - (b * b - 4. * press * press).max(0.).sqrt()) / (2. * press) }
            }
            sink = (sink + (soon - last).max(0.)).min(0.93);
            self.bent[k] = [sink, side, soon];
            let kn = kn / ((1. - sink) * (1. - sink)) + tied;
            let across = kn - kt + grip;
            let base = f.mass / (h * h) + ct + kt + self.anchor[k];
            self.hold[k] = V([f.mass / (h * h), ct, kt + self.anchor[k], across]);
            let ([b, e], n) = (self.block[k], self.way[k]);
            let g = n * across;
            let (xx, xy, xz) = (b.0[0] + base + g.0[0] * n.0[0], b.0[1] + g.0[0] * n.0[1], b.0[2] + g.0[0] * n.0[2]);
            let (yy, yz, zz) = (b.0[3] + base + g.0[1] * n.0[1], e.0[0] + g.0[1] * n.0[2], e.0[1] + base + g.0[2] * n.0[2]);
            let (c00, c01, c02) = (yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy);
            let det = 1. / (xx * c00 + xy * c01 + xz * c02);
            let (c11, c12, c22) = (xx * zz - xz * xz, xy * xz - xx * yz, xx * yy - xy * xy);
            self.inv[k] = [V::at(c00, c01, c02) * det, V::at(c01, c11, c12) * det, V::at(c02, c12, c22) * det];
            self.axes[k] = axes;
            self.lean[k] = V::at(down * axes[0].0[1], down * axes[1].0[1] - down, down * axes[2].0[1]); // the resting shape already hangs as it stands
        }
    }

    /// Flesh can be moved but not squeezed together. A breast goes so far that its neighbours alone don't see to that: half of it went missing at the bottom of a hop. So what sinks in at one place comes out
    /// at another: one pressure for all of it, as high as it takes to hold what it held at rest, and every point gives way to it as far as it is soft.
    fn fill(&mut self, time: f32) {
        if self.r.knobs[KEEP] <= 0. { return }
        for b in &mut self.bags {
            // The ring is the boundary between the moving tissue and
            // the rest of the posed thorax. Use the same ring for both
            // surfaces. Then their difference is a closed volume, even
            // if the boundary or the individual bone frames move.
            let origin = self.r.goal[b.skin[0].0 as usize];
            for (p, &(i, k)) in b.x.iter_mut().zip(&b.skin) {
                let goal = self.r.goal[i as usize];
                let start = if k == u32::MAX { goal } else { self.last[k as usize] };
                *p = (start + (goal - start) * time - origin).w(0.);
            }
            let target = b.measure();
            for e in 0..b.own {
                let k = b.skin[e].1 as usize;
                let ([x, y, z], u) = (self.axes[k], self.u[k].0);
                b.x[e] += x * u[0] + y * u[1] + z * u[2];
            }
            let more = b.measure() - target;
            let mut sum = 0f32;
            for e in 0..b.own {
                let k = b.skin[e].1 as usize;
                // The gradient is in the posed frame, the inverse
                // stiffness and the unknown displacements are local.
                let ([a, b1, c], gradient) = (self.axes[k], b.slope[e] * (1. / 6.));
                let f = V::at(a.dot(gradient), b1.dot(gradient), c.dot(gradient));
                let [x, y, z] = self.inv[k];
                let d = V::at(x.dot(f), y.dot(f), z.dot(f)) * b.share[e];
                sum += d.dot(f);
                b.x[e] = d;
            }
            let pressure = -more / sum.max(1e-20);
            for e in 0..b.own {
                let (i, k) = (b.skin[e].0 as usize, b.skin[e].1 as usize);
                let (u, n) = (self.u[k] + b.x[e] * pressure, self.r.face[i]);
                self.u[k] = (u - n * (u.dot(n) - self.cap[k]).max(0.)).w(0.);
            }
        }
    }

    /// Where a hard landing has drawn skin out to its end, what is too much is shared between both ends of the piece, by their weight, and so
    /// goes on to the next. Springs that firm would ring in two sweeps; this cannot.
    /// It stops as soon as nothing is drawn too far, which in most movements is at once.
    fn draw(&mut self) {
        let m = self.live.len();
        for pass in 0..6 {
            let mut any = false;
            for k in 0..m {
                let k = if pass % 2 == 0 { k } else { m - 1 - k };
                if self.u[k].dot(self.u[k]) < self.calm[k] { continue } // of two that part too far, one has gone half of it
                for e in self.start[k] as usize..self.start[k + 1] as usize {
                    let j = self.link[e].pull.0[3].to_bits() as usize;
                    let d = (self.u[k] - self.u[j]).w(0.);
                    let far = d.dot(d);
                    if far <= self.long[e] { continue }
                    any = true;
                    let back = d * (1. - (self.long[e] / far).sqrt());
                    if j == m { self.u[k] -= back; continue } // that one never moves
                    let one = self.hold[k].0[0] / (self.hold[k].0[0] + self.hold[j].0[0]);
                    self.u[k] -= back * (1. - one);
                    self.u[j] += back * one;
                }
            }
            if !any { return }
        }
    }

    /// Takes in what others ask of the skin without trusting it, so that a bad caller can dent it but never spike it. What is not a number
    /// counts as nothing, no point takes more than a tight strap would give, each shares half with its neighbours, and changes come in
    /// over a few frames. Press and drag are told apart by the way the skin would face without the dent. A caller that follows the dented
    /// surface would push every point that tilts further aside, and grow a spike out of nothing.
    fn take(&mut self, dt: f32) -> bool {
        let r = &self.r;
        let any = r.load.iter().any(|l| l.0[0] != 0. || l.0[1] != 0. || l.0[2] != 0.) || r.grip.iter().any(|&g| g != 0.);
        if !any && !self.asking { return false }
        let m = self.live.len();
        self.pass.fill((V::ZERO, [0.; 2]));
        if any {
            for k in 0..m {
                let i = self.live[k] as usize;
                let (f, n) = (r.flesh[i], r.spin[i].turn(self.r.face[i]));
                let mut l = r.load[i].w(0.);
                let mut size = l.len();
                if !size.is_finite() { l = V::ZERO; size = 0. }
                if size > MOST { l = l * (MOST / size) }
                // Aimed along the dented skin it can only mean plain pressure.
                let aimed = ((-l.dot(r.normal[i]) / size.max(1e-9) - 0.97) / 0.025).clamp(0., 1.);
                l = l * (1. - aimed) - n * (l.len() * aimed);
                let out = l.dot(n);
                let along = l - n * out;
                l = along * ((DRAG * out.abs() + 100.) / along.len().max(1e-6)).min(1.) + n * out.min(PULL);
                let (mut grip, mut push) = (r.grip[i], r.push[i]);
                if !(grip > 0. && grip.is_finite() && push.is_finite()) { grip = 0.; push = 0. }
                push = push.clamp(-f.thick, f.thick);
                let gap = (push + self.u[k].dot(self.r.face[i])).abs(); // still to go
                grip = grip.min(MOST / gap.max(1e-4));
                if size == 0. && grip == 0. { continue }
                let (l, g) = (l * (0.5 * f.area), 0.5 * grip * f.area);
                let links = &self.link[self.start[k] as usize..self.start[k + 1] as usize];
                let one = 1. / links.len().max(1) as f32;
                let mut give = |to: usize, w: f32| { let p = &mut self.pass[to]; p.0 += l * w; p.1[0] += g * w; p.1[1] += g * push * w };
                give(k, 1.);
                for e in links { give(e.pull.0[3].to_bits() as usize, one) }
            }
        }
        let now = 1. - (-dt / SOON).exp();
        let mut left = 0f32;
        for k in 0..m {
            let (l, g) = self.pass[k];
            let to = l - self.asked[k];
            self.asked[k] += to * now;
            for d in 0..2 { self.firm[k][d] += (g[d] - self.firm[k][d]) * now }
            left = left.max(self.asked[k].dot(self.asked[k])).max(self.firm[k][0]);
        }
        self.asking = any || left > 1e-12;
        if !self.asking { self.asked.fill(V::ZERO); self.firm.fill([0.; 2]) }
        self.asking
    }

    /// Finds where parts of the body have run into each other and how far each side may still come out, by how soft it is. An arm against the
    /// ribs, thigh against thigh, a hand on a hip or a cheek. Looks only where two parts' boxes overlap.
    fn meet(&mut self) {
        let r = &self.r;
        let count = self.parts.len();
        let on = r.knobs[MEET] > 0. && count > 0;
        if !on && !self.meeting { return }
        const NEAR: f32 = 0.004;
        const CELL: f32 = 0.018;
        let m = self.live.len();
        self.odd = !self.odd;
        // Each live point's share of the gap to the nearest other part, below 0 where the two overlap, and how sure that is.
        self.need.clear();
        self.need.resize(m, (0., 0.));
        if on {
            self.now.clear();
            self.now.extend_from_slice(&r.goal);
            for (k, &i) in self.live.iter().enumerate() { self.now[i as usize] += self.here[k] - self.last[k] }
            let mut boxes = vec![(V([1e9; 4]), V([-1e9; 4])); count];
            for (p, b) in self.parts.iter().zip(&mut boxes) { for &i in p.iter().step_by(2) { let x = self.now[i as usize].0; for d in 0..3 { b.0.0[d] = b.0.0[d].min(x[d]); b.1.0[d] = b.1.0[d].max(x[d]) } } }
            for a in 1..count { for b in a + 1..count {
                if self.parts[a].is_empty() || self.parts[b].is_empty() { continue }
                let (mut lo, mut hi) = ([0f32; 3], [0f32; 3]);
                for d in 0..3 { lo[d] = boxes[a].0.0[d].max(boxes[b].0.0[d]) - NEAR; hi[d] = boxes[a].1.0[d].min(boxes[b].1.0[d]) + NEAR }
                if (0..3).any(|d| hi[d] <= lo[d]) { continue }
                // How the skin faces is taken without its dents: a surface that turns away as it is pressed would be let go, and come back, for ever.
                let pick = |list: &[u32]| -> Vec<Spot> { list.iter().filter_map(|&i| {
                    let (k, x) = (i as usize, self.now[i as usize]);
                    if !(0..3).all(|d| x.0[d] > lo[d] && x.0[d] < hi[d]) { return None }
                    let live = self.slot[k];
                    Some(Spot { x, n: r.spin[k].turn(r.face[k]), rest: r.rest[k], soft: if live == u32::MAX { 0. } else { r.soft[k] }, live })
                }).collect() };
                let (one, two) = (pick(&self.parts[a]), pick(&self.parts[b]));
                if one.is_empty() || two.is_empty() { continue }
                for (part, mine, other) in [(a, &one, &two), (b, &two, &one)] {
                    // One half of the body looks this frame, the other half the next. What a side last found holds until its turn comes.
                    if (ODD >> part & 1 == 1) != self.odd {
                        for s in mine.iter().filter(|s| s.live != u32::MAX) { let e = &mut self.need[s.live as usize]; if e.1 == 0. { e.1 = -1. } }
                        continue
                    }
                    // A grid over the box, and the other part's points sorted by cell. Entry c + 1 is where cell c starts.
                    let size = [0, 1, 2].map(|d| (((hi[d] - lo[d]) / CELL) as usize + 1).min(80));
                    let at = |x: V, d: usize| (((x.0[d] - lo[d]) / CELL) as usize).min(size[d] - 1);
                    let cell = |x: V| at(x, 0) + size[0] * (at(x, 1) + size[1] * at(x, 2));
                    let cells = size[0] * size[1] * size[2];
                    self.grid.clear();
                    self.grid.resize(cells + 2, 0);
                    for o in other.iter() { self.grid[cell(o.x) + 2] += 1 }
                    for c in 2..cells + 2 { self.grid[c] += self.grid[c - 1] }
                    self.sorted.clear();
                    self.sorted.resize(other.len(), 0);
                    for (e, o) in other.iter().enumerate() { let g = &mut self.grid[cell(o.x) + 1]; self.sorted[*g as usize] = e as u32; *g += 1 }
                    for i in mine.iter().filter(|s| s.live != u32::MAX) {
                        let (mut sum, mut mid, mut way, mut soft) = (0f32, V::ZERO, V::ZERO, 0f32);
                        let c = [at(i.x, 0), at(i.x, 1), at(i.x, 2)];
                        for z in c[2].saturating_sub(1)..(c[2] + 2).min(size[2]) { for y in c[1].saturating_sub(1)..(c[1] + 2).min(size[1]) {
                            let row = size[0] * (y + size[1] * z);
                            let (from, to) = (self.grid[row + c[0].saturating_sub(1)] as usize, self.grid[row + (c[0] + 1).min(size[0] - 1) + 1] as usize);
                            for &e in &self.sorted[from..to] {
                                let o = &other[e as usize];
                                let facing = -o.n.dot(i.n);
                                if facing < 0.1 { continue }
                                let d = i.x - o.x;
                                let far = d.dot(d);
                                if far > 0.0009 { continue }
                                let was = i.rest - o.rest;
                                if was.dot(was) < APART * APART { continue }
                                let w = ((-far * (1. / (0.0085 * 0.0085))).exp() + 1e-5) * (facing * 2.5 - 0.25).min(1.);
                                sum += w; mid += o.x * w; way += o.n * w; soft += w * o.soft;
                            }
                        } }
                        if sum <= 1e-7 { continue }
                        let (way, off) = (way.unit(), (i.x - mid * (1. / sum)).w(0.));
                        let gap = off.dot(way);
                        // Beside the end of the other surface, as at the bottom of an armpit, being behind it means nothing.
                        let beside = (off - way * gap).len();
                        let sure = ((0.007 - beside) / 0.003).clamp(0., 1.) * ((0.012 - gap) / 0.004).clamp(0., 1.) * ((gap + 0.03) / 0.005).clamp(0., 1.);
                        if sure <= 0. { continue }
                        let share = i.soft / (i.soft + soft / sum).max(1e-9);
                        let e = &mut self.need[i.live as usize];
                        if e.1 <= 0. || gap * share < e.0 { *e = (gap * share, sure) }
                    }
                }
            } }
        }
        self.meeting = false;
        for k in 0..m {
            let (gap, sure) = self.need[k];
            let was = self.cap[k];
            if sure < 0. { self.meeting |= was < FREE; continue }
            if sure == 0. && was >= FREE { continue }
            let i = self.live[k] as usize;
            let out = self.u[k].dot(r.face[i]);
            // Its share of what is still open, or of what has to be given back; never all at once, so that a sudden meeting is a press and not a blow.
            // Let go of gently, or skin that is held on and off would beat.
            let ask = if sure == 0. { 0.004 } else { gap + 2e-4 + (1. - sure) * 0.003 };
            // Steps shrink each time the answer changes sides, as its neighbours answer too and all of them together would overdo it.
            let [size, side] = &mut self.step[k];
            *size = if ask * *side < 0. { *size * 0.5 } else { (*size * 1.12).min(0.6) }.max(0.03);
            *side = ask;
            let from = if was < FREE { was.min(out + 0.001) } else { out + 0.001 };
            let new = from + (ask * *size).clamp(-0.004, 0.0012);
            self.cap[k] = if sure == 0. && new > 0.003 { *size = 0.6; FREE } else { new.max(-give(&r.flesh[i])) };
            self.meeting |= self.cap[k] < FREE;
        }
    }

    /// Finds the skin that lies on a board, or may within this frame, and which way out of it leads: back to where its flesh comes from. For what
    /// sits that is up, also a hand's breadth inside the front edge; for a calf against that edge it is forward.
    fn rest(&mut self) {
        let r = &self.r;
        for b in &self.bears { self.on[b.k as usize] = 0 }
        self.bears.clear();
        for row in r.bench.chunks_exact(3) {
            let (mid, half, turn) = (row[0].w(0.), row[1], row[2]);
            if row[0].0[3] <= 0. { continue }
            let (back, round, [wide, high, deep, _]) = (turn.back(), half.0[3], half.0);
            for k in 0..self.live.len() {
                let i = self.live[k] as usize;
                let x = (self.here[k] + r.goal[i] - self.last[k]).w(0.);
                let p = back.turn(x - mid);
                if p.0[0].abs() > wide + NEAR_BY || p.0[2].abs() > deep + NEAR_BY || p.0[1] > high + NEAR_BY || p.0[1] < -high - 2. * NEAR_BY { continue }
                let root = p - back.turn(r.spin[i].turn(r.face[i])) * (r.flesh[i].thick + 0.02);
                let (face, far) = if root.0[1] > high - round {
                    let inside = |v: f32, h: f32| v - v.clamp(round - h, h - round);
                    let e = V::at(inside(p.0[0], wide), (p.0[1] - high + round).max(0.), inside(p.0[2], deep));
                    if e.0[0] == 0. && e.0[2] == 0. { (V::at(0., 1., 0.), p.0[1] - high) } else { let l = e.len(); (e * (1. / l.max(1e-9)), l - round) }
                } else {
                    let (a, b) = (root.0[0].abs() - wide, root.0[2].abs() - deep);
                    if a.max(b) <= 0. { continue }
                    if a > b { (V::at(root.0[0].signum(), 0., 0.), p.0[0] * root.0[0].signum() - wide) } else { (V::at(0., 0., root.0[2].signum()), p.0[2] * root.0[2].signum() - deep) }
                };
                if far > NEAR_BY || self.on[k] > 0 { continue }
                let (out, [ax, ay, az], [ix, iy, iz]) = (turn.turn(face), self.axes[k], self.inv[k]);
                let way = V::at(out.dot(ax), out.dot(ay), out.dot(az));
                let moved = V::at(ix.dot(way), iy.dot(way), iz.dot(way));
                let along = moved.dot(way).max(1e-12);
                self.bears.push(Bear { k: k as u32, out: out.w(out.dot(x) - far + LIFT), way, give: moved * (1. / along), stay: V::ZERO, firm: 1. / along, loose: STICK * 0.5 * (ix.0[0] + iy.0[1] + iz.0[2] - along), press: 0. });
                self.on[k] = self.bears.len() as u32;
            }
        }
    }

    /// Adds up what the boards bear of each part of the body.
    fn weigh(&mut self) {
        let r = &mut self.r;
        r.borne.fill(V::ZERO);
        for b in &self.bears {
            let p = 2 * r.part[self.live[b.k as usize] as usize] as usize;
            if b.press <= 0. || p + 1 >= r.borne.len() { continue }
            r.borne[p] += (b.out * b.press).w(0.);
            r.borne[p + 1] += self.here[b.k as usize].w(1.) * b.press;
        }
    }

    /// Exact answer for one point with its neighbours held still.
    #[inline(always)]
    fn relax(&mut self, k: usize) {
        // Every index below was made by `ready` from tables of these lengths.
        unsafe {
            let (u, c, n, way) = (*self.u.get_unchecked(k), self.hold.get_unchecked(k).0, *self.r.face.get_unchecked(*self.live.get_unchecked(k) as usize), *self.way.get_unchecked(k));
            let mut f = *self.force.get_unchecked(k) + *self.coast.get_unchecked(k) * c[0] + *self.was.get_unchecked(k) * c[1] - u * (c[0] + c[1] + c[2]) - way * (c[3] * way.dot(u)) - *self.own.get_unchecked(k) * *self.swell.get_unchecked(k);
            let links = self.link.get_unchecked(*self.start.get_unchecked(k) as usize..*self.start.get_unchecked(k + 1) as usize);
            for e in links {
                let j = e.pull.0[3].to_bits() as usize;
                let d = u - *self.u.get_unchecked(j);
                f -= e.pull * e.pull.dot(d) + d * e.give.0[3] + e.give * *self.swell.get_unchecked(j);
            }
            let [x, y, z] = *self.inv.get_unchecked(k);
            let mut d = V::at(x.dot(f), y.dot(f), z.dot(f));
            // Skin comes as far out as the arm that lies on it, and no further.
            let over = (u + d).dot(n) - *self.cap.get_unchecked(k);
            if over > 0. { d -= n * over }
            let on = *self.on.get_unchecked(k);
            if on > 0 {
                let b = self.bears.get_unchecked_mut(on as usize - 1);
                let short = b.way.0[3] - (u + d).dot(b.way);
                b.press = (short * b.firm).max(0.);
                if short > 0. {
                    d += b.give * short;
                    // It sticks where it lies as long as less than a share of its press pulls it aside.
                    let slip = (u + d - b.stay).w(0.);
                    let aside = slip - b.way * slip.dot(b.way);
                    d -= (aside * (b.loose * b.press / aside.len().max(1e-9)).min(1.)).w(0.);
                }
            }
            *self.u.get_unchecked_mut(k) = (u + d).w(0.);
            *self.swell.get_unchecked_mut(k) += self.own.get_unchecked(k).dot(d);
            for e in links { *self.swell.get_unchecked_mut(e.pull.0[3].to_bits() as usize) += e.give.dot(d) }
        }
    }

    /// Fingers: a push spread over a fingertip, and a hold that follows the pointer.
    fn touch(&mut self, _h: f32) {
        let reach = self.r.knobs[REACH].max(0.004);
        for s in 0..2 {
            let hand = self.r.hand[s];
            if hand.point.0[3] <= 0. { self.pinch[s].clear(); continue }
            if self.pinch[s].is_empty() {
                let mut sum = 0.;
                let reach = if hand.grab.0[3] > 0. { 2. * reach } else { reach }; // a pull is a pinch between fingers, broader than one tip
                for k in 0..self.live.len() {
                    let d = (self.here[k] - hand.point).w(0.);
                    let far = d.dot(d) / (reach * reach);
                    if far > 9. || self.r.normal[self.live[k] as usize].dot(hand.push) > -0.1 { continue }
                    let w = (-far).exp();
                    sum += w;
                    self.pinch[s].push((k as u32, w, d));
                }
                for e in &mut self.pinch[s] { e.1 /= sum.max(1e-9) }
            }
            // No hand pulls harder than this, however far the pointer goes.
            let mut force = V::ZERO;
            for (k, w, off) in &self.pinch[s] { force += (hand.grab.w(0.) + *off - self.here[*k as usize]) * (w * hand.grab.0[3]) }
            let ease = (14. / force.len().max(1e-6)).min(1.);
            for (k, w, off) in &self.pinch[s] {
                let k = *k as usize;
                let i = self.live[k] as usize;
                let q = self.r.spin[i].back();
                let g = hand.grab.0[3] * ease * w;
                self.anchor[k] += g;
                self.force[k] += q.turn(hand.push.w(0.)) * (hand.push.0[3] * w) + q.turn((hand.grab + *off - self.r.goal[i]).w(0.)) * g;
            }
        }
    }
}

// ---------------------------------------------------------------- what others see

/// Normals, the turn of each piece of skin with its dents and bulges, stretch along and across, pressure.
#[no_mangle]
pub extern "C" fn finish() {
    let a = all();
    let r = &mut a.r;
    for &i in &r.bends { r.normal[i as usize] = V::ZERO }
    for q in &a.ring {
        let c = (r.point[q[2] as usize] - r.point[q[0] as usize]).cross(r.point[q[3] as usize] - r.point[q[1] as usize]);
        for &i in q { r.normal[i as usize] += c }
    }
    for (b, &i) in r.bends.iter().enumerate() {
        let i = i as usize;
        let now = r.normal[i].w(0.).unit();
        r.normal[i] = now;
        // The tilt is kept as seen from the resting body, where it stays the same however the bones turn.
        let (was, seen) = (r.face[i], r.spin[i].back().turn(now));
        let d = was.dot(seen);
        r.dents[b] = if d > -0.9 { was.cross(seen).w(1. + d).norm4() } else { V([0., 0., 0., 1.]) };
    }
    for &i in &r.stiff { let i = i as usize; r.normal[i] = r.spin[i].turn(r.face[i]) }
    // Stretch changes slowly enough to be read at every other point each frame.
    a.turn ^= 1;
    for k in (a.turn..a.live.len()).step_by(2) {
        let i = a.live[k] as usize;
        let mut c = V([1., 0., 1., 0.]);
        for e in a.fit_start[k] as usize..a.fit_start[k + 1] as usize { let d = r.point[a.fit_at[e] as usize] - r.point[i]; c += a.fit[e] * (d.dot(d) * a.fit[e].0[3] - 1.) }
        let f = r.flesh[i];
        let mus = r.muscle.get(i).copied().unwrap_or(V::ZERO).0;
        let work = if r.work.is_empty() { 0. } else { (mus[1] * r.work[mus[0] as usize] + mus[3] * r.work[mus[2] as usize]).min(1.) };
        let deep = (-a.u[k].dot(r.face[i])).max(0.);
        let left = 1. - (deep / give(&f)).min(0.93);
        let press = deep * lift(&f, work) * 1e-3 / (left * left);
        r.feel[i] = V([c.0[0].max(0.).sqrt(), c.0[2].max(0.).sqrt(), press, work]);
    }
}

/// The outcome, one row for each point that can change shape. `moves`: how far it is from where its bones alone would have it, in the resting
/// frame; then its area in 1/1024ths before the point and its pressure in 40 kPa after it. `dents`: how far it tilts; then its stretch along
/// the limb in 1/1024ths before the point and across it, in eighths, after it. Call after `finish`.
#[no_mangle]
pub extern "C" fn tell() {
    let r = &mut all().r;
    for (b, &i) in r.bends.iter().enumerate() {
        let i = i as usize;
        let f = r.feel[i].0;
        r.moves[b] = (r.shift[i] + r.spin[i].back().turn(r.point[i] - r.goal[i])).w((f[0] * f[1] * 1024.).clamp(0., 4095.).floor() + (f[2] / 40.).clamp(0., 0.999));
        r.dents[b] = r.dents[b].w((f[0] * 1024.).clamp(0., 4095.).floor() + (f[1] / 8.).clamp(0., 0.999));
    }
}

/// Whether anybody asks for anything: 1 there is a load, 2 there is a grip.
#[no_mangle]
pub extern "C" fn asks() -> u32 {
    let r = &all().r;
    let load = r.load.iter().any(|l| !(l.0[0] == 0. && l.0[1] == 0. && l.0[2] == 0.));
    load as u32 | (r.grip.iter().any(|&g| g != 0.) as u32) << 1
}

/// Puts `moves` and `dents` on the bones as `pose` has just left them. Writes where the skin is, how it moves and faces, and for the graphics
/// card `spin` and `carry`: with the turn q, a resting place x near the point goes to carry + q(x). The fourth number of `carry` is that of `moves`.
#[no_mangle]
pub extern "C" fn lay(dt: f32) {
    let a = all();
    let r = &mut a.r;
    let often = if dt > 0. { 1. / dt } else { 0. };
    let swells = r.swell.len() == r.bends.len() && r.swell.iter().any(|s| s.0[0] != 0. || s.0[1] != 0. || s.0[2] != 0.);
    if swells && a.heaved.len() != r.rest.len() { a.heaved = vec![V::ZERO; r.rest.len()]; a.stood = vec![V::ZERO; r.rest.len()] }
    unsafe {
        for b in 0..r.bends.len() {
            let i = *r.bends.get_unchecked(b) as usize;
            let (q, t) = blend(r, i);
            let (m, e, x) = (*r.moves.get_unchecked(b), *r.dents.get_unchecked(b), *r.rest.get_unchecked(i));
            let spin = q.times(e.w((1. - e.dot(e)).max(0.).sqrt()));
            let mut p = (q.turn(x + m) + t).w(0.);
            if swells { let s = q.turn(*r.swell.get_unchecked(b)); a.heaved[i] = s; p += s }
            let old = *r.point.get_unchecked(i);
            *r.speed.get_unchecked_mut(i) = (p - old) * often;
            *r.point.get_unchecked_mut(i) = p;
            *r.spin.get_unchecked_mut(i) = spin;
            *r.normal.get_unchecked_mut(i) = spin.turn(*r.face.get_unchecked(i));
            *r.carry.get_unchecked_mut(i) = (p - spin.turn(x)).w(m.0[3]);
        }
        if swells {
            // Whoever breathes does so in the same places for minutes: look for the quads that take part only now and then.
            if a.swells % 32 == 0 { a.heaving = (0..r.quad.len() as u32).filter(|&k| r.quad[k as usize].iter().any(|&i| { let h = a.heaved[i as usize]; h.dot(h) > 1e-14 })).collect() }
            heave(r, &a.heaved, &a.heaving, &mut a.stood);
        }
        a.swells = if swells { a.swells + 1 } else { 0 };
        // One bone each, and long runs of them the same one: head, fingers, toes.
        let (mut last, mut q, mut t, mut axes) = (u32::MAX, V::ZERO, V::ZERO, [V::ZERO; 3]);
        for &i in &r.stiff {
            let i = i as usize;
            let j = *r.bind_joint.get_unchecked(*r.bind_start.get_unchecked(i) as usize);
            if j != last { last = j; (q, t) = blend(r, i); t = t.w(0.); axes = q.axes() }
            let go = |v: V| axes[0] * v.0[0] + axes[1] * v.0[1] + axes[2] * v.0[2];
            let p = go(*r.rest.get_unchecked(i)) + t;
            let old = *r.point.get_unchecked(i);
            *r.speed.get_unchecked_mut(i) = (p - old) * often;
            *r.point.get_unchecked_mut(i) = p;
            *r.spin.get_unchecked_mut(i) = q;
            *r.normal.get_unchecked_mut(i) = go(*r.face.get_unchecked(i));
            *r.carry.get_unchecked_mut(i) = t.w(1024.);
        }
    }
}
/// Skin that swells also faces a little differently: tilts it by as much as the quads round it tilt.
fn heave(r: &mut Rooms, heaved: &[V], heaving: &[u32], stood: &mut [V]) {
    // `stood` collects how much the normal of each quad changes, and from how many.
    for &k in heaving { for i in r.quad[k as usize] { stood[i as usize] = V::ZERO } }
    for &k in heaving {
        let [a, b, c, d] = r.quad[k as usize].map(|i| i as usize);
        let (across, up) = (heaved[c] - heaved[a], heaved[d] - heaved[b]);
        let (u, v) = (r.point[c] - r.point[a], r.point[d] - r.point[b]);
        let (now, was) = (u.cross(v), (u - across).cross(v - up));
        let change = (now - was) * (1. / was.len().max(1e-9));
        for i in [a, b, c, d] { stood[i] += change.w(1.) }
    }
    for &k in heaving { for i in r.quad[k as usize] {
        let i = i as usize;
        let s = stood[i];
        if s.0[3] < 1. { continue }
        stood[i] = V::ZERO; // done, whichever quad comes to it next
        let n = r.normal[i];
        let new = (n + s.w(0.) * (1. / s.0[3])).unit();
        let t = arc(n, new);
        r.spin[i] = t.times(r.spin[i]);
        r.normal[i] = new;
        r.carry[i] = (r.point[i] - r.spin[i].turn(r.rest[i])).w(r.carry[i].0[3]);
    } }
}
