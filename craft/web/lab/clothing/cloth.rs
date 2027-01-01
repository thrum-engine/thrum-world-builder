//! Cloth on a moving body. The same code sews a garment offline (Node) and wears it live (browser).
//!
//! Small steps of compliant constraints, one pass each (XPBD; Macklin and others, "Small Steps", 2019).
//! - A triangle knows its place on the flat panel it was cut from, so it pulls along the grain, across it and on the bias, each with its own strength.
//! - Fabric that is worn stretched remembers its tension from one small step to the next. One pass can only pass on as much
//!   force as the points' own mass allows, about a tenth of what a waistband pulls.
//! - Folds use the bending of a sheet that was cut flat (Bergou and others, 2006): linear, so it costs no roots or angles.
//! - Cloth cannot be longer than it is on the table. `Far` holds that over 4 to 30 cm, which one pass over the triangles cannot.
//! - Every point keeps hold of one skin point and walks over the skin with it, so it never jumps from the trunk to an arm that comes near.
//! - What presses on the skin dents it; the dent spreads and swells beside the band. See `dent`.
//!
//! Build: `rustc --edition 2021 --crate-type cdylib --target wasm32-unknown-unknown -C opt-level=3 -C target-feature=+simd128 -C panic=abort -C lto=fat -C strip=symbols cloth.rs -o cloth.wasm`
//! Metres, kilograms, seconds, y up.

#![allow(static_mut_refs)]

use lane::V;
use std::alloc::{alloc_zeroed, dealloc, Layout};

#[cfg(target_arch = "wasm32")]
mod lane {
    use core::arch::wasm32::*;
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct V(v128);
    impl V {
        #[inline(always)]
        pub fn new(x: f32, y: f32, z: f32, w: f32) -> V { V(f32x4(x, y, z, w)) }
        #[inline(always)]
        pub fn all(a: f32) -> V { V(f32x4_splat(a)) }
        #[inline(always)]
        pub fn dot(self, o: V) -> f32 {
            let m = f32x4_mul(self.0, o.0);
            f32x4_extract_lane::<0>(m) + f32x4_extract_lane::<1>(m) + f32x4_extract_lane::<2>(m)
        }
        #[inline(always)]
        pub fn cross(self, o: V) -> V {
            let (a, b) = (self.0, o.0);
            let r = f32x4_sub(f32x4_mul(a, i32x4_shuffle::<1, 2, 0, 3>(b, b)), f32x4_mul(b, i32x4_shuffle::<1, 2, 0, 3>(a, a)));
            V(i32x4_shuffle::<1, 2, 0, 3>(r, r))
        }
        #[inline(always)]
        pub fn x(self) -> f32 { f32x4_extract_lane::<0>(self.0) }
        #[inline(always)]
        pub fn y(self) -> f32 { f32x4_extract_lane::<1>(self.0) }
        #[inline(always)]
        pub fn z(self) -> f32 { f32x4_extract_lane::<2>(self.0) }
        #[inline(always)]
        pub fn w(self) -> f32 { f32x4_extract_lane::<3>(self.0) }
        #[inline(always)]
        pub fn with_w(self, w: f32) -> V { V(f32x4_replace_lane::<3>(self.0, w)) }
        #[inline(always)]
        pub fn min(self, o: V) -> V { V(f32x4_pmin(self.0, o.0)) }
        #[inline(always)]
        pub fn max(self, o: V) -> V { V(f32x4_pmax(self.0, o.0)) }
    }
    impl V {
        #[inline(always)]
        pub fn root(self) -> V { V(f32x4_sqrt(self.0)) }
        #[inline(always)]
        pub fn over(self, o: V) -> V { V(f32x4_div(self.0, o.0)) }
        #[inline(always)]
        pub fn by(self, o: V) -> V { V(f32x4_mul(self.0, o.0)) }
        /// Lane by lane: `yes` where self is above `o`, else `no`.
        #[inline(always)]
        pub fn above(self, o: V, yes: V, no: V) -> V { V(v128_bitselect(yes.0, no.0, f32x4_gt(self.0, o.0))) }
    }
    /// Four points into their x, y, z and w, or back.
    #[inline(always)]
    pub fn turn(a: V, b: V, c: V, d: V) -> [V; 4] {
        let (p, q) = (i32x4_shuffle::<0, 4, 1, 5>(a.0, b.0), i32x4_shuffle::<2, 6, 3, 7>(a.0, b.0));
        let (r, s) = (i32x4_shuffle::<0, 4, 1, 5>(c.0, d.0), i32x4_shuffle::<2, 6, 3, 7>(c.0, d.0));
        [V(i32x4_shuffle::<0, 1, 4, 5>(p, r)), V(i32x4_shuffle::<2, 3, 6, 7>(p, r)), V(i32x4_shuffle::<0, 1, 4, 5>(q, s)), V(i32x4_shuffle::<2, 3, 6, 7>(q, s))]
    }
    impl core::ops::Add for V { type Output = V; #[inline(always)] fn add(self, o: V) -> V { V(f32x4_add(self.0, o.0)) } }
    impl core::ops::Sub for V { type Output = V; #[inline(always)] fn sub(self, o: V) -> V { V(f32x4_sub(self.0, o.0)) } }
    impl core::ops::Mul<f32> for V { type Output = V; #[inline(always)] fn mul(self, a: f32) -> V { V(f32x4_mul(self.0, f32x4_splat(a))) } }
}

#[cfg(not(target_arch = "wasm32"))]
mod lane {
    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct V([f32; 4]);
    impl V {
        pub fn new(x: f32, y: f32, z: f32, w: f32) -> V { V([x, y, z, w]) }
        pub fn all(a: f32) -> V { V([a; 4]) }
        pub fn dot(self, o: V) -> f32 { self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2] }
        pub fn cross(self, o: V) -> V {
            let (a, b) = (self.0, o.0);
            V([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], 0.0])
        }
        pub fn x(self) -> f32 { self.0[0] }
        pub fn y(self) -> f32 { self.0[1] }
        pub fn z(self) -> f32 { self.0[2] }
        pub fn w(self) -> f32 { self.0[3] }
        pub fn with_w(self, w: f32) -> V { V([self.0[0], self.0[1], self.0[2], w]) }
        pub fn min(self, o: V) -> V { V(core::array::from_fn(|i| self.0[i].min(o.0[i]))) }
        pub fn max(self, o: V) -> V { V(core::array::from_fn(|i| self.0[i].max(o.0[i]))) }
    }
    impl V {
        pub fn root(self) -> V { V(self.0.map(f32::sqrt)) }
        pub fn over(self, o: V) -> V { V(core::array::from_fn(|i| self.0[i] / o.0[i])) }
        pub fn by(self, o: V) -> V { V(core::array::from_fn(|i| self.0[i] * o.0[i])) }
        pub fn above(self, o: V, yes: V, no: V) -> V { V(core::array::from_fn(|i| if self.0[i] > o.0[i] { yes.0[i] } else { no.0[i] })) }
    }
    pub fn turn(a: V, b: V, c: V, d: V) -> [V; 4] { let m = [a.0, b.0, c.0, d.0]; core::array::from_fn(|i| V(core::array::from_fn(|j| m[j][i]))) }
    impl core::ops::Add for V { type Output = V; fn add(self, o: V) -> V { V(core::array::from_fn(|i| self.0[i] + o.0[i])) } }
    impl core::ops::Sub for V { type Output = V; fn sub(self, o: V) -> V { V(core::array::from_fn(|i| self.0[i] - o.0[i])) } }
    impl core::ops::Mul<f32> for V { type Output = V; fn mul(self, a: f32) -> V { V(self.0.map(|x| x * a)) } }
}

impl V {
    #[inline(always)]
    fn length(self) -> f32 { self.dot(self).sqrt() }
    /// From `o` to here. Positions carry a weight in their fourth number while solving; a way between them must not.
    #[inline(always)]
    fn from(self, o: V) -> V { (self - o).with_w(0.0) }
    #[inline(always)]
    fn unit(self) -> V { self * (1.0 / self.dot(self).max(1e-24).sqrt()) }
}

// ---- four at a time -----------------------------------------------------------------------------------------------------------
// Constraints are worked in fours that share no point, so one instruction serves four of them. The groups are made in `ready`
// from the plain tables below. While solving, the fourth number of a position is one over the point's mass.

/// Four vectors, held by component.
#[derive(Clone, Copy)]
struct Four { x: V, y: V, z: V }
impl Four {
    #[inline(always)]
    fn dot(self, o: Four) -> V { self.x.by(o.x) + self.y.by(o.y) + self.z.by(o.z) }
    #[inline(always)]
    fn by(self, k: V) -> Four { Four { x: self.x.by(k), y: self.y.by(k), z: self.z.by(k) } }
    #[inline(always)]
    fn plus(self, o: Four) -> Four { Four { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z } }
    #[inline(always)]
    fn less(self, o: Four) -> Four { Four { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z } }
}
#[inline(always)]
fn take(x: &[V], v: [u32; 4]) -> (Four, V) {
    unsafe {
        let g = |k: usize| *x.get_unchecked(v[k] as usize);
        let [a, b, c, w] = lane::turn(g(0), g(1), g(2), g(3));
        (Four { x: a, y: b, z: c }, w)
    }
}
#[inline(always)]
fn put(x: &mut [V], v: [u32; 4], p: Four, w: V) {
    let m = lane::turn(p.x, p.y, p.z, w);
    unsafe { for k in 0..4 { *x.get_unchecked_mut(v[k] as usize) = m[k] } }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Tri4 { v: [[u32; 4]; 3], flat: [V; 4], soft: [V; 3], slack: V }
#[derive(Clone, Copy)]
#[repr(C)]
struct Fold4 { v: [[u32; 4]; 4], k: [V; 4], soft: V, most: V }
#[derive(Clone, Copy)]
#[repr(C)]
struct Far4 { v: [[u32; 4]; 2], most: V }

/// Groups of four rows with no point in common, and the few rows left over. Rows stay roughly where they were, because
/// neighbours in memory are cheap.
fn fours<const N: usize>(rows: usize, of: impl Fn(usize) -> [u32; N]) -> (Vec<[usize; 4]>, Vec<usize>) {
    let (mut out, mut rest, mut open): (Vec<[usize; 4]>, Vec<usize>, Vec<(Vec<usize>, Vec<u32>)>) = (Vec::with_capacity(rows / 4 + 8), Vec::new(), Vec::new());
    for r in 0..rows {
        let v = of(r);
        let k = open.iter().position(|(_, had)| !v.iter().any(|p| had.contains(p))).unwrap_or_else(|| { open.push(Default::default()); open.len() - 1 });
        open[k].0.push(r);
        open[k].1.extend_from_slice(&v);
        if open[k].0.len() == 4 {
            let g = open.remove(k).0;
            out.push([g[0], g[1], g[2], g[3]]);
        } else if open.len() > 24 {
            rest.extend(open.remove(0).0);
        }
    }
    for (g, _) in open { rest.extend(g) }
    (out, rest)
}
/// The same field of four rows, side by side.
fn beside<T: Copy>(rows: &[T], g: [usize; 4], f: impl Fn(&T) -> f32) -> V { V::new(f(&rows[g[0]]), f(&rows[g[1]]), f(&rows[g[2]]), f(&rows[g[3]])) }

#[inline(always)]
fn threads4(x: &mut [V], t: &Tri4, inv: V) {
    let ((mut a, wa), (mut b, wb), (mut c, wc)) = (take(x, t.v[0]), take(x, t.v[1]), take(x, t.v[2]));
    let [p, q, r, s] = t.flat;
    let (one, tiny, lean) = (V::all(1.0), V::all(1e-12), V::all(1.0 / OVER));
    for (kb, kc, soft) in [(p, r, t.soft[0]), (q, s, t.soft[1])] {
        let f = b.less(a).by(kb).plus(c.less(a).by(kc));
        let l = f.dot(f).max(tiny).root();
        let soft = l.above(one, soft, soft.by(t.slack)).by(inv);
        let ka = kb + kc;
        let (ma, mb, mc) = (wa.by(ka), wb.by(kb), wc.by(kc));
        let g = (one - l).over(((ma.by(ka) + mb.by(kb) + mc.by(kc)).by(lean) + soft).by(l));
        let m = f.by(g);
        a = a.less(m.by(ma));
        b = b.plus(m.by(mb));
        c = c.plus(m.by(mc));
    }
    // The bias: threads slide over each other until they jam.
    let (e, f) = (b.less(a), c.less(a));
    let (u, v) = (e.by(p).plus(f.by(r)), e.by(q).plus(f.by(s)));
    let (gb, gc) = (v.by(p).plus(u.by(q)), v.by(r).plus(u.by(s)));
    let ga = gb.plus(gc);
    let m = u.dot(v).over((wa.by(ga.dot(ga)) + wb.by(gb.dot(gb)) + wc.by(gc.dot(gc))).by(lean) + t.soft[2].by(inv));
    put(x, t.v[0], a.plus(ga.by(m.by(wa))), wa);
    put(x, t.v[1], b.less(gb.by(m.by(wb))), wb);
    put(x, t.v[2], c.less(gc.by(m.by(wc))), wc);
}

#[inline(always)]
fn fold4(x: &mut [V], f: &Fold4, inv: V) {
    let p = [take(x, f.v[0]), take(x, f.v[1]), take(x, f.v[2]), take(x, f.v[3])];
    let k = f.k;
    let c = p[0].0.by(k[0]).plus(p[1].0.by(k[1])).plus(p[2].0.by(k[2])).plus(p[3].0.by(k[3]));
    let w = [p[0].1.by(k[0]), p[1].1.by(k[1]), p[2].1.by(k[2]), p[3].1.by(k[3])];
    let sum = w[0].by(k[0]) + w[1].by(k[1]) + w[2].by(k[2]) + w[3].by(k[3]);
    let l = c.dot(c).max(V::all(1e-12)).root();
    let stop = (V::all(0.5) - f.most.by(V::all(0.5)).over(l)).over(sum.max(V::all(1e-6)));
    let c = c.by(V::all(1.0).over(sum + f.soft.by(inv)).max(stop));
    for a in 0..4 { put(x, f.v[a], p[a].0.less(c.by(w[a])), p[a].1) }
}

#[inline(always)]
fn far4(x: &mut [V], f: &Far4) {
    let ((a, wa), (b, wb)) = (take(x, f.v[0]), take(x, f.v[1]));
    let d = b.less(a);
    let l = d.dot(d).max(V::all(1e-12)).root();
    let g = (l - f.most).max(V::all(0.0)).over(l.by((wa + wb).max(V::all(1e-9))));
    let m = d.by(g);
    put(x, f.v[0], a.plus(m.by(wa)), wa);
    put(x, f.v[1], b.less(m.by(wb)), wb);
}

/// Cloth `need` too close, coming in at `rel` this step (below zero is inwards): how far to move it, and how much of that is only
/// putting right what was too close already. Cloth that comes in is stopped at once. The rest is eased out little by little: where two
/// parts of a body overlap, as belly on thigh, cloth has no right place, and pushed hard out of one and into the other it would
/// shake its neighbours into flight.
#[inline(always)]
fn ease(need: f32, rel: f32, most: f32) -> (f32, f32) {
    let blow = need.min((-rel).max(0.0));
    let late = (0.3 * (need - blow)).min(most);
    (blow + late, late)
}
/// Skin whose own direction has less than this in common with what is broadly outwards there lies inside a fold.
const SHUT: f32 = 0.2;
/// Another skin point must be nearer than this share of the squared distance before cloth lets go of the one it has.
const STAY: f32 = 0.8;

/// One pass over the threads can only resist as much as the points' mass allows, m/h2: a fiftieth of what jersey does. Moving each a little
/// too far (successive over-relaxation) makes that this many times more. It has to stay below 2.
const OVER: f32 = 1.0;

/// Threads this much longer than cut, squared, are not worn: the cloth has caught on the wrong side of something. It lets go of everything
/// it touches there until they are down to the second number, and slips through to where the rest of the garment is. Cloth that is only drawn
/// tight over a knee must not let go, or the leg comes through.
const CAUGHT: f32 = 1.5 * 1.5;
const EASED: f32 = 1.08 * 1.08;
/// Sides of triangles that were pulled beyond the first number in the last frame are held to the second in this one, after all else has pushed.
const PULLED: f32 = 1.10 * 1.10;
const LENGTH: f32 = 1.18;

/// Metres the skin may move before cloth looks again for the skin it lies on, and how often it looks in a frame at most.
const NEAR: f32 = 0.014;
const MOST_LOOKS: u32 = 6;

/// Metres a second along the body at which loose cloth has its full weight.
const SWIFT: f32 = 0.25;

/// How far above the skin a limb may press cloth, in metres.
const LIE: f32 = 0.003;
/// The most that is eased out in one small step, in metres. Ten to fourteen of them make a frame.
const EASE: f32 = 0.0010;
/// How far a skirt may hang in between the thighs, in metres, measured from the plane that touches both.
const BETWEEN: f32 = 0.025;
/// The middle of an upper arm that no cloth ever gets into, not even its own sleeve, as a share of how thick it is.
const CORE: f32 = 0.72;
/// How far off a seat cloth lies, in metres.
const SEAT_GAP: f32 = 0.0015;
const SAT_ON: f32 = 0.012; // metres above the seat up to which skin that faces down rests on it

/// One skin point in reach of a cloth point during a frame: where it ends up, how it faces, and how far it goes in a small step.
#[derive(Clone, Copy)]
#[repr(C)]
struct Close { i: u32, s: u32, gap: f32, beside: u32, p: V, m: V, go: V }

/// A triangle of cloth. `flat` turns its two sides into the thread directions of the panel it was cut from.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Tri { v: [u32; 3], _part: u32, flat: [f32; 4], soft: [f32; 3], slack: f32 }
/// A triangle that is worn stretched (elastic, rib). `held` is the tension it had in the last small step.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Taut { tri: Tri, held: [f32; 4] }
/// Two triangles that share a side, how hard they are to fold, and how far they can be: cloth has some thickness and cannot be creased sharper than that lets it.
/// Without such an end a crease closes on itself, and the cloth runs through itself there. 0: no end, as in files from before there was one.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Fold { v: [u32; 4], k: [f32; 4], soft: f32, most: f32, _pad: [f32; 2] }
/// Two points of one panel that may come closer but never further apart than on the table.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Far { a: u32, b: u32, most: f32, square: f32 }
/// Two points that are being sewn together, and how far apart they were when the needle started.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Stitch { a: u32, b: u32, gap: f32, _pad: f32 }
/// A cloth point `v` and the skin point it holds on to; it may only walk over skin whose mask shares a bit with `mask`.
/// The top bit marks a part the cloth hangs beside, not on: an arm next to a shirt's side, the other thigh. Such a hold keeps
/// the cloth out of that part and says nothing about which way is out.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Touch { v: u32, s: u32, mask: u32, gap: f32 }
/// A cloth point `v` outside another garment, and the point `s` of that garment below it.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Layer { v: u32, s: u32, gap: f32, back: u32 } // `v` is on the garment above, `s` on the one below; `back`: `s` stays and finds its `v`
/// A cloth point that is sewn to something worn like a second skin, which nobody simulates: a skirt to its bodice. It goes with three points of the
/// skin, so high above them.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Pin { v: u32, s: [u32; 3], share: [f32; 3], high: f32 }
/// A rounded limb: two ends with a radius each. They come in threes: upper arm, forearm, hand. After both arms may come both shoulders, from the root of the
/// collarbone to the arm. They lie inside her, and only what is worn on that arm minds them: a sleeve that slid up a raised arm would slip off over its end.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Limb { a: [f32; 4], b: [f32; 4] }
/// A point of a garment that goes round both legs, and the side of the wearer it hangs on: 1 before, -1 behind.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Web { v: u32, side: f32 }

const BESIDE: u32 = 1 << 31;

// ---- buffers shared with the caller -------------------------------------------------------------------------------------------

macro_rules! rooms { ($($name:ident: $t:ty = $id:expr;)*) => {
    $(pub const $name: usize = $id;)*
    fn size_of_room(id: usize) -> usize { match id { $($id => core::mem::size_of::<$t>(),)* _ => 0 } }
} }
rooms! {
    KNOBS: f32 = 0;
    JOINTS: f32 = 1;       // 16 a joint, column-major, rest space to world
    SKIN_REST: V = 2;
    SKIN_BONE: [u32; 4] = 3;
    SKIN_WEIGHT: V = 4;
    SKIN_RING: [u32; 8] = 5; // neighbours, itself where there are fewer
    SKIN_FACE: [u32; 4] = 6;
    SKIN_MASK: u32 = 7;
    SKIN_SOFT: f32 = 8;    // metres of dent for each pascal
    SKIN_AREA: f32 = 9;
    SKIN_MOVED: V = 10;    // what the flesh adds to the skeleton's pose, in the world
    SKIN_AT: V = 11;       // out: where the skin is, w = dent
    SKIN_FACES: V = 12;    // out: the way it faces
    SKIN_LOAD: V = 13;     // out: pressure as a world vector, pascals
    PATCH: u32 = 14;       // skin points that may be dented
    SKIN_SLIM: V = 15;     // from each skin point part of the way to its bone, for sewing
    AT: V = 20;
    SPEED: V = 21;
    LIGHT: f32 = 22;       // one over the mass, dry
    WET: f32 = 23;
    TAG: u32 = 24;         // which limbs a point minds
    TRI: Tri = 25;
    FOLD: Fold = 26;
    FAR: Far = 27;
    STITCH: Stitch = 28;
    TOUCH: Touch = 29;
    LAYER: Layer = 30;
    CLOTH_RING: [u32; 8] = 31;
    LIMB: Limb = 32;
    GRAB: V = 33;          // offset from the finger, w = the point's number
    AIR: V = 34;           // a coarse box of wind
    FACES: V = 35;         // out: the way each cloth point faces, w = how hard it is squeezed together
    HEFT: f32 = 36;        // square metres a point stands for
    RIM: u32 = 37;         // 1 where the cloth ends
    PRESSED: f32 = 38;     // out: pascals on each cloth point
    TAUT: Taut = 39;
    CLOTH_BONE: [u32; 4] = 41; // the bones each cloth point would follow if it were stiff
    CLOTH_WEIGHT: V = 42;
    OWN_AT: V = 43;        // cloth in the body's resting space: free of the pose, so it can be put on in any other
    OWN_FACES: V = 44;
    TOUCH_RING: [u32; 8] = 45; // for each hold, the holds of the cloth points around it
    GRIP: f32 = 46;        // friction of each cloth point that slides over skin; after these, if there are as many again, that of one that lies still
    SKIN_BROAD: V = 47;    // which way is broadly outwards at each skin point, on the resting body
    CLOTH_DEEP: f32 = 48;  // metres from each cloth point to the nearest hem or opening, along the cloth
    VEIL: f32 = 49;        // out: how much cloth lies over each skin point, 0 to 1
    CREASE: V = 51;        // out: the way each cloth point is squeezed, see `crease`; w: the hem above it, see `edges`
    STRUT: Far = 53;       // from each hem to the cloth a little further in; `most` is how close they may come
    PIN: Pin = 54;
    LEGS: Limb = 55;       // the thighs, left and right, from the crotch down, for clothes that go round both
    WEB: Web = 56;
    HEMS: [f32; 2] = 52;   // out: for each skin point how far off the nearest hem is and how high it stands, see `edges`
    JOINTS_DRAWN: f32 = 50; // the joints as the page draws them; in JOINTS the arms are turned clear of the trunk, see clear.js. Empty: the same
    WEIGH: f32 = 40;       // share of a point's inertia that also has weight; tight bands carry some that has none, to keep them calm
}
const ROOMS: usize = 57;
static mut ROOM: [(*mut u8, usize); ROOMS] = [(core::ptr::null_mut(), 0); ROOMS];

struct Own { skin_was: Vec<V>, skin_base: Vec<V>, was: Vec<V>, near: Vec<f32>, wide: Vec<f32>, spare: Vec<f32>, load: Vec<V>, press: Vec<V>, felt: Vec<V>, blend: Vec<V>, stir: Vec<V>, went: Vec<V>, home: Vec<V>, hollow: Vec<f32>, air: Vec<V>, limb_was: Vec<Limb>, legs_was: Vec<Limb>, hold: Vec<u32>, shut: Vec<bool>, tuck: Vec<f32>, spun: Vec<f32>, snug: Vec<bool>, apart: Vec<f32>, met: Vec<u32>, pull: Vec<f32>, slips: Vec<bool>, long: Vec<Far>, sides: Vec<[f32; 3]>, nearest: Vec<f32>, seen: Vec<u32>, there: Vec<V>, core: Vec<(u32, u32)>, close: Vec<(u32, u32)>, light: Vec<f32>, grab_was: V, ticks: u32,
    tri4: Vec<Tri4>, tri1: Vec<Tri>, fold4: Vec<Fold4>, fold1: Vec<Fold>, far4: Vec<Far4>, far1: Vec<Far>, rests: Vec<Close>, lead: Vec<u32> }
static mut OWN: Option<Own> = None;

#[no_mangle]
pub extern "C" fn room(id: usize, count: usize) -> *mut u8 {
    unsafe {
        let size = size_of_room(id);
        let (old, n) = ROOM[id];
        if n > 0 { dealloc(old, Layout::from_size_align(n * size, 16).unwrap()) }
        ROOM[id] = if count > 0 { (alloc_zeroed(Layout::from_size_align(count * size, 16).unwrap()), count) } else { (core::ptr::null_mut(), 0) };
        ROOM[id].0
    }
}
#[inline(always)]
fn of<T>(id: usize) -> &'static mut [T] {
    unsafe {
        let (p, n) = ROOM[id];
        if n == 0 { &mut [] } else { core::slice::from_raw_parts_mut(p as *mut T, n) }
    }
}
fn own() -> &'static mut Own { unsafe { OWN.as_mut().unwrap() } }

// ---- knobs ------------------------------------------------------------------------------------------------------------------
macro_rules! knobs { ($($name:ident = $id:expr;)*) => { $(#[allow(dead_code)] const $name: usize = $id;)* } }
knobs! {
    PACE = 0;       // small steps in this frame
    GRAVITY = 1;
    DRAG = 2;       // share of its speed cloth loses in a second, beside the air
    RUB = 3;        // how much of each point's friction counts, 1 is all of it
    AIR_PUSH = 4;   // half the air's density times the drag of a flat sheet
    SEW = 5;        // how much of each stitch's gap is still open, 1 to 0
    THIN = 6;       // how much of the way to the slim figure the body is drawn in, 0 to 1
    CLING = 7;      // pull of wet cloth to skin, metres a second squared
    GRAB_X = 8; GRAB_Y = 9; GRAB_Z = 10; GRAB_SOFT = 11;
    AIR_X = 12; AIR_Y = 13; AIR_Z = 14; AIR_GAP = 15;
    AIR_NX = 16; AIR_NY = 17; AIR_NZ = 18; CALM = 19;
    DENT_RATE = 20; // how much of the way to its rest the flesh goes in a frame at 60 a second
    SWELL = 21;     // how much of what is pressed in comes up beside it
    FLOOR = 22;
    TOP_SPEED = 23;
    SOAK = 24;      // kilograms of water a square metre holds
    LAYER_RUB = 25;
    FIRM = 26;      // pascals at which flesh stops giving
    WALK = 27;      // how far over the skin a hold may walk each time `frame` looks; 0 if the caller has seen to it with `walk`
    MEET_X = 28; MEET_Z = 29; // the air that comes towards a body that walks on the spot, metres a second: the way the floor goes under it
    PUSH_X = 30; PUSH_Z = 31; // how much faster that gets, metres a second squared: she sets off, and everything loose is left behind a little
    // What is sat on: a block on the floor. How high it is, where its front is, its middle from side to side, how wide and how deep. 0 high: none
    SEAT = 32; SEAT_FRONT = 33; SEAT_X = 34; SEAT_WIDE = 35; SEAT_DEEP = 36; SEAT_YAW = 37;
}

#[no_mangle]
pub extern "C" fn ready() {
    use core::array::from_fn;
    let (n, s) = (of::<V>(AT).len(), of::<V>(SKIN_REST).len());
    let (tri, fold, far) = (of::<Tri>(TRI), of::<Fold>(FOLD), of::<Far>(FAR));
    let ((gt, rt), (gf, rf), (gs, rs)) = (fours(tri.len(), |r| tri[r].v), fours(fold.len(), |r| fold[r].v), fours(far.len(), |r| [far[r].a, far[r].b]));
    let own = Own {
        skin_was: vec![V::all(0.0); s], skin_base: vec![V::all(0.0); s], was: of::<V>(AT).to_vec(),
        near: vec![0.0; s], wide: vec![0.0; s], spare: vec![0.0; s], load: vec![V::all(0.0); s], press: vec![V::all(0.0); s], felt: vec![V::all(0.0); s], blend: vec![V::all(0.0); s], stir: vec![V::all(0.0); s], went: vec![V::all(0.0); s], home: of::<V>(OWN_AT).to_vec(), hollow: vec![0.0; n],
        air: vec![V::all(0.0); n], limb_was: of::<Limb>(LIMB).to_vec(), legs_was: of::<Limb>(LEGS).to_vec(), hold: vec![0; n], shut: vec![false; s], tuck: vec![0.0; n], spun: vec![0.0; n.max(s)], snug: { let mut v = vec![false; n]; for t in of::<Taut>(TAUT).iter() { for i in t.tri.v { v[i as usize] = true } } v }, apart: vec![0.0; n], met: vec![0; n], pull: vec![0.0; n], slips: vec![false; n], long: Vec::with_capacity(1024), there: Vec::with_capacity(s), core: Vec::with_capacity(1024), close: Vec::with_capacity(4096), light: of::<f32>(LIGHT).to_vec(), grab_was: V::all(0.0), ticks: 0,
        tri4: gt.iter().map(|&g| Tri4 { v: from_fn(|a| g.map(|r| tri[r].v[a])), flat: from_fn(|a| beside(tri, g, |t| t.flat[a])), soft: from_fn(|a| beside(tri, g, |t| t.soft[a])), slack: beside(tri, g, |t| t.slack) }).collect(),
        fold4: gf.iter().map(|&g| Fold4 { v: from_fn(|a| g.map(|r| fold[r].v[a])), k: from_fn(|a| beside(fold, g, |f| f.k[a])), soft: beside(fold, g, |f| f.soft), most: beside(fold, g, |f| if f.most > 0.0 { f.most } else { 1e9 }) }).collect(),
        far4: gs.iter().map(|&g| Far4 { v: [g.map(|r| far[r].a), g.map(|r| far[r].b)], most: beside(far, g, |f| f.most) }).collect(),
        tri1: rt.iter().map(|&r| tri[r]).collect(), fold1: rf.iter().map(|&r| fold[r]).collect(), far1: rs.iter().map(|&r| far[r]).collect(),
        rests: Vec::with_capacity(of::<Touch>(TOUCH).len()), lead: vec![u32::MAX; n], nearest: vec![0.0; n.max(s)], seen: vec![0; n.max(s)],
        // One over the squared length of each side on the table: a triangle's two sides there are its thread numbers the other way round.
        sides: tri.iter().map(|t| {
            let ([p, q, r, s], len) = (t.flat, |u: f32, v: f32| 1.0 / (u * u + v * v));
            let d = 1.0 / (p * s - q * r);
            [len(s * d, r * d), len(q * d, p * d), len((s + q) * d, (r + p) * d)]
        }).collect(),
    };
    unsafe { OWN = Some(own) }
    face();
}

/// Start from dents that were found earlier, one number a skin point for the near field and one for the wide.
#[no_mangle]
pub extern "C" fn dented() -> *mut f32 { own().near.as_mut_ptr() }
#[no_mangle]
pub extern "C" fn swollen() -> *mut f32 { own().wide.as_mut_ptr() }

/// Put the skin where the joints have it. `fresh` forgets where it was, so nothing is flung by a jump.
#[no_mangle]
pub extern "C" fn pose(fresh: u32) {
    let o = own();
    let (at, faces) = (of::<V>(SKIN_AT), of::<V>(SKIN_FACES));
    o.skin_was.copy_from_slice(at);
    let joints: &[V] = unsafe { core::slice::from_raw_parts(ROOM[JOINTS].0 as *const V, ROOM[JOINTS].1 / 4) };
    let (rest, bone, weight, moved, broad) = (of::<V>(SKIN_REST), of::<[u32; 4]>(SKIN_BONE), of::<V>(SKIN_WEIGHT), of::<V>(SKIN_MOVED), of::<V>(SKIN_BROAD));
    let drawn: &[V] = unsafe { if ROOM[JOINTS_DRAWN].1 == 0 { &[] } else { core::slice::from_raw_parts(ROOM[JOINTS_DRAWN].0 as *const V, ROOM[JOINTS_DRAWN].1 / 4) } };
    let turned: Vec<bool> = (0..drawn.len() / 4).map(|j| (4 * j..4 * j + 4).any(|k| { let d = joints[k] - drawn[k]; d.dot(d) > 1e-12 })).collect();
    for i in 0..rest.len() {
        let (b, w, r) = (bone[i], weight[i], rest[i]);
        let ws = [w.x(), w.y(), w.z(), w.w()];
        let (mut c0, mut c1, mut c2, mut c3) = (V::all(0.0), V::all(0.0), V::all(0.0), V::all(0.0));
        for k in 0..4 {
            if ws[k] == 0.0 { continue }
            let j = 4 * b[k] as usize;
            c0 = c0 + joints[j] * ws[k];
            c1 = c1 + joints[j + 1] * ws[k];
            c2 = c2 + joints[j + 2] * ws[k];
            c3 = c3 + joints[j + 3] * ws[k];
        }
        let mut p = c0 * r.x() + c1 * r.y() + c2 * r.z() + c3;
        // Which way is broadly outwards here in this pose; kept in the faces' place until those are known.
        if !broad.is_empty() { let b = broad[i]; o.blend[i] = (c0 * b.x() + c1 * b.y() + c2 * b.z()).with_w(0.0).unit() }
        // The fourth number says which it is: 0 something added to the pose, 1 the whole position.
        if !moved.is_empty() {
            p = if moved[i].w() <= 0.5 { p + moved[i] }
                // Whole positions are of the body as drawn, so what the turn of an arm adds comes on top.
                else if (0..4).any(|k| ws[k] != 0.0 && turned.get(b[k] as usize) == Some(&true)) {
                    let [a, b, c, d] = blend(drawn, b, w);
                    moved[i] + p - (a * r.x() + b * r.y() + c * r.z() + d)
                } else { moved[i] }
        }
        o.skin_base[i] = p;
    }
    faces.fill(V::all(0.0));
    for f in of::<[u32; 4]>(SKIN_FACE).iter() {
        let v = f.map(|i| i as usize);
        let n = (o.skin_base[v[2]] - o.skin_base[v[0]]).cross(o.skin_base[v[3]] - o.skin_base[v[1]]);
        for i in v { faces[i] = faces[i] + n }
    }
    let (swell, thin) = (of::<f32>(KNOBS)[SWELL], of::<f32>(KNOBS)[THIN]);
    for i in 0..rest.len() {
        let n = faces[i].unit();
        faces[i] = n;
        o.shut[i] = !broad.is_empty() && n.dot(o.blend[i]) < SHUT;
        let dent = o.near[i] * (1.0 + swell) - o.wide[i] * swell;
        let p = o.skin_base[i] - n * dent;
        at[i] = if thin > 0.0 { p + of::<V>(SKIN_SLIM)[i] * thin } else { p }.with_w(dent);
    }
    if fresh != 0 { o.skin_was.copy_from_slice(at) }
}

#[inline(always)]
fn blend(joints: &[V], b: [u32; 4], w: V) -> [V; 4] {
    let ws = [w.x(), w.y(), w.z(), w.w()];
    let mut c = [V::all(0.0); 4];
    for k in 0..4 {
        if ws[k] == 0.0 { continue }
        let j = 4 * b[k] as usize;
        for a in 0..4 { c[a] = c[a] + joints[j + a] * ws[k] }
    }
    c
}

/// Put the cloth on from its resting space, in whatever pose the joints are now.
#[no_mangle]
pub extern "C" fn dress() {
    let joints: &[V] = unsafe { core::slice::from_raw_parts(ROOM[JOINTS].0 as *const V, ROOM[JOINTS].1 / 4) };
    let (at, faces, bone, weight, own, own_faces) = (of::<V>(AT), of::<V>(FACES), of::<[u32; 4]>(CLOTH_BONE), of::<V>(CLOTH_WEIGHT), of::<V>(OWN_AT), of::<V>(OWN_FACES));
    for i in 0..own.len() {
        let [a, b, c, d] = blend(joints, bone[i], weight[i]);
        let (p, n) = (own[i], own_faces[i]);
        at[i] = (a * p.x() + b * p.y() + c * p.z() + d).with_w(p.w());
        faces[i] = (a * n.x() + b * n.y() + c * n.z()).unit().with_w(n.w());
    }
}

/// What cloth lies over, for the picture: skin under a garment, and a garment under another. There whoever draws may take what is
/// beneath back a little, so that it never shows through. It follows the cloth, so a hem that rides up uncovers whole skin.
#[no_mangle]
pub extern "C" fn veil(dt: f32) {
    let o = own();
    let (x, skin, out, ring, touch) = (of::<V>(AT), of::<V>(SKIN_AT), of::<V>(SKIN_FACES), of::<[u32; 8]>(SKIN_RING), of::<Touch>(TOUCH));
    let (deep, veil, layer, near) = (of::<f32>(CLOTH_DEEP), of::<f32>(VEIL), of::<Layer>(LAYER), of::<[u32; 8]>(CLOTH_RING));
    if deep.is_empty() { return }
    // Evened out over the neighbours and in time. It may always come on faster than it goes: what cloth covers nobody sees jump.
    let settle = |now: &mut [f32], want: &[f32], spun: &mut [f32], ring: &[[u32; 8]], least: f32, on: f32| {
        let (up, down) = (1.0 - (-dt / on).exp(), 1.0 - (-dt / 0.035).exp());
        for i in 0..now.len() { spun[i] = (0.5 * want[i] + 0.0625 * ring[i].iter().map(|&k| want[k as usize]).sum::<f32>()).max(least * want[i]) }
        for i in 0..now.len() { let d = spun[i] - now[i]; now[i] += d * if d > 0.0 { up } else { down } }
    };
    if !veil.is_empty() {
        o.spare.fill(0.0);
        for t in touch.iter() {
            let (i, s) = (t.v as usize, t.s as usize);
            if t.mask & BESIDE != 0 || t.mask == 0 || o.light[i] == 0.0 || o.shut[s] { continue }
            let d = x[i] - skin[s];
            let high = d.dot(out[s]);
            // Skin far below loose cloth cannot show through it, and past an edge that stands off one sees some way in under it.
            let e = ((deep[i] - 0.005 - 3.5 * (high - 0.004).max(0.0)) / 0.030).clamp(0.0, 1.0);
            let v = e * e * (3.0 - 2.0 * e) * ((0.050 - high) / 0.020).clamp(0.0, 1.0);
            if v <= 0.0 || high < -0.06 || d.dot(d) - high * high > 9e-4 { continue }
            o.spare[s] = o.spare[s].max(v);
            for &k in &ring[s] { let k = k as usize; o.spare[k] = o.spare[k].max(v) }
        }
        // Skin is taken back along its own direction. In a crease that may lead outwards, and it would come through the cloth.
        settle(veil, &o.spare, &mut o.spun, ring, 0.0, 0.02);
        for s in 0..veil.len() { veil[s] = veil[s].min(((out[s].dot(o.blend[s]) - 0.15) / 0.35).clamp(0.0, 1.0)) }
    }
    if !layer.is_empty() {
        o.apart.fill(0.0);
        for l in layer.iter() {
            let (i, j) = (l.v as usize, l.s as usize);
            if l.back == 0 || o.light[i] == 0.0 || o.light[j] == 0.0 { continue }
            if let Some((m, high, inside)) = over(l, x, of(FACES), &o.blend, &o.hold, of(RIM), near) {
                let need = (CLEAR - high) / m.dot(o.blend[o.hold[j] as usize]).max(0.5);
                o.apart[j] = need.clamp(0.0, 0.025) * ((deep[i] + inside) / 0.006).clamp(0.0, 1.0);
            }
        }
        settle(&mut o.tuck, &o.apart, &mut o.spun, near, 1.0, 1e-4);
    }
}
/// How far below the garment above a garment is drawn, at least, in metres.
const CLEAR: f32 = 0.006;

/// Where two garments lie over each other: the way out, how high the upper point is over the lower, and how much further inside the
/// upper garment's edge the lower point lies than the upper one. None where one of them has ended.
fn over(l: &Layer, x: &[V], faces: &[V], out: &[V], hold: &[u32], rim: &[u32], ring: &[[u32; 8]]) -> Option<(V, f32, f32)> {
    let (i, j) = (l.v as usize, l.s as usize);
    // Outwards is what the skin beneath the lower one says. A sleeve that hangs behind the hip has the inside of an arm for its skin.
    let (up, flat) = (out[hold[j] as usize], faces[if l.back == 0 { j } else { i }]);
    let d = x[i] - x[j];
    // On a slope the cloth itself says it better than the body does. In a pleat it faces sideways, and would be pushed along the body.
    let share = ((flat.dot(up) - 0.55) * 4.0).clamp(0.0, 1.0);
    let m = if share >= 1.0 { flat } else { (flat * share + up * (1.0 - share)).with_w(0.0).unit() };
    let high = d.dot(m);
    if high < l.gap.min(0.0) - 0.1 { return None }
    let side = d - m * high;
    if side.dot(side) > 9e-4 { return None }
    // Past the edge of the cloth that says which way is up there is nothing to rest on.
    let (e, away) = if l.back == 0 { (j, side) } else { (i, side * -1.0) };
    let mut inside = 0.0;
    if rim[e] != 0 {
        inside = away.dot((x[ring[e][0] as usize] - x[e]).unit());
        if inside < 0.0 && side.dot(side) > 2.5e-5 { return None }
    }
    Some((m, high, inside))
}

/// The way back. A blend of turns is not quite a turn, so its true inverse is used. The fourth numbers are for the picture:
/// how wet each point is, and how deep it lies in a fold (0 flat, towards 1 at the bottom of a crease, below 0 on a ridge). That is evened out over the
/// neighbours: where a tight fold runs through itself its bottom lies open, and one point alone would be a black patch there that looks like a hole.
#[no_mangle]
pub extern "C" fn undress() {
    let joints: &[V] = unsafe { core::slice::from_raw_parts(ROOM[JOINTS].0 as *const V, ROOM[JOINTS].1 / 4) };
    let (at, faces, bone, weight, own_at, own_faces) = (of::<V>(AT), of::<V>(FACES), of::<[u32; 4]>(CLOTH_BONE), of::<V>(CLOTH_WEIGHT), of::<V>(OWN_AT), of::<V>(OWN_FACES));
    let (ring, wet) = (of::<[u32; 8]>(CLOTH_RING), of::<f32>(WET));
    let o = own();
    for i in 0..own_at.len() {
        let [a, b, c, d] = blend(joints, bone[i], weight[i]);
        let (mut n, mut way, mut all) = (faces[i] * 2.0, V::all(0.0), 1e-6);
        for &k in &ring[i] { let e = at[k as usize] - at[i]; way = way + e; all += e.length(); n = n + faces[k as usize] }
        let n = n.unit();
        let deep = way.dot(n) / all;
        let (r, s, t) = (b.cross(c), c.cross(a), a.cross(b));
        let k = 1.0 / a.dot(r);
        let back = |p: V| V::new(r.dot(p) * k, s.dot(p) * k, t.dot(p) * k, wet[i]);
        let p = at[i] - d;
        o.home[i] = back(p);
        own_at[i] = if o.tuck[i] > 0.0 { back(p - o.blend[o.hold[i] as usize] * o.tuck[i]) } else { o.home[i] };
        own_faces[i] = V::new(r.dot(n), s.dot(n), t.dot(n), 0.0).unit().with_w(deep);
    }
    for (h, f) in o.hollow.iter_mut().zip(own_faces.iter()) { *h = f.w() }
    for i in 0..own_at.len() {
        own_faces[i] = own_faces[i].with_w(ring[i].iter().map(|&k| o.hollow[k as usize]).sum::<f32>() * 0.08 + o.hollow[i] * 0.36);
    }
}

/// For whoever draws. The solver saw the body a frame or more ago, and with its arms held clear of the trunk; the picture has them where the skeleton
/// has them now, which may be well inside it. Cloth that hangs between the two then comes out long in the armpits, and it shows in its threads. Here
/// it gives way to its neighbours until no thread is longer than FAR says. There the last column is the greatest length once more, squared.
#[no_mangle]
pub extern "C" fn relax() {
    let (x, far) = (of::<V>(AT), of::<Far>(FAR));
    let long = unsafe { &mut *core::ptr::addr_of_mut!(LONG) };
    // Most pictures need none of this or a few rounds; an arm coming down fast into the trunk needs some 300.
    for _ in 0..10 {
        long.clear();
        let mut over = false;
        for f in far.iter() {
            let d = x[f.b as usize].from(x[f.a as usize]);
            let l = d.dot(d);
            if l > 0.85 * f.square { long.push(*f); over |= l > f.square }
        }
        if !over { return }
        for round in 0..60 {
            let mut any = false;
            for r in 0..long.len() {
                let f = long[if round & 1 == 0 { r } else { long.len() - 1 - r }];
                let (a, b) = (f.a as usize, f.b as usize);
                let d = x[b].from(x[a]);
                let q = d.dot(d);
                if q <= f.square { continue }
                any = true;
                let l = q.sqrt();
                let d = d * (0.65 * (l - 0.98 * f.most) / l); // a little more than half each, so that a long row gives way in fewer rounds
                x[a] = x[a] + d;
                x[b] = x[b] - d;
            }
            if !any { break }
        }
    }
}
static mut LONG: Vec<Far> = Vec::new();

/// Also for whoever draws. A tuck tighter than the points lie apart runs through itself, and shows as a lens with sharp ends, as if the cloth were cut there. Where
/// neighbours face opposite ways, the points round about give way to theirs until only a shallow crease is left. The solver knows nothing of it.
#[no_mangle]
pub extern "C" fn unfold() {
    let (x, faces, ring, rim) = (of::<V>(AT), of::<V>(FACES), of::<[u32; 8]>(CLOTH_RING), of::<u32>(RIM));
    if ring.len() != x.len() { return }
    let (much, next, list) = unsafe { &mut *core::ptr::addr_of_mut!(TIGHT) };
    much.clear();
    let mut any = false;
    for i in 0..x.len() {
        let least = ring[i].iter().fold(1.0f32, |l, &k| l.min(faces[i].dot(faces[k as usize])));
        let t = ((0.15 - least) * 1.6).clamp(0.0, 1.0); // from a right angle on, wholly from 120 degrees
        any |= t > 0.0;
        much.push(t);
    }
    if !any { return }
    for _ in 0..3 {
        next.clear();
        next.extend((0..x.len()).map(|i| much[i].max(0.8 * ring[i].iter().fold(0.0f32, |m, &k| m.max(much[k as usize])))));
        core::mem::swap(much, next);
    }
    list.clear();
    list.extend((0..x.len() as u32).filter(|&i| much[i as usize] > 0.02 && rim.get(i as usize).is_none_or(|&r| r == 0)));
    for round in 0..8 {
        for r in 0..list.len() {
            let i = list[if round & 1 == 0 { r } else { list.len() - 1 - r }] as usize;
            let (mut s, mut n) = (V::all(0.0), V::all(0.0));
            // The layer in the middle of a tuck faces inwards, and the mean of all three may face nowhere. So which way a crease faces is said by the cloth round it.
            for &k in &ring[i] { let k = k as usize; s = s + x[k]; n = n + faces[k].with_w(0.0) * (1.02 - much[k]) }
            let w = 0.5 * much[i];
            let wet = x[i].w();
            x[i] = (x[i] * (1.0 - w) + s * (w / 8.0)).with_w(wet);
            let (f, l) = (faces[i], n.length());
            if l > 1e-3 { faces[i] = (f * (1.0 - much[i]) + n * (much[i] / l)).with_w(f.w()) }
        }
    }
    for &i in list.iter() { let f = faces[i as usize]; if f.with_w(0.0).length() > 1e-3 { faces[i as usize] = f.with_w(0.0).unit().with_w(f.w()) } }
}
static mut TIGHT: (Vec<f32>, Vec<f32>, Vec<u32>) = (Vec::new(), Vec::new(), Vec::new());

/// The cloth in the body's resting space, before one garment is drawn in under another.
#[no_mangle]
pub extern "C" fn home() -> *const V { own().home.as_ptr() }

/// How far cloth would have to follow the skin under it since the last pose, at most, in metres.
#[no_mangle]
pub extern "C" fn reach() -> f32 {
    let (o, skin) = (own(), of::<V>(SKIN_AT));
    of::<Touch>(TOUCH).iter().map(|t| { let d = (skin[t.s as usize] - o.skin_was[t.s as usize]).with_w(0.0); d.dot(d) }).fold(0.0, f32::max).sqrt()
}

/// For time the small steps cannot cover: the cloth rides along with the body for `part` of the way from the last pose to this one.
/// `frame` gets the rest, `left` seconds of it. Comes between `pose` and `walk`.
#[no_mangle]
pub extern "C" fn carry(part: f32, left: f32) {
    let joints: &[V] = unsafe { core::slice::from_raw_parts(ROOM[JOINTS].0 as *const V, ROOM[JOINTS].1 / 4) };
    let (at, speed, bone, weight, skin, limb) = (of::<V>(AT), of::<V>(SPEED), of::<[u32; 4]>(CLOTH_BONE), of::<V>(CLOTH_WEIGHT), of::<V>(SKIN_AT), of::<Limb>(LIMB));
    let o = own();
    let rate = (1.0 - part) / left.max(1e-4);
    for i in 0..at.len() {
        let [a, b, c, d] = blend(joints, bone[i], weight[i]);
        let p = o.home[i];
        let go = a * p.x() + b * p.y() + c * p.z() + d - at[i];
        at[i] = (at[i] + go * part).with_w(at[i].w());
        // Its own swing goes on as if no time had passed; what is new is the body's change of speed.
        let s = o.hold[i] as usize;
        speed[i] = speed[i] + ((skin[s] - o.skin_was[s]) * rate - o.went[s]).with_w(0.0) * part;
    }
    for ((went, was), now) in o.went.iter_mut().zip(&o.skin_was).zip(skin.iter()) { *went = *went + ((*now - *was) * rate - *went).with_w(0.0) * part }
    for (was, now) in o.skin_was.iter_mut().zip(skin.iter()) { *was = *was + (*now - *was) * part }
    for (was, now) in o.limb_was.iter_mut().zip(limb.iter()).chain(o.legs_was.iter_mut().zip(of::<Limb>(LEGS).iter())) {
        for k in 0..4 { was.a[k] += (now.a[k] - was.a[k]) * part; was.b[k] += (now.b[k] - was.b[k]) * part }
    }
}

/// Every cloth point moves its hold to the nearest skin point it can walk to.
#[no_mangle]
pub extern "C" fn walk(most: u32) { walk_on(own(), of::<V>(SKIN_AT), most) }

fn walk_on(o: &mut Own, skin: &[V], most: u32) {
    let (x, ring, mask, face) = (of::<V>(AT), of::<[u32; 8]>(SKIN_RING), of::<u32>(SKIN_MASK), of::<V>(SKIN_FACES));
    o.apart.fill(f32::MAX);
    let (touch, beside) = (of::<Touch>(TOUCH), of::<[u32; 8]>(TOUCH_RING));
    for r in 0..touch.len() {
        let mut t = touch[r];
        let p = x[t.v as usize];
        let off = |s: usize| { let d = p - skin[s]; d.dot(d) };
        let open = |s: usize| face[s].dot(o.blend[s]);
        // The way over the skin can be blocked by a fold. Cloth points next to this one may have found the skin beneath already.
        let (d, m) = (p - skin[t.s as usize], face[t.s as usize]);
        let (mut l, high) = (d.dot(d), d.dot(m));
        if !beside.is_empty() && l - high * high > 1e-4 {
            for &q in &beside[r] {
                let s = touch[q as usize].s as usize;
                let k = off(s);
                if k < l && mask[s] & t.mask != 0 && !o.shut[s] && (k < 4.9e-3 || (p - skin[s]).dot(face[s]) > -0.2 * k.sqrt()) { l = k; t.s = s as u32 }
            }
        }
        // Skin that faces away from cloth some way off is the inside of a fold or the far side of the body. Cloth that has sunk in
        // may still walk, over skin that turns gently, or it would never find the way out.
        let had = face[t.s as usize];
        let sees = |s: usize| { if o.shut[s] { return false } let d = p - skin[s]; let l = d.dot(d); l < 4e-4 || d.dot(face[s]) > -0.2 * l.sqrt() || (l < 4.9e-3 && had.dot(face[s]) > 0.35) };
        // Skin that has just gone into a fold passes the cloth on to whatever is still outside, however far that is.
        for _ in 0..most {
            if !o.shut[t.s as usize] { break }
            let near = ring[t.s as usize].iter().copied().filter(|&k| mask[k as usize] & t.mask != 0);
            let out = near.clone().filter(|&k| !o.shut[k as usize]).min_by(|&a, &b| off(a as usize).total_cmp(&off(b as usize)));
            let Some(k) = out.or_else(|| near.max_by(|&a, &b| open(a as usize).total_cmp(&open(b as usize)))) else { break };
            t.s = k;
        }
        // It stays where it is until another skin point is clearly nearer. Two that are about as near would otherwise take turns, and the
        // cloth between them would never come to rest.
        let to = descend(p, t.s, skin, ring, most, |s| mask[s] & t.mask != 0 && sees(s));
        if off(to as usize) < STAY * off(t.s as usize) || !sees(t.s as usize) { t.s = to }
        touch[r].s = t.s;
        // A point may hold on to several parts, such as belly and thigh. The nearest says which way is out.
        let d = p - skin[t.s as usize];
        let l = d.dot(d) + if o.shut[t.s as usize] { 1.0 } else { 0.0 };
        if t.mask & BESIDE == 0 && l < o.apart[t.v as usize] { o.apart[t.v as usize] = l; o.hold[t.v as usize] = t.s }
    }
    let ring = of::<[u32; 8]>(CLOTH_RING);
    for l in of::<Layer>(LAYER).iter_mut() {
        let (p, had) = if l.back == 0 { (x[l.v as usize], l.s) } else { (x[l.s as usize], l.v) };
        let to = descend(p, had, x, ring, most, |_| true);
        let off = |k: u32| { let d = p - x[k as usize]; d.dot(d) };
        if off(to) < STAY * off(had) { if l.back == 0 { l.s = to } else { l.v = to } }
    }
}
#[inline(always)]
fn descend(p: V, from: u32, at: &[V], ring: &[[u32; 8]], most: u32, may: impl Fn(usize) -> bool) -> u32 {
    let (mut s, d) = (from, at[from as usize] - p);
    let mut best = d.dot(d);
    for _ in 0..most {
        let here = s;
        for &k in &ring[here as usize] {
            let d = at[k as usize] - p;
            let l = d.dot(d);
            if l < best && may(k as usize) { best = l; s = k }
        }
        if s == here { break }
    }
    s
}

/// The way each cloth point faces, and how far the loose threads around it are pulled (their length over that on the table, squared).
#[no_mangle]
pub extern "C" fn face() {
    let o = own();
    let (x, n, pull) = (of::<V>(AT), of::<V>(FACES), &mut o.pull);
    n.fill(V::all(0.0));
    pull.fill(0.0);
    o.long.clear();
    let loose = of::<Tri>(TRI);
    for (k, t) in loose.iter().chain(of::<Taut>(TAUT).iter().map(|t| &t.tri)).enumerate() {
        let v = t.v.map(|i| i as usize);
        let (a, b, c) = (x[v[0]], x[v[1]], x[v[2]]);
        let (e, f) = (b - a, c - a);
        let m = e.cross(f);
        for i in v { n[i] = n[i] + m }
        if let Some(cut) = o.sides.get(k) {
            for (i, j, d, cut) in [(0, 1, e, cut[0]), (0, 2, f, cut[1]), (1, 2, f - e, cut[2])] {
                let l = d.dot(d) * cut; // over what it was cut, squared
                if l < PULLED { continue }
                o.long.push(Far { a: t.v[i], b: t.v[j], most: LENGTH / cut.sqrt(), square: 0.0 });
                for i in [v[i], v[j]] { if l > pull[i] { pull[i] = l } }
            }
        }
    }
    for v in n.iter_mut() { *v = v.unit() }
}

fn gust(x: V, k: &[f32], air: &[V]) -> V {
    let (nx, ny, nz) = (k[AIR_NX] as usize, k[AIR_NY] as usize, k[AIR_NZ] as usize);
    let q = (x - V::new(k[AIR_X], k[AIR_Y], k[AIR_Z], 0.0)) * (1.0 / k[AIR_GAP]);
    let q = q.max(V::all(0.0)).min(V::new(nx as f32 - 1.001, ny as f32 - 1.001, nz as f32 - 1.001, 0.0));
    let (i, j, l) = (q.x() as usize, q.y() as usize, q.z() as usize);
    let (a, b, c) = (q.x() - i as f32, q.y() - j as f32, q.z() - l as f32);
    let at = |i: usize, j: usize, l: usize| air[(l * ny + j) * nx + i];
    let row = |j: usize, l: usize| at(i, j, l) * (1.0 - a) + at(i + 1, j, l) * a;
    let sheet = |l: usize| row(j, l) * (1.0 - b) + row(j + 1, l) * b;
    sheet(l) * (1.0 - c) + sheet(l + 1) * c
}


/// In the horizontal plane the front edge defines the seat. The
/// cloth moves in world axes even when the actor has turned.
struct Seat {
    origin: V, forward: V, right: V,
    high: f32, half_width: f32, depth: f32,
}

impl Seat {
    fn new(k: &[f32]) -> Self {
        let (s,c) = k[SEAT_YAW].sin_cos();
        Self {
            origin: V::new(k[SEAT_X], 0.0, k[SEAT_FRONT], 0.0),
            forward: V::new(s, 0.0, c, 0.0),
            right: V::new(c, 0.0, -s, 0.0),
            high: k[SEAT], half_width: k[SEAT_WIDE]*0.5, depth: k[SEAT_DEEP],
        }
    }

    fn contact(&self, p: V) -> Option<(f32, f32)> {
        let to = self.origin.from(p);
        let up = self.high + SEAT_GAP - p.y();
        let fore = self.forward.dot(to) + SEAT_GAP;
        if up <= 0.0 || fore <= 0.0 || fore > self.depth || self.right.dot(to).abs() > self.half_width {
            return None;
        }
        Some((up, fore))
    }

    fn front(&self, p: V) -> V {
        p + self.forward * (self.forward.dot(self.origin.from(p)) + SEAT_GAP)
    }
}

#[cfg(test)]
mod seat_tests {
    use super::*;

    #[test]
    fn seat_contacts_are_invariant_to_a_change_of_heading() {
        for angle in [0.0, std::f32::consts::FRAC_PI_2, -1.32, 2.91] {
            let mut k = [0f32; 48];
            k[SEAT] = 0.43;
            k[SEAT_X] = -0.07;
            k[SEAT_FRONT] = 0.11;
            k[SEAT_YAW] = angle;
            k[SEAT_WIDE] = 0.34;
            k[SEAT_DEEP] = 0.31;
            let block = Seat::new(&k);
            let world = |x: f32, y: f32, z: f32| {
                let (s,c) = angle.sin_cos();
                V::new(k[SEAT_X]+x*c+z*s, y, k[SEAT_FRONT]-x*s+z*c, 1.0)
            };
            for &(x,y,z) in &[(0.18,0.41,-0.01),(-0.2,0.41,-0.23),(0.0,0.4,-0.34),
                              (0.0,0.48,-0.01),(0.0,0.4,0.04)] {
                assert!(block.contact(world(x,y,z)).is_none());
            }
            let (up,fore) = block.contact(world(0.1,0.42,-0.24)).unwrap();
            assert!(up < fore && (up - 0.01 - SEAT_GAP).abs() < 1e-6);
            let p = world(-0.07,0.39,-0.013);
            let (up,fore) = block.contact(p).unwrap();
            assert!(up > fore);
            let corrected = block.front(p);
            let history = block.front(world(-0.04,0.41,-0.007));
            // No forward velocity from the correction. Preserve the tangent.
            assert!(corrected.from(world(-0.07,0.39,SEAT_GAP)).length() < 1e-6);
            assert!(history.from(world(-0.04,0.41,SEAT_GAP)).length() < 1e-6);
            assert_eq!(corrected.w(), 1.0);
        }
    }
}

/// One frame: `dt` seconds from the last skin pose to the present one.
#[no_mangle]
pub extern "C" fn frame(dt: f32) {
    let o = own();
    let k: &[f32] = of(KNOBS);
    let (x, v, wet, faces) = (of::<V>(AT), of::<V>(SPEED), of::<f32>(WET), of::<V>(FACES));
    let (skin, out, touch) = (of::<V>(SKIN_AT), of::<V>(SKIN_FACES), of::<Touch>(TOUCH));
    let (stitch, limb, tag) = (of::<Stitch>(STITCH), of::<Limb>(LIMB), of::<u32>(TAG));
    let (taut, weigh, strut) = (of::<Taut>(TAUT), of::<f32>(WEIGH), of::<Far>(STRUT));
    let (legs, web) = (of::<Limb>(LEGS), of::<Web>(WEB));
    let (layer, rim, ring, dry, heft) = (of::<Layer>(LAYER), of::<u32>(RIM), of::<[u32; 8]>(CLOTH_RING), of::<f32>(LIGHT), of::<f32>(HEFT));
    let n = x.len();
    let steps = k[PACE].max(1.0) as u32;
    let h = dt / steps as f32;
    let hh = h * h;
    let part = 1.0 / steps as f32;

    // Water is weight, and still air near the skin goes along with it.
    for i in 0..n { o.light[i] = dry[i] / (1.0 + k[SOAK] * wet[i] * heft[i] * dry[i]); x[i] = x[i].with_w(o.light[i]) }
    // Pins of a garment that is not worn just now hold nothing.
    let pins: Vec<Pin> = of::<Pin>(PIN).iter().filter(|p| dry[p.v as usize] > 0.0).copied().collect();
    for p in &pins { let i = p.v as usize; o.light[i] = 0.0; x[i] = x[i].with_w(0.0) }
    let calm = k[CALM] != 0.0;
    let meet = V::new(k[MEET_X], 0.0, k[MEET_Z], 0.0);
    if !calm { for i in 0..n { o.air[i] = gust(x[i], k, of(AIR)) + meet } } else { o.air.fill(meet) }
    for t in touch.iter() {
        let i = t.v as usize;
        let (p, m, s) = (x[i], out[t.s as usize], t.s as usize);
        let off = (p - skin[s]).dot(m).max(0.0);
        // Behind the body, and close to it, the wind is slack.
        let lee = m.dot(o.air[i].unit()).max(0.0);
        let near = 1.0 / (1.0 + (off / 0.06) * (off / 0.06));
        let hold = 0.8 * near * lee;
        let still = (1.0 / (1.0 + (off / 0.012) * (off / 0.012))) * 0.7;
        let going = (skin[s] - o.skin_was[s]) * (1.0 / dt.max(1e-4));
        o.air[i] = o.air[i] * (1.0 - hold) * (1.0 - still) + going * still;
    }
    let push: Vec<f32> = (0..n).map(|i| k[AIR_PUSH] * heft[i] * o.light[i] * h).collect();
    let keep = (-k[DRAG] * h).exp();
    let fall = V::new(k[PUSH_X] * h, -k[GRAVITY] * h, k[PUSH_Z] * h, 0.0);
    // Loose cloth carries inertia that weighs nothing, for the air that moves with it. At rest that spares the threads, but cloth that slides or
    // drops moves little air: with only part of its weight a shirt would float up over the hips in a walk. So it weighs more the faster it goes.
    let falls: Vec<f32> = (0..n).map(|i| {
        let still = if weigh.is_empty() { 1.0 } else { weigh[i] };
        if o.snug[i] { return still } // a tight strip is held by its pull, and carries inertia only to keep calm
        let go = (v[i] - o.went[o.hold[i] as usize]).with_w(0.0);
        still + (1.0 - still) * ((go - faces[i] * go.dot(faces[i])).length() / SWIFT).min(1.0)
    }).collect();
    // That air is the air beside the body and under the cloth, and it goes where the body goes. So its share of a point's inertia is given the
    // body's change of speed. Left standing in the room, a shirt would stay behind each time the chest slows down or speeds up in a walk, and stand
    // off the belly like a balloon, for which litres of air would have to come in under the hem within a quarter of a second.
    let turn: Vec<V> = (0..n).map(|i| {
        let s = o.hold[i] as usize;
        ((skin[s] - o.skin_was[s]) * (1.0 / dt.max(1e-4)) - o.went[s]).with_w(0.0)
    }).collect();
    // Square to the sheet the air holds it at any speed; only what slides along the sheet leaves it behind.
    let drawn_on: Vec<V> = (0..n).map(|i| {
        let still = if weigh.is_empty() { 1.0 } else { weigh[i] };
        let body = match ring.get(i) { Some(near) => near.iter().fold(turn[i] * 2.0, |s, &q| s + turn[q as usize]) * (0.1 * part), None => turn[i] * part }; // pieces that are still being sewn have no neighbours yet
        let (along, square) = (fall * falls[i] + body * (1.0 - falls[i]), fall * still + body * (1.0 - still));
        along + faces[i] * (square - along).dot(faces[i])
    }).collect();
    let top = k[TOP_SPEED];
    o.load.fill(V::all(0.0));
    let pressed = of::<f32>(PRESSED);
    pressed.fill(0.0);
    let grab = of::<V>(GRAB);
    let finger = V::new(k[GRAB_X], k[GRAB_Y], k[GRAB_Z], 0.0);
    let light = core::mem::take(&mut o.light); // put back below
    let w = &light[..];
    let (rub, grip) = (k[RUB], of::<f32>(GRIP));
    let stick = if grip.len() >= 2 * n { &grip[n..] } else { &grip[..] };
    let stamp = o.ticks;

    for i in 0..n { o.slips[i] = o.pull[i] > if o.slips[i] { EASED } else { CAUGHT } }
    let caught = core::mem::take(&mut o.slips);
    let slips = &caught[..];

    // Which points each limb may meet in this frame.
    o.close.clear();
    o.core.clear();
    for (j, (l, was)) in limb.iter().zip(&o.limb_was).enumerate() {
        let most = l.a[3].max(l.b[3]);
        if most <= 0.0 { continue }
        let end = |e: &[f32; 4]| V::new(e[0], e[1], e[2], 0.0);
        let (lo, hi) = (end(&l.a).min(end(&l.b)).min(end(&was.a)).min(end(&was.b)), end(&l.a).max(end(&l.b)).max(end(&was.a)).max(end(&was.b)));
        let (lo, hi) = (lo - V::all(most + 0.06), hi + V::all(most + 0.06));
        let (root, arm) = (j >= 6, if j >= 6 { 3 * (j - 6) } else { j });
        for i in 0..n {
            let worn = tag[i] >> arm & 1 == 0;
            if worn && arm % 3 != 0 || root && !worn || w[i] == 0.0 || slips[i] { continue }
            let p = x[i];
            if p.x() < lo.x() || p.x() > hi.x() || p.y() < lo.y() || p.y() > hi.y() || p.z() < lo.z() || p.z() > hi.z() { continue }
            if worn { o.core.push((i as u32, j as u32)) } else { o.close.push((i as u32, j as u32)) }
        }
    }

    // A limb in a run goes further in a frame than the skin is flat, and its cloth would still hold the skin that was there before: the limb
    // would pass through. So the points look for their skin anew each time the body has moved this far.
    let far = touch.iter().map(|t| { let d = (skin[t.s as usize] - o.skin_was[t.s as usize]).with_w(0.0); d.dot(d) }).fold(0.0, f32::max).sqrt();
    let looks = ((far / NEAR).ceil() as u32).clamp(1, MOST_LOOKS.min(steps));
    let mut done = 0;
  for look in 1..=looks {
    let (before, upto) = (done, steps * look / looks);
    let (since, time) = (before as f32 * part, (upto - before) as f32 * h);
    done = upto;
    if looks > 1 {
        let u = upto as f32 * part;
        let mut there = core::mem::take(&mut o.there);
        there.clear();
        there.extend(o.skin_was.iter().zip(skin.iter()).map(|(a, b)| *a + (*b - *a) * u));
        walk_on(o, &there, (k[WALK] as u32).max(3));
        o.there = there;
    } else if k[WALK] > 0.0 { walk_on(o, skin, k[WALK] as u32) }

    // Which holds matter now: a point well clear of its skin, and not about to land on it, is left alone.
    o.rests.clear();
    for t in touch.iter() {
        let (i, s) = (t.v as usize, t.s as usize);
        if w[i] == 0.0 || o.shut[s] || slips[i] { continue }
        // Another part of the body that has gone into the one this cloth is worn on has no say here. A breast that an arm lies against would push the
        // sleeve through its own arm and out on the far side.
        if t.mask & BESIDE != 0 {
            let own = o.hold[i] as usize;
            if (skin[s] - skin[own]).with_w(0.0).dot(out[own]) < 0.0 { continue }
        }
        let (m, all) = (out[s], (skin[s] - o.skin_was[s]).with_w(0.0));
        let high = (x[i] - o.skin_was[s] - all * since).dot(m);
        let after = high + (v[i] * time - all * (time / dt)).dot(m);
        if high.min(after) > t.gap + 0.02 { continue }
        if t.mask & BESIDE == 0 && o.hold[i] == t.s { o.lead[i] = o.rests.len() as u32 }
        o.rests.push(Close { i: t.v, s: t.s, gap: t.gap, beside: t.mask & BESIDE, p: skin[s].with_w(0.0), m, go: all * part });
    }
    // Where two parts of the body overlap, such as arm and chest, cloth has no right place. There it keeps to the part it is worn on, and the
    // other is left out. Pushed by each in turn it would creep along the crease until it tears. It may sink in as far as the other
    // part's own skin, so that the sleeve round the arm and the shirt round the chest can meet: they are sewn together, and nobody sees in there.
    for r in 0..o.rests.len() {
        let b = o.rests[r];
        let l = o.lead[b.i as usize];
        if l == u32::MAX || l as usize == r || b.gap < -1.0 { continue }
        let a = o.rests[l as usize];
        if a.m.dot(b.m) > -0.5 { continue }
        // How high the cloth point is above each of the two to begin with, if it is by them at all.
        let above = |c: &Close| {
            let d = x[b.i as usize] - (c.p - c.go * (steps - before) as f32);
            let high = d.dot(c.m);
            if d.dot(d) - high * high > 4e-4 + 0.25 * high * high { None } else { Some(high) }
        };
        let (Some(ha), Some(hb)) = (above(&a), above(&b)) else { continue };
        let deep = a.gap + b.gap - (ha + hb + (b.go - a.go).dot((a.m - b.m).unit()) * (upto - before) as f32);
        if deep > 0.0 {
            if b.beside != 0 { o.rests[r].gap = -9.0 } else { o.rests[r].gap -= deep }
            o.rests[l as usize].gap = a.gap - deep;
        }
    }
    for a in &o.rests { o.lead[a.i as usize] = u32::MAX }
    o.rests.retain(|a| a.gap > -1.0);
    let inv = V::all(1.0 / hh);

    for step in before + 1..=upto {
        let share = step as f32 * part;
        // Fly.
        for i in 0..n {
            if w[i] == 0.0 { continue }
            let mut s = (v[i] + drawn_on[i]) * keep;
            let blow = o.air[i] - s;
            let across = blow.dot(faces[i]);
            s = s + faces[i] * (across * (push[i] * across.abs()).min(0.5)) + blow * (0.02 * push[i] * blow.length()).min(0.2);
            o.was[i] = x[i];
            x[i] = (x[i] + s * h).with_w(w[i]);
        }
        for p in &pins {
            let (i, mut at, mut up) = (p.v as usize, V::all(0.0), V::all(0.0));
            for (&s, &part) in p.s.iter().zip(&p.share) {
                let s = s as usize;
                at = at + (o.skin_was[s] + (skin[s] - o.skin_was[s]) * share) * part;
                up = up + out[s] * part;
            }
            o.was[i] = x[i];
            x[i] = (at + up.with_w(0.0).unit() * p.high).with_w(0.0);
        }
        for t in taut.iter() { pull_on(x, w, t, hh) }
        // Sew.
        for s in stitch.iter() {
            let (a, b) = (s.a as usize, s.b as usize);
            let d = x[b].from(x[a]);
            let (l, most) = (d.length(), s.gap * k[SEW]);
            if l > most && l > 1e-9 {
                let m = d * ((l - most) / (l * (w[a] + w[b]).max(1e-9)));
                x[a] = x[a] + m * w[a];
                x[b] = x[b] - m * w[b];
            }
        }
        // No thread is longer than it was cut. Wide spans first, so weight travels to the shoulders in one pass.
        for f in &o.far4 { far4(x, f) }
        for f in &o.far1 { span(x, w, f) }
        if (o.ticks + step) & 1 == 0 {
            for t in &o.tri4 { threads4(x, t, inv) }
            for t in &o.tri1 { threads(x, w, t, hh) }
        } else {
            for t in o.tri1.iter().rev() { threads(x, w, t, hh) }
            for t in o.tri4.iter().rev() { threads4(x, t, inv) }
        }
        for t in taut.iter_mut() { stretch(x, w, t, hh) }
        for f in &o.fold4 { fold4(x, f, inv) }
        for f in &o.fold1 { bend(x, w, f, hh) }
        // A hem is several layers sewn together, and stiff: it waves, but it does not turn up and stay up.
        for f in strut.iter() {
            let (a, b) = (f.a as usize, f.b as usize);
            let d = x[b].from(x[a]);
            let (l, sum) = (d.length(), w[a] + w[b]);
            if l >= f.most || l < 1e-5 || sum == 0.0 { continue }
            let d = d * (0.3 * (f.most - l) / (l * sum));
            x[a] = x[a] - d * w[a];
            x[b] = x[b] + d * w[b];
        }
        if !grab.is_empty() {
            let at = o.grab_was + (finger - o.grab_was) * share;
            for g in grab.iter() {
                let i = g.w() as usize;
                if w[i] == 0.0 { continue }
                let d = at + *g - x[i];
                x[i] = x[i] + d.with_w(0.0) * (w[i] / (w[i] + k[GRAB_SOFT] / hh));
            }
        }
        // Keep out: limbs that pass by, then the garment below, and the skin last, so the skin always wins.
        // The body says which side is which, so cloth that was caught on the wrong side finds its way back.
        for &(i, j) in o.close.iter() {
            let (i, j) = (i as usize, j as usize);
            let (l, was) = (&limb[j], &o.limb_was[j]);
            let mix = |a: &[f32; 4], b: &[f32; 4]| V::new(a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + (b[2] - a[2]) * share, 0.0);
            let (a, b) = (mix(&was.a, &l.a), mix(&was.b, &l.b));
            let way = b - a;
            let t = ((x[i] - a).dot(way) / way.dot(way).max(1e-9)).clamp(0.0, 1.0);
            // Cloth on the shoulder rests on its skin, whatever the arm does, so an upper arm begins as a point a quarter of the way down.
            let r = (l.a[3] + (l.b[3] - l.a[3]) * t) * if j % 3 == 0 { ((t - 0.25) * 5.0).clamp(0.0, 1.0) } else { 1.0 };
            let d = (x[i] - (a + way * t)).with_w(0.0);
            let far = d.dot(d);
            if far >= r * r { continue }
            // A limb is outside all cloth it does not wear, so the cloth is kept on its inner side. There it is pushed square to the limb. If it
            // went along the skin's own direction, it would be lifted a little with every step where the chest slopes, and a shirt would climb
            // to the armpits. Cloth that has got to the outer side is sent back through.
            let (s, along) = (o.hold[i] as usize, way.unit());
            // Cloth that lies on its own skin has nowhere to go: where that is inside the limb, as on the shoulder of a raised arm, it stays.
            let to = skin[s] - (skin[s] - o.skin_was[s]) * (1.0 - share);
            let above = (x[i] - to).dot(out[s]) - LIE;
            if above <= 0.0 { continue }
            let inward = (along * o.blend[s].dot(along) - o.blend[s]).with_w(0.0).unit();
            let side = d * (1.0 / far.sqrt().max(1e-6));
            let k = (1.0 - 2.0 * side.dot(inward)).clamp(0.0, 1.0);
            let n = (side * (1.0 - k) + inward * k).unit();
            // As far as there is room: pressed into the skin and pushed out again at a slant it would be fed along between the two.
            let room = above / (-n.dot(out[s])).max(0.3);
            let m = n * -1.0;
            let high = d.dot(m);
            let over = (high + (high * high + r * r - far).max(0.0).sqrt()).min(room);
            if over > 0.0 {
                let end = |a: &[f32; 4], b: &[f32; 4]| V::new(b[0] - a[0], b[1] - a[1], b[2] - a[2], 0.0);
                let go = (end(&was.a, &l.a) * (1.0 - t) + end(&was.b, &l.b) * t) * part;
                let (by, late) = ease(over, go.dot(m) - x[i].from(o.was[i]).dot(m), EASE);
                x[i] = x[i] - m * by;
                o.was[i] = o.was[i] - m * late;
                // A hand or a forearm that brushes past does not clamp the cloth. If it did, a hem would stick to the leg behind it, go up
                // with every step and stay there. Under the upper arm cloth does stick, or it is fed up into the armpit.
                if j % 3 != 0 { o.met[i] = stamp + step }
            }
        }
        // Nor does a skirt go in between the thighs any deeper than a fold hangs there by itself. In a walk the air presses it in, the next step would
        // catch it, and the hem go up with the knee.
        if let [l, r] = &legs[..] {
            let (l0, r0) = (&o.legs_was[0], &o.legs_was[1]);
            let end = |a: &[f32; 4], b: &[f32; 4]| V::new(a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + (b[2] - a[2]) * share, 0.0);
            let went = |a: &[f32; 4], b: &[f32; 4]| V::new(b[0] - a[0], b[1] - a[1], b[2] - a[2], 0.0);
            let (la, ra) = (end(&l0.a, &l.a), end(&r0.a, &r.a));
            let (down, down_r) = (end(&l0.b, &l.b) - la, end(&r0.b, &r.b) - ra);
            for p in web.iter() {
                let i = p.v as usize;
                if w[i] == 0.0 || slips[i] { continue }
                // Where it is between the two: `t` down the thighs, `s` over from the left one to the right one.
                let here = x[i].with_w(0.0);
                let (mut s, mut t) = (0.5, 0.0);
                for _ in 0..2 {
                    let way = down + (down_r - down) * s;
                    t = ((here - (la + (ra - la) * s)).dot(way) / way.dot(way)).clamp(0.0, 1.3);
                    let (a, b) = (la + down * t, ra + down_r * t);
                    s = (here - a).dot(b - a) / (b - a).dot(b - a).max(1e-6);
                }
                if s <= 0.0 || s >= 1.0 || t <= 0.0 { continue }
                let (a, b) = (la + down * t, ra + down_r * t);
                let m = (b - a).cross(down + (down_r - down) * s).unit() * p.side;
                let thick = (l.a[3] + (l.b[3] - l.a[3]) * t) * (1.0 - s) + (r.a[3] + (r.b[3] - r.a[3]) * t) * s;
                let off = (thick - BETWEEN) * (t / 0.15).min(1.0) - (here - (a + (b - a) * s)).dot(m);
                if off <= 0.0 { continue }
                let go = ((went(&l0.a, &l.a) * (1.0 - t) + went(&l0.b, &l.b) * t) * (1.0 - s) + (went(&r0.a, &r.a) * (1.0 - t) + went(&r0.b, &r.b) * t) * s) * part;
                let (by, late) = ease(off, (x[i].from(o.was[i]) - go).dot(m), EASE);
                x[i] = x[i] + m * by;
                o.was[i] = o.was[i] + m * late;
            }
        }
        for l in layer.iter() {
            let (i, j) = (l.v as usize, l.s as usize);
            if slips[i] || slips[j] { continue }
            let Some((m, high, _)) = over(l, x, faces, &o.blend, &o.hold, rim, ring) else { continue };
            let off = high - l.gap;
            if off >= 0.0 { continue }
            let sum = w[i] + w[j];
            if sum == 0.0 { continue }
            let (by, late) = ease(-off, (x[i].from(o.was[i]) - x[j].from(o.was[j])).dot(m), EASE);
            let late = m * (late / sum);
            let all = m * (by / sum);
            x[i] = x[i] + all * w[i];
            x[j] = x[j] - all * w[j];
            o.was[i] = o.was[i] + late * w[i];
            o.was[j] = o.was[j] - late * w[j];
            if o.met[i] == stamp + step { continue }
            let by = by - late.length() * sum;
            let slip = (x[i] - o.was[i]) - (x[j] - o.was[j]);
            let slip = slip - m * slip.dot(m);
            let (long, hold) = (slip.length(), (by * k[LAYER_RUB]).max(0.0));
            let part = if long <= hold { 1.0 } else { hold / long };
            x[i] = x[i] - slip * (part * w[i] / sum);
            x[j] = x[j] + slip * (part * w[j] / sum);
        }
        for t in &o.rests {
            let (i, s, m, go) = (t.i as usize, t.s as usize, t.m, t.go);
            let d = x[i] - (t.p - go * (steps - step) as f32);
            let high = d.dot(m);
            // The skin is only as flat as this close by.
            if d.dot(d) - high * high > 4e-4 + 0.25 * high * high || high < -0.07 { continue }
            let off = high - t.gap;
            let (by, late) = if off < 0.0 { ease(-off, (x[i].from(o.was[i]) - go).dot(m), EASE) } else if wet[i] > 0.05 && off < 0.006 { (-off.min(k[CLING] * wet[i] * hh), 0.0) } else { continue };
            x[i] = x[i] + m * by;
            o.was[i] = o.was[i] + m * late;
            let by = by - late;
            // Between two parts that close on each other cloth must be free to slide out of the crease.
            if o.met[i] != stamp + step {
                let slip = x[i] - o.was[i] - go;
                let slip = slip - m * slip.dot(m);
                let (long, hold) = (slip.length(), rub * (1.0 + 1.5 * wet[i]) * by.abs());
                x[i] = x[i] - if long <= hold * stick[i] { slip } else { slip * (hold * grip[i] / long).min(1.0) };
                o.met[i] = stamp + step;
            }
            if by > 0.0 {
                let force = by / (w[i] * hh) * part;
                // It pushes the way the cloth faces. The skin's own direction will not do: a point that tilts would be pushed aside
                // and tilt further, and soft flesh grows a spike.
                let c = faces[i];
                let c = if c.dot(m) < 0.0 { c * -1.0 } else { c };
                o.load[s] = o.load[s] - if c.dot(m) > 0.5 { c } else { m } * force;
                pressed[i] += force;
            }
        }
        // A limb keeps its middle free of the cloth it wears, whatever the skin says. Where two parts of the body meet, a point may take hold of the wrong
        // one for a moment, and an arm would come out through its sleeve.
        for &(i, j) in o.core.iter() {
            let (i, j) = (i as usize, j as usize);
            let (l, was) = (&limb[j], &o.limb_was[j]);
            let mix = |a: &[f32; 4], b: &[f32; 4]| V::new(a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + (b[2] - a[2]) * share, 0.0);
            let (a, b) = (mix(&was.a, &l.a), mix(&was.b, &l.b));
            let way = b - a;
            let t = ((x[i] - a).dot(way) / way.dot(way).max(1e-9)).clamp(0.0, 1.0);
            let r = CORE * (l.a[3] + (l.b[3] - l.a[3]) * t);
            let d = (x[i] - (a + way * t)).with_w(0.0);
            let far = d.dot(d);
            if far >= r * r { continue }
            let far = far.sqrt().max(1e-6);
            let m = d * (1.0 / far);
            let end = |a: &[f32; 4], b: &[f32; 4]| V::new(b[0] - a[0], b[1] - a[1], b[2] - a[2], 0.0);
            let go = (end(&was.a, &l.a) * (1.0 - t) + end(&was.b, &l.b) * t) * part;
            let by = r - far;
            let late = by - ease(by, (x[i].from(o.was[i]) - go).dot(m), 0.0).0;
            x[i] = x[i] + m * by;
            o.was[i] = o.was[i] + m * late;
        }
        // The seat last: what is sat on is pressed flat, and what hangs beside it lies down on it.
        if k[SEAT] > 0.0 {
            let block = Seat::new(k);
            for i in 0..n {
                if w[i] == 0.0 { continue }
                let p = x[i];
                let Some((up, fore)) = block.contact(p) else { continue };
                let was = o.was[i];
                if up <= fore {
                    // Her weight holds what lies between her and the seat: it goes along with her skin. What lies beside her only rubs on the seat.
                    let s = o.hold[i] as usize;
                    let (here, go) = (skin[s], (skin[s] - o.skin_was[s]) * part);
                    let (slide, go) = if here.y() < k[SEAT] + SAT_ON && out[s].y() < -0.5 { (0.0, go) } else { (0.4, V::all(0.0)) };
                    x[i] = V::new(was.x() + go.x() + slide * (p.x() - was.x()), k[SEAT] + SEAT_GAP, was.z() + go.z() + slide * (p.z() - was.z()), p.w());
                    o.was[i] = V::new(was.x(), x[i].y(), was.z(), was.w());
                } else {
                    x[i] = block.front(p);
                    o.was[i] = block.front(was);
                }
            }
        }
        for f in &o.long {
            let (a, b) = (f.a as usize, f.b as usize);
            let d = x[b].from(x[a]);
            let l = d.length();
            let over = l - f.most;
            let sum = w[a] + w[b];
            if over <= 0.0 || sum == 0.0 { continue }
            // What is still pulling them apart is stopped. The rest is put right without giving them any speed: a pull of a few millimetres in a
            // step this short would send them flying.
            let d = d * (1.0 / l);
            let parting = (x[b].from(o.was[b]) - x[a].from(o.was[a])).dot(d).clamp(0.0, over);
            let (all, late) = (d * (over / sum), d * ((over - parting) / sum));
            x[a] = x[a] + all * w[a];
            x[b] = x[b] - all * w[b];
            o.was[a] = o.was[a] + late * w[a];
            o.was[b] = o.was[b] - late * w[b];
        }
        let rate = 1.0 / h;
        for i in 0..n {
            if x[i].y() < k[FLOOR] { let p = x[i]; x[i] = V::new(o.was[i].x(), k[FLOOR], o.was[i].z(), p.w()) }
            let s = (x[i] - o.was[i]) * rate;
            let l = s.length();
            // Nothing may jump, so one bad push cannot tear a garment apart.
            if l > top { let s = s * (top / l); x[i] = o.was[i] + s * h; v[i] = s } else { v[i] = s }
        }
    }
  }
    o.ticks += steps;
    (o.light, o.slips) = (light, caught);
    o.limb_was.copy_from_slice(limb);
    o.legs_was.copy_from_slice(legs);
    for ((went, now), was) in o.went.iter_mut().zip(skin.iter()).zip(&o.skin_was) { *went = (*now - *was).with_w(0.0) * (1.0 / dt.max(1e-4)) }
    o.grab_was = finger;
    for i in 0..n { pressed[i] /= heft[i].max(1e-9) }
    dent(dt);
    face();
    // What is still too long now, in a crease between two parts of the body for instance, is brought within its length before anybody sees it.
    // Moving one side may lengthen the next, so it looks again.
    for _ in 0..8 {
        if !mend() { break }
        face();
    }
}

/// True if there was anything to mend.
fn mend() -> bool {
    let o = own();
    let (x, w) = (of::<V>(AT), &o.light);
    for round in 0..8 {
        let mut any = false;
        for f in &o.long {
            let (a, b) = (f.a as usize, f.b as usize);
            let d = x[b].from(x[a]);
            let (l, sum) = (d.length(), w[a] + w[b]);
            if l <= f.most * 1.03 || sum == 0.0 { continue }
            any = true;
            let d = d * ((l - f.most) / (l * sum));
            x[a] = x[a] + d * w[a];
            x[b] = x[b] - d * w[b];
        }
        if !any { return round > 0 }
    }
    true
}

/// How long a wrinkle takes to come and go, in seconds.
const LINGER: f32 = 0.07;

/// For whoever draws the cloth: how it is squeezed at each point. Points this far apart cannot fold finely, so what would be small wrinkles stays
/// in the cloth between them as cloth that is shorter than it was cut. The first three numbers lead the way it is squeezed, either way round, and
/// are as long as the share that is missing. Asked of the cloth as it is drawn, after `relax`: where the arms come down on it, it creases most.
#[no_mangle]
pub extern "C" fn crease(dt: f32) {
    let (x, out, ring) = (of::<V>(AT), of::<V>(CREASE), of::<[u32; 8]>(CLOTH_RING));
    if out.len() != x.len() { return }
    let (crush, folds) = unsafe { (&mut *core::ptr::addr_of_mut!(CRUSH), &mut *core::ptr::addr_of_mut!(FOLDS)) };
    crush.clear();
    crush.resize(x.len(), [0.0; 8]);
    folds.resize(x.len(), [0.0; 6]);
    for t in of::<Tri>(TRI) {
        let ([p, q, r, s], v) = (t.flat, t.v.map(|i| i as usize));
        let (e, f) = (x[v[1]].from(x[v[0]]), x[v[2]].from(x[v[0]]));
        let (g, h) = (e * p + f * r, e * q + f * s); // what a metre along the piece, and one across, has become
        let (a, b, c) = (g.dot(g), h.dot(h), g.dot(h));
        let (m, d) = (0.5 * (a + b), 0.5 * (a - b));
        let least = m - (d * d + c * c).sqrt(); // the shortest way through the triangle, over what it was cut, squared
        let (area, k) = (0.5 / (p * s - q * r), 1.0 - least.max(0.0).sqrt());
        let mut add = [0.0f32; 8];
        add[6] = area;
        if k > 0.005 {
            let (u, w) = if d > 0.0 { (c, least - a) } else { (least - b, c) };
            let way = if u * u + w * w > 1e-12 { (g * u + h * w).unit() } else { h.unit() };
            let (i, j, l, k) = (way.x(), way.y(), way.z(), k * area);
            add[..6].copy_from_slice(&[k * i * i, k * j * j, k * l * l, k * i * j, k * j * l, k * l * i]);
        }
        for i in v { for c in 0..7 { crush[i][c] += add[c] } }
    }
    let part = 1.0 - (-dt / LINGER).exp();
    for i in 0..out.len() {
        // Evened out over the neighbours and in time.
        let (mut t, mut area) = ([0.0f32; 6], 1e-12);
        for k in 0..9 {
            let (c, w) = if k == 0 { (&crush[i], 4.0) } else { (&crush[ring[i][k - 1] as usize], 1.0) };
            for j in 0..6 { t[j] += w * c[j] }
            area += w * c[6];
        }
        let f = &mut folds[i];
        for j in 0..6 { f[j] += (t[j] / area - f[j]) * part }
        let times = |v: V| V::new(f[0] * v.x() + f[3] * v.y() + f[5] * v.z(), f[3] * v.x() + f[1] * v.y() + f[4] * v.z(), f[5] * v.x() + f[4] * v.y() + f[2] * v.z(), 0.0);
        // The strongest way of the lot, sought from where it was last time.
        let was = out[i].with_w(0.0);
        let mut v = if was.dot(was) > 1e-10 { was.unit() } else if f[0] > f[1] && f[0] > f[2] { V::new(f[0], f[3], f[5], 0.0).unit() } else if f[1] > f[2] { V::new(f[3], f[1], f[4], 0.0).unit() } else { V::new(f[5], f[4], f[2], 0.0).unit() };
        let mut much = 0.0;
        for _ in 0..4 { let w = times(v); much = w.length(); if much < 1e-6 { break } v = w * (1.0 / much) }
        out[i] = (v * much).with_w(out[i].w());
    }
}

/// Goes up when the page has to know what this build can do. 2: `crease` works on a dressed copy as well.
#[no_mangle]
pub extern "C" fn version() -> u32 { 2 }

static mut CRUSH: Vec<[f32; 8]> = Vec::new();
static mut FOLDS: Vec<[f32; 6]> = Vec::new();

/// How far beside a hem, and how far in under it, it matters to what lies beneath, in metres.
const HEM_REACH: f32 = 0.045;
const HEM_UNDER: f32 = 0.026;
const HEM_TURN: f32 = 0.022;

/// Where hems end, for the shade they throw on what they hang over. Light from all around reaches a place near the edge of a sheet as far as the
/// sheet does not cover its sky, and that depends on two lengths alone: how far off the edge is, along the surface, and how high it stands.
/// For skin they go into HEMS, in metres, far off where there is none near; under the cloth the first is negative. For cloth under other cloth they
/// go into the fourth number of CREASE: whole millimetres of distance from 60 under it upwards, and the height as the fraction, in units of 40 mm. 0: none.
/// `part`: 1 for skin, 2 for cloth, 3 for both.
#[no_mangle]
pub extern "C" fn edges(part: u32) {
    let o = own();
    let (x, rim, deep, near) = (of::<V>(AT), of::<u32>(RIM), of::<f32>(CLOTH_DEEP), of::<[u32; 8]>(CLOTH_RING));
    let (skin, up, ring, hems, cloth, veil) = (of::<V>(SKIN_AT), of::<V>(SKIN_FACES), of::<[u32; 8]>(SKIN_RING), of::<[f32; 2]>(HEMS), of::<V>(CREASE), of::<f32>(VEIL));
    if deep.is_empty() { return }
    // A hem dips and lifts from point to point; what matters is how high it stands around here. Evened out along the edge, twice.
    let on = |i: usize| rim[i] != 0 && deep[i] <= 1e-5;
    let mut high = vec![-1.0f32; x.len()];
    for t in of::<Touch>(TOUCH) {
        let (i, s) = (t.v as usize, t.s as usize);
        if on(i) && t.mask & BESIDE == 0 && t.mask != 0 { high[i] = x[i].from(skin[s]).dot(up[s]).clamp(0.002, 0.039) }
    }
    for _ in 0..2 {
        let was = high.clone();
        for i in 0..x.len() {
            if was[i] < 0.0 { continue }
            let (mut sum, mut count) = (2.0 * was[i], 2.0);
            for &k in &near[i] { let k = k as usize; if k != i && was[k] >= 0.0 { sum += was[k]; count += 1.0 } }
            high[i] = sum / count;
        }
    }
    // Square to the hem as it runs here, and away from the cloth. A hem that stands straight out from what is under it has no such side, and what looks
    // like one may be the wrong one: it would black out a hand's breadth of the cloth below. Nothing then.
    let off = |i: usize, n: V| -> V {
        let (mut ends, mut inner, mut count) = ([i, i], V::all(0.0), 0.0);
        for &k in &near[i] {
            let k = k as usize;
            if k == i { continue }
            if on(k) { if ends[0] == i { ends[0] = k } else if ends[0] != k { ends[1] = k } } else { inner = inner + x[k]; count += 1.0 }
        }
        let inner = x[i].from(inner * (1.0 / f32::max(count, 1.0)));
        let along = inner - n * inner.dot(n);
        if count == 0.0 || along.dot(along) < 0.12 * inner.dot(inner) { return V::all(0.0) }
        let way = x[ends[1]].from(x[ends[0]]).cross(n).unit();
        if way.dot(way) < 0.5 { return along.unit() }
        if way.dot(along) < 0.0 { way * -1.0 } else { way }
    };
    // Spreads from the place under one point of a hem to all places around it.
    let mut turn = 0;
    let mut spread = |from: usize, i: usize, high: f32, at: &[V], n: V, ring: &[[u32; 8]], nearest: &mut [f32], seen: &mut [u32], tell: &mut dyn FnMut(usize, f32, f32)| {
        let way = off(i, n);
        if way.dot(way) < 0.5 { return }
        turn += 1;
        let (mut list, mut len, mut k) = ([0u32; 128], 1, 0);
        list[0] = from as u32;
        seen[from] = turn;
        while k < len {
            let q = list[k] as usize;
            k += 1;
            let d = at[q].from(x[i]);
            let d = d - n * d.dot(n);
            let (far, off) = (d.dot(d), d.dot(way));
            // Nor does it reach round a corner: where a sheet runs off along that direction, its far end lies under the hem only in this one projection.
            if far > HEM_REACH * HEM_REACH || off < -HEM_UNDER || at[q].from(at[from]).dot(n).abs() > HEM_TURN { continue }
            if far < nearest[q] { nearest[q] = far; tell(q, off, high) }
            for &j in &ring[q] { if seen[j as usize] != turn && len < list.len() { seen[j as usize] = turn; list[len] = j; len += 1 } }
        }
    };
    o.seen.fill(0);
    if part & 1 != 0 && !hems.is_empty() {
        o.nearest.fill(1.0);
        hems.fill([1.0, 0.0]);
        for t in of::<Touch>(TOUCH) {
            let (i, s) = (t.v as usize, t.s as usize);
            if rim[i] == 0 || deep[i] > 1e-5 || t.mask & BESIDE != 0 || t.mask == 0 || o.light[i] == 0.0 || o.shut[s] || x[i].from(skin[s]).length() > HEM_REACH { continue }
            // Over other cloth, a hem has no skin to shade.
            if !veil.is_empty() && ring[s].iter().all(|&k| veil[k as usize] > 0.9) { continue }
            spread(s, i, high[i], skin, up[s], ring, &mut o.nearest, &mut o.seen, &mut |q, d, h| hems[q] = [d, h]);
        }
        // And over the skin, so that the shade of two neighbouring points of a hem runs together.
        for _ in 0..2 {
            for s in 0..hems.len() {
                if hems[s][0] > 0.9 { o.spun[s] = -1.0; continue }
                let (mut sum, mut count) = (2.0 * hems[s][1], 2.0);
                for &k in &ring[s] { let h = hems[k as usize]; if h[0] < 0.9 { sum += h[1]; count += 1.0 } }
                o.spun[s] = sum / count;
            }
            for s in 0..hems.len() { if o.spun[s] >= 0.0 { hems[s][1] = o.spun[s] } }
        }
    }
    if part & 2 != 0 && cloth.len() == x.len() {
        for c in cloth.iter_mut() { *c = c.with_w(0.0) }
        o.nearest.fill(1.0);
        for l in of::<Layer>(LAYER) {
            let (i, j) = (l.v as usize, l.s as usize);
            if l.back != 0 || rim[i] == 0 || deep[i] > 1e-5 || o.light[i] == 0.0 || o.light[j] == 0.0 || x[i].from(x[j]).length() > HEM_REACH { continue }
            let n = of::<V>(FACES)[j].with_w(0.0);
            spread(j, i, x[i].from(x[j]).dot(n).clamp(0.002, 0.039), x, n, near, &mut o.nearest, &mut o.seen, &mut |q, d, h| cloth[q] = cloth[q].with_w(((d + 0.06) * 1000.0).round().clamp(1.0, 250.0) + h * 25.0));
        }
    }
}

/// The finger starts here, so the first frame does not fling the cloth.
#[no_mangle]
pub extern "C" fn take_hold() {
    let k = of::<f32>(KNOBS);
    own().grab_was = V::new(k[GRAB_X], k[GRAB_Y], k[GRAB_Z], 0.0);
}

/// Limbs start here.
#[no_mangle]
pub extern "C" fn limbs_here() { own().limb_was = of::<Limb>(LIMB).to_vec() }

#[inline(always)]
fn span(x: &mut [V], w: &[f32], f: &Far) {
    let (a, b) = (f.a as usize, f.b as usize);
    let d = x[b].from(x[a]);
    let ll = d.dot(d);
    if ll > f.most * f.most {
        let l = ll.sqrt();
        let m = d * ((l - f.most) / (l * (w[a] + w[b]).max(1e-9)));
        x[a] = x[a] + m * w[a];
        x[b] = x[b] - m * w[b];
    }
}

#[inline(always)]
fn bend(x: &mut [V], w: &[f32], f: &Fold, hh: f32) {
    let i = f.v.map(|i| i as usize);
    let c = (x[i[0]] * f.k[0] + x[i[1]] * f.k[1] + x[i[2]] * f.k[2] + x[i[3]] * f.k[3]).with_w(0.0);
    let sum = w[i[0]] * f.k[0] * f.k[0] + w[i[1]] * f.k[1] * f.k[1] + w[i[2]] * f.k[2] * f.k[2] + w[i[3]] * f.k[3] * f.k[3];
    let stop = if f.most > 0.0 { 0.5 * (1.0 - f.most / c.length().max(1e-6)) / sum.max(1e-6) } else { 0.0 };
    let m = c * -(1.0 / (sum + f.soft / hh)).max(stop);
    for a in 0..4 { x[i[a]] = x[i[a]] + m * (w[i[a]] * f.k[a]) }
}

#[inline(always)]
fn threads(x: &mut [V], w: &[f32], t: &Tri, hh: f32) {
    let i = t.v.map(|i| i as usize);
    let (wa, wb, wc) = (w[i[0]], w[i[1]], w[i[2]]);
    let (mut a, mut b, mut c) = (x[i[0]], x[i[1]], x[i[2]]);
    let [p, q, r, s] = t.flat;
    let (e, f) = (b.from(a), c.from(a));
    let mut pull = |f: V, kb: f32, kc: f32, soft: f32| {
        let l = f.length().max(1e-6);
        let over = l - 1.0;
        let ka = -(kb + kc);
        let soft = if over > 0.0 { soft } else { soft * t.slack };
        let m = f * (-over / (((wa * ka * ka + wb * kb * kb + wc * kc * kc) / OVER + soft / hh) * l));
        a = a + m * (wa * ka);
        b = b + m * (wb * kb);
        c = c + m * (wc * kc);
    };
    pull(e * p + f * r, p, r, t.soft[0]);
    pull(e * q + f * s, q, s, t.soft[1]);
    // The bias: threads slide over each other until they jam.
    let (e, f) = (b.from(a), c.from(a));
    let (u, v) = (e * p + f * r, e * q + f * s);
    let (gb, gc) = (v * p + u * q, v * r + u * s);
    let ga = V::all(0.0) - gb - gc;
    let m = -u.dot(v) / ((wa * ga.dot(ga) + wb * gb.dot(gb) + wc * gc.dot(gc)) / OVER + t.soft[2] / hh);
    x[i[0]] = a + ga * (m * wa);
    x[i[1]] = b + gb * (m * wb);
    x[i[2]] = c + gc * (m * wc);
}

/// The tension of the last small step, given again straight away.
#[inline(always)]
fn pull_on(x: &mut [V], w: &[f32], t: &Taut, hh: f32) {
    let i = t.tri.v.map(|i| i as usize);
    let [p, q, r, s] = t.tri.flat;
    let (e, f) = (x[i[1]].from(x[i[0]]), x[i[2]].from(x[i[0]]));
    for (kb, kc, held) in [(p, r, t.held[0]), (q, s, t.held[1])] {
        let m = (e * kb + f * kc).unit() * (held * hh);
        x[i[0]] = x[i[0]] - m * (w[i[0]] * (kb + kc));
        x[i[1]] = x[i[1]] + m * (w[i[1]] * kb);
        x[i[2]] = x[i[2]] + m * (w[i[2]] * kc);
    }
}

/// How much of its tension a stretched triangle carries into the next small step. More holds a band nearer to its true pull (at 0.88 and
/// 2.2 ms it has 95% of it), but what is remembered comes late: at 0.9 a tight band flutters itself apart from 2.4 ms on.
const KEEP: f32 = 0.88;

/// As `threads`, but it corrects the tension it already has. The compliance is lowered by what `KEEP` loses, so at rest the
/// tension is that of the fabric. Only a pull is remembered: a strip that is squeezed buckles, it does not push.
#[inline(always)]
fn stretch(x: &mut [V], w: &[f32], t: &mut Taut, hh: f32) {
    let i = t.tri.v.map(|i| i as usize);
    let (wa, wb, wc) = (w[i[0]], w[i[1]], w[i[2]]);
    let [p, q, r, s] = t.tri.flat;
    for (way, (kb, kc)) in [(p, r), (q, s)].into_iter().enumerate() {
        let f = x[i[1]].from(x[i[0]]) * kb + x[i[2]].from(x[i[0]]) * kc;
        let (l, ka) = (f.length().max(1e-6), kb + kc);
        let room = wa * ka * ka + wb * kb * kb + wc * kc * kc;
        let own = t.tri.soft[way] / hh;
        let soft = if l > 1.0 { (own - (1.0 - KEEP) * room).max(0.25 * own) } else { own * t.tri.slack };
        let had = t.held[way] * hh;
        let more = ((1.0 - l - soft * had) / (room + soft)).max(-0.9 / own - had);
        t.held[way] = (had + more).min(0.0) * KEEP / hh;
        let m = f * (more / l);
        x[i[0]] = x[i[0]] - m * (wa * ka);
        x[i[1]] = x[i[1]] + m * (wb * kb);
        x[i[2]] = x[i[2]] + m * (wc * kc);
    }
    let (e, f) = (x[i[1]].from(x[i[0]]), x[i[2]].from(x[i[0]]));
    let (u, v) = (e * p + f * r, e * q + f * s);
    let (gb, gc) = (v * p + u * q, v * r + u * s);
    let ga = V::all(0.0) - gb - gc;
    let m = -u.dot(v) / (wa * ga.dot(ga) + wb * gb.dot(gb) + wc * gc.dot(gc) + t.tri.soft[2] / hh);
    x[i[0]] = x[i[0]] + ga * (m * wa);
    x[i[1]] = x[i[1]] + gb * (m * wb);
    x[i[2]] = x[i[2]] + gc * (m * wc);
}

/// Skin and flesh hardly give any more beyond this, and no band is worn tighter. Pascals.
const MOST_PRESS: f32 = 3000.0;

/// Flesh under pressure. Two layers of spread: a near one that follows the band, and a wide one that is taken away again,
/// so what goes in under the band comes up beside it. One small move a frame: flesh creeps, and so does this.
fn dent(dt: f32) {
    let o = own();
    let (soft, area, ring, patch, shown) = (of::<f32>(SKIN_SOFT), of::<f32>(SKIN_AREA), of::<[u32; 8]>(SKIN_RING), of::<u32>(PATCH), of::<V>(SKIN_LOAD));
    if patch.is_empty() { return }
    let k = of::<f32>(KNOBS);
    // A cloth point covers several skin points, so its force is shared among its hold and the ring around it.
    for &i in patch.iter() { o.press[i as usize] = V::all(0.0) }
    for &i in patch.iter() {
        let i = i as usize;
        if o.load[i].dot(o.load[i]) <= 0.0 { continue }
        let all = area[i] + ring[i].iter().map(|&k| if k as usize != i { area[k as usize] } else { 0.0 }).sum::<f32>();
        let p = o.load[i] * (1.0 / all);
        o.press[i] = o.press[i] + p;
        for &k in &ring[i] { if k as usize != i { o.press[k as usize] = o.press[k as usize] + p } }
    }
    // Cloth lies on the skin between its points too, and skin points can be much closer together than cloth points, as on a neck.
    // So the force is shared out further, over about a finger's width, and evened out over a few frames.
    for _ in 0..4 {
        for &i in patch.iter() {
            let i = i as usize;
            let mean = ring[i].iter().fold(V::all(0.0), |s, &k| s + o.press[k as usize]) * 0.125;
            o.stir[i] = o.press[i] * 0.4 + mean * 0.6;
        }
        for &i in patch.iter() { o.press[i as usize] = o.stir[i as usize] }
    }
    let ease = 1.0 - (-dt / 0.05).exp();
    for &i in patch.iter() {
        let i = i as usize;
        let p = o.press[i];
        let l = p.length();
        let p = if l > MOST_PRESS { p * (MOST_PRESS / l) } else { p };
        o.felt[i] = o.felt[i] + (p - o.felt[i]) * ease;
    }
    let rate = 1.0 - (1.0 - k[DENT_RATE]).powf(dt * 60.0);
    let firm = k[FIRM];
    for (field, rate, mix) in [(&mut o.near, rate, (2.0 * rate).min(0.6)), (&mut o.wide, 0.25 * rate, (4.0 * rate).min(0.8))] {
        for &i in patch.iter() {
            let i = i as usize;
            let mean = ring[i].iter().map(|&k| field[k as usize]).sum::<f32>() * 0.125;
            // Fat gives easily at first and hardly at all once it is squeezed to a third.
            let want = soft[i] * firm * (1.0 - (-o.felt[i].length() / firm).exp());
            o.spare[i] = field[i] + rate * (want - field[i]) + mix * (1.0 - rate) * (mean - field[i]);
        }
        for &i in patch.iter() { field[i as usize] = o.spare[i as usize] }
    }
    if !shown.is_empty() { for &i in patch.iter() { shown[i as usize] = o.felt[i as usize] } }
}

/// Seams that are finished: speed is lost all at once, for a garment that is laid down.
#[no_mangle]
pub extern "C" fn rest() { of::<V>(SPEED).fill(V::all(0.0)) }
