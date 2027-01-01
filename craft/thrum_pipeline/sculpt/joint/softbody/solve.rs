// Energy and forces of layered flesh, for the offline pose solves. Called from Python (solve.py); nothing here is shipped.
//
// Tetrahedra: stable neo-Hookean flesh (Smith, de Goes and Kim 2018). Muscle shortening arrives inside `inv`, the rest inverse.
// Edges: the skin itself, stiff in stretch, slack when shortened.

use std::thread;

type V = [f64; 3];
#[inline(always)] fn sub(a: V, b: V) -> V { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline(always)] fn cross(a: V, b: V) -> V { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
#[inline(always)] fn dot(a: V, b: V) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

struct Out { e: f64, g: Vec<f64>, low: f64, flipped: u32 }

fn tets(x: &[f64], tet: &[u32], inv: &[f32], vol: &[f32], mu: &[f32], lam: &[f32], firm: f64, from: usize, to: usize) -> Out {
    let mut g = vec![0f64; x.len()];
    let (mut e, mut low, mut flipped) = (0f64, f64::MAX, 0u32);
    let at = |i: u32| -> V { let k = 3 * i as usize; [x[k], x[k + 1], x[k + 2]] };
    for t in from..to {
        let v = vol[t] as f64;
        if v <= 0. { continue }
        let q = &tet[4 * t..4 * t + 4];
        let (a, b, c, d) = (at(q[0]), at(q[1]), at(q[2]), at(q[3]));
        let (p, r, s) = (sub(b, a), sub(c, a), sub(d, a));
        let m = &inv[9 * t..9 * t + 9];
        // F by columns: F = [p r s] M
        let col = |j: usize| -> V { let (u, w, z) = (m[j] as f64, m[3 + j] as f64, m[6 + j] as f64); [p[0] * u + r[0] * w + s[0] * z, p[1] * u + r[1] * w + s[1] * z, p[2] * u + r[2] * w + s[2] * z] };
        let (f0, f1, f2) = (col(0), col(1), col(2));
        let (c0, c1, c2) = (cross(f1, f2), cross(f2, f0), cross(f0, f1));
        let j = dot(f0, c0);
        low = low.min(j);
        if j <= 0. { flipped += 1 }
        let ic = dot(f0, f0) + dot(f1, f1) + dot(f2, f2);
        let (mu, la) = (mu[t] as f64, lam[t] as f64);
        let alpha = 1. + 0.75 * mu / la; // the shape without stress is the rest shape
        e += v * (0.5 * mu * (ic - 3.) + 0.5 * la * (j - alpha) * (j - alpha) - 0.5 * mu * (ic + 1.).ln());
        let k = mu * (1. - 1. / (ic + 1.));
        // Flesh squeezed towards nothing resists far more than this law says, and never turns inside out.
        let short = (0.35 - j).max(0.);
        e += v * 0.5 * firm * mu * short * short;
        let h = la * (j - alpha) - firm * mu * short;
        let pk = |f: V, c: V| -> V { [v * (k * f[0] + h * c[0]), v * (k * f[1] + h * c[1]), v * (k * f[2] + h * c[2])] };
        let (p0, p1, p2) = (pk(f0, c0), pk(f1, c1), pk(f2, c2));
        let mut sum = [0f64; 3];
        for n in 0..3 {
            let (u, w, z) = (m[3 * n] as f64, m[3 * n + 1] as f64, m[3 * n + 2] as f64);
            let i = 3 * q[n + 1] as usize;
            for d in 0..3 { let f = p0[d] * u + p1[d] * w + p2[d] * z; g[i + d] += f; sum[d] += f }
        }
        let i = 3 * q[0] as usize;
        for d in 0..3 { g[i + d] -= sum[d] }
    }
    Out { e, g, low, flipped }
}

/// Total energy in joules. `firm`: how hard nearly flattened pieces push back. `grad` gets its slope. `report` gets the smallest volume ratio and the number of inverted pieces.
#[no_mangle]
pub unsafe extern "C" fn energy(nv: usize, x: *const f64, nt: usize, tet: *const u32, inv: *const f32, vol: *const f32, mu: *const f32, lam: *const f32,
    ne: usize, edge: *const u32, len: *const f32, stiff: *const f32, slack: f64, firm: f64, grad: *mut f64, report: *mut f64) -> f64 {
    use std::slice::{from_raw_parts as s, from_raw_parts_mut as m};
    let (x, tet, inv, vol, mu, lam) = (s(x, 3 * nv), s(tet, 4 * nt), s(inv, 9 * nt), s(vol, nt), s(mu, nt), s(lam, nt));
    let (edge, len, stiff, grad) = (s(edge, 2 * ne), s(len, ne), s(stiff, ne), m(grad, 3 * nv));
    let half = nt / 2;
    let (a, b) = thread::scope(|sc| { let h = sc.spawn(move || tets(x, tet, inv, vol, mu, lam, firm, 0, half)); let b = tets(x, tet, inv, vol, mu, lam, firm, half, nt); (h.join().unwrap(), b) });
    for i in 0..3 * nv { grad[i] = a.g[i] + b.g[i] }
    let mut e = a.e + b.e;
    for k in 0..ne {
        let (i, j) = (3 * edge[2 * k] as usize, 3 * edge[2 * k + 1] as usize);
        let d = [x[j] - x[i], x[j + 1] - x[i + 1], x[j + 2] - x[i + 2]];
        let l = dot(d, d).sqrt().max(1e-9);
        let l0 = len[k] as f64;
        let u = l / l0 - 1.;
        // Skin gives easily at first and hardens past about a quarter.
        let mut c = stiff[k] as f64 * if u < 0. { slack } else { 1. };
        let over = (u - 0.25).max(0.);
        let extra = 6. * stiff[k] as f64;
        e += 0.5 * c * l0 * l0 * u * u + extra * l0 * l0 * over * over * over / 3.;
        c = (c * u + extra * over * over) * l0 / l;
        for q in 0..3 { let f = c * d[q]; grad[j + q] += f; grad[i + q] -= f }
    }
    let r = m(report, 2);
    r[0] = a.low.min(b.low);
    r[1] = (a.flipped + b.flipped) as f64;
    e
}
