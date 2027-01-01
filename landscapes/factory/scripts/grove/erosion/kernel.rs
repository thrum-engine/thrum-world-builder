//! One square metre per sample. Keep the terrain, transported sediment and
//! tracer fields separate, so roads can resurvey the final land without
//! replaying a storm. No renderer, GPU, random state or external crates.
use std::f32::consts::FRAC_1_SQRT_2;

pub struct Grid {
    pub nx: usize,
    pub nz: usize,
    pub stage: Vec<f32>,
    pub water: bool,
}

pub struct Storm {
    pub passes: usize,
    pub rain: f32,
    pub erodibility: f32,
    pub repose: f32,
    pub coast: f32,
    pub wind: f32,
    pub bearing: f32,
}

#[derive(Default)]
pub struct Budget {
    pub eroded: f64,
    pub deposited: f64,
    pub exported: f64,
    pub suspended: f64,
    pub slumped: f64,
    pub saltation: f64,
    pub abrasion: f64,
}

pub struct Deposits {
    pub sediment: Vec<f32>,
    pub talus: Vec<f32>,
    pub budget: Budget,
}

// D8 routing. Flow is the contributing area in m², independent of how much
// rain a storm delivers. Exact flats retain water. Ties follow Grove's
// NW-to-SE visit order so terrain and the inherited habitat pass agree.
struct Drainage {
    next: Vec<u32>,
    flow: Vec<u32>,
    incoming: Vec<u8>,
    order: Vec<u32>,
}

impl Drainage {
    fn new(n: usize) -> Self {
        Self {
            next: vec![0; n],
            flow: vec![1; n],
            incoming: vec![0; n],
            order: Vec::with_capacity(n),
        }
    }

    fn route(&mut self, h: &[f32], nx: usize, mut visit: impl FnMut(usize, usize, u32)) {
        let n = h.len();
        self.flow.fill(1);
        self.order.clear();
        // All pending counts return to zero at the end of the last pass.
        for p in 0..n {
            let at = h[p];
            let mut best = 0.;
            let mut to = p;
            let x = p % nx;
            let mut test = |i, scale| {
                let fall = (at - h[i]) * scale;
                if fall > best {
                    best = fall;
                    to = i;
                }
            };
            if p >= nx {
                if x > 0 {
                    test(p - nx - 1, FRAC_1_SQRT_2);
                }
                test(p - nx, 1.);
                if x + 1 < nx {
                    test(p - nx + 1, FRAC_1_SQRT_2);
                }
            }
            if x > 0 {
                test(p - 1, 1.);
            }
            if x + 1 < nx {
                test(p + 1, 1.);
            }
            if p + nx < n {
                if x > 0 {
                    test(p + nx - 1, FRAC_1_SQRT_2);
                }
                test(p + nx, 1.);
                if x + 1 < nx {
                    test(p + nx + 1, FRAC_1_SQRT_2);
                }
            }
            if to != p {
                self.incoming[to] += 1;
            }
            self.next[p] = to as u32;
        }

        for (i, &v) in self.incoming.iter().enumerate() {
            if v == 0 {
                self.order.push(i as u32);
            }
        }
        // Every edge descends strictly. Topologically advancing source
        // samples avoids sorting by height and does not recurse in valleys.
        for i in 0..n {
            let p = self.order[i] as usize;
            let q = self.next[p] as usize;
            // At this point all upstream samples have contributed. Route
            // their sediment now while both cells are in cache.
            visit(p, q, self.flow[p]);
            if p == q {
                continue;
            }
            self.flow[q] += self.flow[p];
            self.incoming[q] -= 1;
            if self.incoming[q] == 0 {
                self.order.push(q as u32);
            }
        }
    }
}

impl Grid {
    /// Hold the outermost ring fixed. Every interior vertex contributes
    /// exactly 1 m³ per metre of elevation on the six incident triangles.
    pub fn erode(&self, h: &mut [f32], mobility: &[u8], storm: &Storm) -> Deposits {
        let n = self.nx * self.nz;
        assert_eq!(h.len(), n);
        assert_eq!(mobility.len(), n);
        let mut deposits = Deposits {
            sediment: vec![0.; n],
            talus: vec![0.; n],
            budget: Budget::default(),
        };
        let mut routes = Drainage::new(n);
        let mut delta = vec![0_f32; n];
        // Reuse the waterborne load array for the receiving half of dry
        // fluxes. Remove material before adding new talus on each sample.
        let mut load = vec![0_f32; n];
        for _ in 0..storm.passes {
            if storm.rain > 0. || storm.coast > 0. {
                routes.route(h, self.nx, |p, q, flow| {
                    let row = p / self.nx;
                    let mut carried = load[p];
                    load[p] = 0.;
                    if mobility[p] > 0 {
                        let loose = f32::from(mobility[p]) / 255.;
                        let drop = h[p] - h[q];
                        let step = p.abs_diff(q);
                        let grade = if step == 1 || step == self.nx {
                            drop
                        } else {
                            drop * FRAC_1_SQRT_2
                        };
                        let bank = if self.water {
                            h[p] - self.stage[row]
                        } else {
                            f32::INFINITY
                        };
                        // Stream-power capacity falls as the flow fans
                        // out onto gentler ground or enters standing water.
                        let discharge = (flow as f32 * storm.rain).sqrt();
                        let capacity = 0.14 * discharge * grade / (1. + 0.32 * grade)
                            * (1. + bank * 1.6).clamp(0., 1.);
                        let scour = storm.erodibility * (capacity - carried).max(0.);
                        // Wave abrasion follows the waterline and removes
                        // exposed, sloping shore. It joins the same load.
                        let surf =
                            storm.coast * (1. - bank.abs() / 0.85).max(0.) * grade.min(0.7) * 0.22;
                        let cut = ((scour + surf) * loose).min(0.31 * drop).min(0.48);
                        // Store excess at the first break in grade. Cap
                        // the height gain to avoid a needle at a pit.
                        let settle = ((carried - capacity).max(0.)
                            * if p == q { 1. } else { 0.52 })
                        .min(0.16)
                            * loose;
                        delta[p] = settle - cut;
                        deposits.budget.eroded += f64::from(cut);
                        deposits.budget.deposited += f64::from(settle);
                        deposits.budget.abrasion += f64::from(cut.min(surf * loose));
                        carried += cut - settle;
                    }
                    if p != q {
                        load[q] += carried;
                    } else if row == 0
                        || row + 1 == self.nz
                        || p % self.nx == 0
                        || p % self.nx + 1 == self.nx
                    {
                        deposits.budget.exported += f64::from(carried);
                    } else {
                        deposits.budget.suspended += f64::from(carried);
                    }
                });
                for p in 0..n {
                    let change = delta[p];
                    if change < 0. {
                        deposits.excavate(p, -change);
                    } else {
                        deposits.sediment[p] += change;
                    }
                    h[p] += change;
                    delta[p] = 0.;
                }
            }

            // Symmetric, double-buffered flux over the four shared edges.
            // Each pair contributes once and no source loses more than
            // 4 × 0.11 of its largest excess in one pass.
            let nx = self.nx;
            let threshold = storm.repose.to_radians().tan();
            for z in 1..self.nz - 1 {
                for p in z * nx + 1..(z + 1) * nx - 1 {
                    if mobility[p] == 0 {
                        continue;
                    }
                    for q in [p + 1, p + nx] {
                        let diff = h[p] - h[q];
                        if diff.abs() <= threshold || mobility[q] == 0 {
                            continue;
                        }
                        let (a, b) = if diff > 0. { (p, q) } else { (q, p) };
                        let w = f32::from(mobility[a].min(mobility[b])) / 255.;
                        let amount = 0.11 * (diff.abs() - threshold) * w;
                        delta[a] += amount;
                        load[b] += amount;
                        deposits.budget.slumped += f64::from(amount);
                    }
                }
            }
            for p in 0..n {
                if delta[p] > 0. {
                    deposits.excavate(p, delta[p]);
                }
                deposits.talus[p] += load[p];
                h[p] += load[p] - delta[p];
                load[p] = 0.;
                delta[p] = 0.;
            }

            if storm.wind > 0. {
                // Transport windward sand one step downwind. Shelter in
                // the lee suppresses entrainment so dunes retain a slip face.
                let theta = storm.bearing.to_radians();
                let dx = theta.sin().round() as isize;
                let dz = -theta.cos().round() as isize;
                let offset = dx + dz * nx as isize;
                for z in 1..self.nz - 1 {
                    for p in z * nx + 1..(z + 1) * nx - 1 {
                        let q = p.wrapping_add_signed(offset);
                        if mobility[p] == 0
                            || mobility[q] == 0
                            || self.water && h[p] < self.stage[z] + 0.15
                        {
                            continue;
                        }
                        let fetch = (h[p] - h[p.wrapping_add_signed(-offset)] + 0.24).clamp(0., 1.);
                        let amount = storm.wind * 0.085 * fetch * f32::from(mobility[p]) / 255.;
                        delta[p] += amount;
                        load[q] += amount;
                        deposits.budget.saltation += f64::from(amount);
                    }
                }
                for p in 0..n {
                    deposits.excavate(p, delta[p]);
                    deposits.sediment[p] += load[p];
                    h[p] += load[p] - delta[p];
                    load[p] = 0.;
                    delta[p] = 0.;
                }
            }
        }
        deposits
    }

    /// The fields describe the delivered one-metre survey. Solar exposure
    /// uses a 45° source at a game-specified azimuth, before trees occlude it.
    pub fn measure(
        &self,
        h: &[f32],
        sun: f32,
        rain: f32,
        deposits: &Deposits,
        parent: &[f32],
    ) -> Fields {
        let nx = self.nx;
        let mut routes = Drainage::new(h.len());
        routes.route(h, nx, |_, _, _| {});
        let mut fields = Fields::new(h.len());
        let (sx, neg_sz) = sun.to_radians().sin_cos();
        for p in 0..h.len() {
            let i = p % nx;
            let j = p / nx;
            let left = if i == 0 { p } else { p - 1 };
            let right = if i + 1 == nx { p } else { p + 1 };
            let back = if j == 0 { p } else { p - nx };
            let front = if j + 1 == self.nz { p } else { p + nx };
            let dx = (h[right] - h[left]) / (right - left) as f32;
            let dz = (h[front] - h[back]) / ((front - back) / nx) as f32;
            let slope = (dx * dx + dz * dz).sqrt();
            let sunlit =
                FRAC_1_SQRT_2 * (1. - sx * dx + neg_sz * dz).max(0.) / (1. + slope * slope).sqrt();
            let depth = deposits.sediment[p] + deposits.talus[p];
            let relief = (parent[p] - h[p]).max(0.);
            let bare = ((slope - 0.42) * 1.25 + 2.4 * relief).clamp(0., 1.) / (1. + 8. * depth);
            let area = routes.flow[p] as f32;
            let concentration = (rain * area).sqrt();
            let seep = concentration / (concentration + 4. + slope * 13.);
            let bank = if self.water {
                (1. - (h[p] - self.stage[j]) * 0.62).clamp(0., 1.)
            } else {
                0.
            };
            let wet = (seep * (1.1 - 0.17 * sunlit) + 0.72 * depth).clamp(0., 1.);
            fields.flow[p] = area;
            fields.wetness[p] = wet + (1. - wet) * bank;
            fields.slope[p] = slope;
            fields.insolation[p] = sunlit.min(1.);
            fields.exposure[p] = bare;
            if routes.next[p] as usize == p {
                fields.sinks += 1;
            }
        }
        fields
    }
}

impl Deposits {
    fn excavate(&mut self, p: usize, amount: f32) {
        let wash = amount.min(self.sediment[p]);
        self.sediment[p] -= wash;
        self.talus[p] = (self.talus[p] - (amount - wash)).max(0.);
    }
}

pub struct Fields {
    pub flow: Vec<f32>,
    pub wetness: Vec<f32>,
    pub slope: Vec<f32>,
    pub insolation: Vec<f32>,
    pub exposure: Vec<f32>,
    pub sinks: usize,
}

impl Fields {
    fn new(n: usize) -> Self {
        Self {
            flow: vec![0.; n],
            wetness: vec![0.; n],
            slope: vec![0.; n],
            insolation: vec![0.; n],
            exposure: vec![0.; n],
            sinks: 0,
        }
    }
}
