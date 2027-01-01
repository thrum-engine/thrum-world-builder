//! A stage-frequency survey over the actual 00–11 terrain triangles.
//! Elevations relative to each river row make a sloping flood plane a
//! constant hydraulic head. Salt water uses an absolute horizontal datum.
use crate::kernel::Grid;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

pub struct Regime {
    pub river: bool,
    pub low: f32,
    pub mean: f32,
    pub high: f32,
    pub surge: f32,
    pub events: usize,
    pub strength: f32,
    pub centers: Vec<f32>,
}

pub struct Tracers {
    pub scour: Vec<f32>,
    pub accretion: Vec<f32>,
    pub exported: f64,
}

pub struct History {
    pub wet: Vec<f32>,
    pub connected: Vec<f32>,
    pub threshold: Vec<f32>,
    pub drift: Vec<f32>,
}

fn range(x: f32, from: f32, to: f32) -> f32 {
    if to == from {
        return f32::from(x >= to);
    }
    ((x - from) / (to - from)).clamp(0., 1.)
}

// Priority is total order for finite floats, including negative heads.
fn key(h: f32) -> u32 {
    if h.is_sign_negative() {
        !h.to_bits()
    } else {
        h.to_bits() ^ 0x80000000
    }
}

impl Regime {
    fn base(&self, grid: &Grid, j: usize) -> f32 {
        if self.river {
            grid.stage[j]
        } else {
            0.
        }
    }

    // At a saddle the first connected stage is the maximum along the
    // cheapest path back to a source. Flooding below the current crest
    // uses a FIFO instead of another heap operation. Each site enters a
    // frontier once. The two missing diagonals are not mesh edges.
    fn fill(&self, grid: &Grid, h: &[f32], ceiling: f32) -> Vec<f32> {
        let Grid { nx, nz, .. } = *grid;
        let mut threshold = vec![f32::INFINITY; h.len()];
        let mut peaks = BinaryHeap::new();
        let mut basin = VecDeque::new();
        for j in 0..nz {
            let mut add = |i| {
                let p = j * nx + i;
                let head = h[p] - self.base(grid, j);
                if head > ceiling {
                    return;
                }
                threshold[p] = head;
                peaks.push(Reverse((key(head), p)));
            };
            if self.river {
                let x = self.centers[j].round();
                if (0.0..nx as f32).contains(&x) {
                    add(x as usize);
                }
            } else if j == 0 || j == nz - 1 {
                for i in 0..nx {
                    add(i);
                }
            } else {
                add(0);
                add(nx - 1);
            }
        }
        while let Some(p) = basin
            .pop_front()
            .or_else(|| peaks.pop().map(|Reverse((_, p))| p))
        {
            let crest = threshold[p];
            let x = p % nx;
            let mut visit = |q: usize| {
                if threshold[q].is_finite() {
                    return;
                }
                let head = h[q] - self.base(grid, q / nx);
                if head > ceiling {
                    return;
                }
                if head <= crest {
                    threshold[q] = crest;
                    basin.push_back(q);
                } else {
                    threshold[q] = head;
                    peaks.push(Reverse((key(head), q)));
                }
            };
            if x > 0 {
                visit(p - 1);
                if p >= nx {
                    visit(p - nx - 1);
                }
            }
            if x + 1 < nx {
                visit(p + 1);
                if p + nx < h.len() {
                    visit(p + nx + 1);
                }
            }
            if p >= nx {
                visit(p - nx);
            }
            if p + nx < h.len() {
                visit(p + nx);
            }
        }
        threshold
    }

    fn wet_fraction(&self, stage: f32) -> f32 {
        if stage <= self.low {
            return 1.;
        }
        if stage >= self.high {
            return 0.;
        }
        if self.river {
            // A fast rising limb, a falling flood and a long recession.
            // A rare surge is surveyed independently of normal duration.
            let below = |lo, hi| 1. - range(stage, lo, hi);
            0.06 * below(self.low, self.high)
                + 0.16 * below(self.mean, self.high)
                + 0.78 * below(self.low, self.mean)
        } else {
            // Two half-sines allow unequal excursion either side of mean.
            let span = if stage > self.mean {
                self.high - self.mean
            } else if stage < self.mean {
                self.mean - self.low
            } else {
                return 0.5;
            };
            0.5 - ((stage - self.mean) / span).clamp(-1., 1.).asin() / std::f32::consts::PI
        }
    }

    pub fn history(&self, grid: &Grid, h: &[f32]) -> History {
        let mut threshold = self.fill(grid, h, f32::INFINITY);
        let mut wet = vec![0.; h.len()];
        let mut connected = vec![0.; h.len()];
        let mut drift = vec![0.; h.len()];
        let width = ((self.high - self.low) * 0.31).clamp(0.08, 0.8);
        for j in 0..grid.nz {
            let base = self.base(grid, j);
            for i in 0..grid.nx {
                let p = i + j * grid.nx;
                let head = threshold[p];
                threshold[p] += base;
                if head > self.surge {
                    continue;
                }
                connected[p] = 1.;
                wet[p] = self.wet_fraction(head);
                // Material catches on the draining edge of each reach.
                // A hollow behind a sill is not a continuous strandline.
                let bed = h[p] - base;
                let wrack = if head <= self.high {
                    range(bed, self.high - width, self.high)
                } else {
                    0.
                };
                let debris = range(bed, self.surge - width * 1.8, self.surge);
                let retained = 1. - range(head - bed, 0., width);
                drift[p] = wrack.max(debris * 0.82) * retained * (1. - wet[p]);
            }
        }
        History {
            wet,
            connected,
            threshold,
            drift,
        }
    }

    pub fn shape(&self, grid: &Grid, h: &mut [f32], mask: &[u8]) -> Tracers {
        let n = h.len();
        let mut out = Tracers {
            scour: vec![0.; n],
            accretion: vec![0.; n],
            exported: 0.,
        };
        let nx = grid.nx;
        let mut delta = vec![0.; n];
        for event in 0..self.events {
            // Ordinary tides or freshets before the exceptional peak.
            // Recompute access after each breach or deposition event.
            let flood = event + 1 == self.events;
            let stage = if flood { self.surge } else { self.high };
            if stage <= self.low || self.strength == 0. {
                continue;
            }
            let reach = self.fill(grid, h, stage);
            delta.fill(0.);
            let range_m = (stage - self.low).clamp(0.08, 4.);
            for j in 1..grid.nz - 1 {
                let level = self.base(grid, j) + stage;
                for i in 1..nx - 1 {
                    let p = i + j * nx;
                    if mask[p] == 0 || reach[p] > stage {
                        continue;
                    }
                    let depth = level - h[p];
                    // The strongest attack is in the moving shallows.
                    // Deep still water and protected depressions do less.
                    let swash =
                        range(depth, 0., 0.11) * (1. - range(depth, range_m, range_m * 1.8));
                    if swash == 0. {
                        continue;
                    }
                    let mut down = p;
                    let mut fall = 0.;
                    let mut bar = p;
                    let mut rise = 0.;
                    for q in [p - 1, p + 1, p - nx, p + nx, p - nx - 1, p + nx + 1] {
                        if mask[q] == 0 || reach[q] > stage {
                            continue;
                        }
                        let dh = h[p] - h[q];
                        let grade = if p.abs_diff(q) == nx + 1 {
                            dh * std::f32::consts::FRAC_1_SQRT_2
                        } else {
                            dh
                        };
                        if grade > fall {
                            fall = grade;
                            down = q;
                        }
                        if -grade > rise && -dh < depth && (!self.river || q + 1 >= p) {
                            rise = -grade;
                            bar = q;
                        }
                    }
                    let scale = self.strength * f32::from(mask[p]) / 255. * swash;
                    // Wave attack cuts the toe of a connected bank. Move
                    // the coarser bed load into the flooded shelf below.
                    let bank = fall.min(0.58) * scale * if flood { 0.19 } else { 0.12 };
                    // Suspended fines carried in a pulse settle higher on
                    // the bank as the flow spreads. No sediment is made.
                    let fines = rise.min(0.52) * scale * if self.river { 0.13 } else { 0.045 };
                    for (to, amount, capture) in [(down, bank, 0.84), (bar, fines, 0.93)] {
                        if to == p || amount <= 0. {
                            continue;
                        }
                        let stage_at = self.base(grid, to / nx) + stage;
                        let room = (stage_at - h[to] - delta[to]).max(0.);
                        let fill = (amount * capture * (f32::from(mask[to]) / 255.)).min(room);
                        out.scour[p] += amount;
                        out.accretion[to] += fill;
                        delta[p] -= amount;
                        delta[to] += fill;
                        out.exported += f64::from(amount - fill);
                    }
                }
            }
            for (height, change) in h.iter_mut().zip(&delta) {
                *height += change;
            }
        }
        out
    }
}
