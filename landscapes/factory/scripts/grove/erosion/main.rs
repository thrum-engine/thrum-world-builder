//! Binary worker for erosion.mjs. Read and write planes in X-fast, little
//! endian order. Run independently with --bench SIDE PASSES to time the
//! kernel, including the final field survey and excluding file transport.
mod kernel;
mod water;

use kernel::{Budget, Deposits, Grid, Storm};
use std::io::{self, Read, Write};
use std::time::Instant;

fn read_plane(file: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0; n * 4];
    file.read_exact(&mut bytes)?;
    let plane: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if plane.iter().any(|v| !v.is_finite()) {
        return Err(io::Error::other("non-finite sample"));
    }
    Ok(plane)
}

fn write_plane(file: &mut impl Write, samples: &[f32]) -> io::Result<()> {
    for chunk in samples.chunks(16_384) {
        let mut bytes = [0; 65_536];
        for (src, dst) in chunk.iter().zip(bytes.chunks_exact_mut(4)) {
            if !src.is_finite() {
                return Err(io::Error::other("non-finite result"));
            }
            dst.copy_from_slice(&src.to_le_bytes());
        }
        file.write_all(&bytes[..chunk.len() * 4])?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" {
        eprintln!("Run grove terrain WORLD for the full terrain export, --bench SIDE PASSES for erosion, or --bench-water SIDE EVENTS for floods.");
        return Ok(());
    }
    if args.len() == 3 && matches!(args[0].as_str(), "--bench" | "--bench-water") {
        return benchmark(
            args[1].parse().unwrap_or(0),
            args[2].parse().unwrap_or(0),
            args[0] == "--bench-water",
        );
    }
    // A fixed header keeps JS controls out of shell strings and makes the
    // worker usable on a fresh machine with only the standard library.
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let header = read_plane(&mut input, 12)?;
    let nx = header[0] as usize;
    let nz = header[1] as usize;
    if !(2..=4097).contains(&nx) || !(2..=4097).contains(&nz) || !(0.0..=96.).contains(&header[3]) {
        return Err(io::Error::other("invalid erosion header"));
    }
    let grid = Grid {
        nx,
        nz,
        stage: read_plane(&mut input, nz)?,
        water: header[2] == 1.,
    };
    let storm = Storm {
        passes: header[3] as usize,
        rain: header[4],
        erodibility: header[5],
        repose: header[6],
        coast: header[7],
        wind: header[8],
        bearing: header[9],
    };
    let n = nx * nz;
    let mut h = read_plane(&mut input, n)?;
    match args[0].as_str() {
        "banks" | "history" => {
            let params = read_plane(&mut input, 7)?;
            let flow = water::Regime {
                river: params[0] == 1.,
                low: params[1],
                mean: params[2],
                high: params[3],
                surge: params[4],
                events: params[5] as usize,
                strength: params[6],
                centers: read_plane(&mut input, nz)?,
            };
            if flow.events > 24 {
                return Err(io::Error::other("too many flood events"));
            }
            if args[0] == "banks" {
                let mut mask = vec![0; n];
                input.read_exact(&mut mask)?;
                let beds = flow.shape(&grid, &mut h, &mask);
                output.write_all(&beds.exported.to_le_bytes())?;
                for plane in [&h, &beds.scour, &beds.accretion] {
                    write_plane(&mut output, plane)?;
                }
            } else {
                let fields = flow.history(&grid, &h);
                for plane in [
                    &fields.wet,
                    &fields.connected,
                    &fields.threshold,
                    &fields.drift,
                ] {
                    write_plane(&mut output, plane)?;
                }
            }
        }
        "erode" => {
            let mut mask = vec![0; n];
            input.read_exact(&mut mask)?;
            let deposits = grid.erode(&mut h, &mask, &storm);
            let b = &deposits.budget;
            for v in [
                b.eroded,
                b.deposited,
                b.exported,
                b.suspended,
                b.slumped,
                b.saltation,
                b.abrasion,
            ] {
                output.write_all(&v.to_le_bytes())?;
            }
            write_plane(&mut output, &h)?;
            write_plane(&mut output, &deposits.sediment)?;
            write_plane(&mut output, &deposits.talus)?;
        }
        "fields" => {
            let parent = read_plane(&mut input, n)?;
            let deposits = Deposits {
                sediment: read_plane(&mut input, n)?,
                talus: read_plane(&mut input, n)?,
                budget: Budget::default(),
            };
            let f = grid.measure(&h, header[10], storm.rain, &deposits, &parent);
            output.write_all(&(f.sinks as f64).to_le_bytes())?;
            for plane in [&f.flow, &f.wetness, &f.slope, &f.insolation, &f.exposure] {
                write_plane(&mut output, plane)?;
            }
        }
        _ => return Err(io::Error::other("unknown erosion mode")),
    }
    output.flush()
}

fn benchmark(side: usize, passes: usize, flood: bool) -> io::Result<()> {
    if !(8..=4097).contains(&side) || !(1..=96).contains(&passes) {
        return Err(io::Error::other("use 8–4097 samples and 1–96 passes"));
    }
    let grid = Grid {
        nx: side,
        nz: side,
        water: true,
        stage: vec![0.; side],
    };
    let storm = Storm {
        passes,
        rain: 1.,
        erodibility: 0.28,
        repose: 34.,
        coast: 0.2,
        wind: 0.,
        bearing: 0.,
    };
    let mut h = vec![0.; side * side];
    let mut mobility = vec![255; h.len()];
    for j in 0..side {
        for i in 0..side {
            let p = j * side + i;
            let x = i as f32 - (side / 2) as f32;
            let z = j as f32;
            let width = x + 24. * (z * 0.021).sin();
            let ridge = 11. * (x * 0.013 + z * 0.023).cos() + 2.2 * (x * 0.12 - z * 0.021).cos();
            h[p] = width.abs() * 0.21 + ridge * (width.abs() / 100.).min(1.) - 3.
                + 0.09 * (x - z).cos();
            if i == 0 || j == 0 || i + 1 == side || j + 1 == side {
                mobility[p] = 0;
            }
        }
    }
    if flood {
        if passes > 24 {
            return Err(io::Error::other("use 1–24 historical flood events"));
        }
        // A broad tidal basin with shoals, isolated hollows and shelves.
        // Include all interior bank transfers and the final full survey.
        for j in 0..side {
            let along = j as f32 * 0.058;
            for i in 0..side {
                let across = i as f32 * 0.041;
                h[j * side + i] = 0.28
                    + 0.93 * across.sin()
                    + 0.66 * along.cos()
                    + 0.58 * (across * 2.7 + along).cos();
            }
        }
        let parent = h.clone();
        let regime = water::Regime {
            river: false,
            low: -0.50,
            mean: 0.,
            high: 0.62,
            surge: 1.55,
            events: passes,
            strength: 1.,
            centers: vec![0.; side],
        };
        let start = Instant::now();
        let banks = regime.shape(&grid, &mut h, &mobility);
        let elapsed = start.elapsed().as_secs_f64();
        let history = regime.history(&grid, &h);
        let total = start.elapsed().as_secs_f64();
        let export = banks.exported;
        let scour: f64 = banks.scour.iter().map(|&v| f64::from(v)).sum();
        let fill: f64 = banks.accretion.iter().map(|&v| f64::from(v)).sum();
        let mass: f64 = h
            .iter()
            .zip(&parent)
            .map(|(&a, &b)| f64::from(a) - f64::from(b))
            .sum();
        let discrepancy = mass + export;
        let flooded = history.connected.iter().filter(|&&v| v > 0.).count();
        println!("{{\"side\":{side},\"events\":{passes},\"banksSeconds\":{elapsed},\"withFieldsSeconds\":{total},\"scourM3\":{scour},\"accretionM3\":{fill},\"exportedM3\":{export},\"surgeCells\":{flooded},\"roundoffM3\":{discrepancy}}}");
        return Ok(());
    }
    let parent = h.clone();
    let start = Instant::now();
    let deposits = grid.erode(&mut h, &mobility, &storm);
    let elapsed = start.elapsed().as_secs_f64();
    let fields = grid.measure(&h, 188., storm.rain, &deposits, &parent);
    let total = start.elapsed().as_secs_f64();
    let mass: f64 = h.iter().zip(&parent).map(|(&a, &b)| f64::from(a - b)).sum();
    let discrepancy = mass + deposits.budget.exported + deposits.budget.suspended;
    let peak = fields.flow.iter().copied().fold(0., f32::max);
    println!("{{\"side\":{side},\"passes\":{passes},\"erosionSeconds\":{elapsed},\"withFieldsSeconds\":{total},\"erodedM3\":{},\"slumpedM3\":{},\"peakFlowM2\":{peak},\"roundoffM3\":{discrepancy}}}",deposits.budget.eroded,deposits.budget.slumped);
    Ok(())
}
