//! Draw into Thrum's opaque forward pass. Shared geometry, palette and
//! material mip chain stay small. Each live patch owns one instance buffer.
use thrum_asset_gpu::records::Material;
use thrum_render::contribution::{ContributionFrame, SceneSurface};
use wgpu::{
    self as w,
    util::{BufferInitDescriptor, DeviceExt},
};

#[path = "shingle.rs"]
pub(super) mod shingle;
use shingle::FACES;
const PALETTE: usize = 28;
pub(super) const NEEDLE_FACES: usize = 6;
const SHEAF: usize = 12;
pub(super) const BLADE_BOUND: f32 = 1.82;
const SPANS: usize = 6;
const PER_BLADE: usize = SPANS * 2 - 1;
const BLADES: usize = SHEAF * PER_BLADE;
pub(super) const BAND_FACES: [usize; 3] = [PER_BLADE * 4, PER_BLADE * 8, BLADES];
pub(super) const FIXED_BYTES: usize = (shingle::VERTICES + SHEAF * (SPANS * 2 + 1) + 8) * 40
    + (FACES + BLADES + NEEDLE_FACES) * 3 * 2
    + PALETTE * std::mem::size_of::<Material>()
    + 48;
pub(super) fn texture_bytes(pixels: usize) -> usize {
    // Mineral and vegetation layers, all power-of-two mips and a white fallback.
    8 * (4 * pixels - 1) / 3 + 4
}
pub(super) struct Patches {
    device: w::Device,
    pipeline: w::RenderPipeline,
    materials: w::BindGroup,
    clock: w::BindGroup,
    frame_buffer: w::Buffer,
    vertices: w::Buffer,
    indices: w::Buffer,
    current: [f32; 4],
    previous: Option<[f32; 4]>,
}

fn buffer(device: &w::Device, label: &str, bytes: &[u8], usage: w::BufferUsages) -> w::Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage,
    })
}
fn shingle(device: &w::Device, chart: &shingle::Chart) -> (w::Buffer, w::Buffer) {
    let (mut vertices, mut indices) = chart.buffers();
    tillers(&mut vertices, &mut indices);
    let offset = vertices.len() as u16;
    for (j, (t, width)) in [(0., 0.37), (0.31, 1.), (0.78, 0.8), (1., 0.099)]
        .into_iter()
        .enumerate()
    {
        for side in [-0.5, 0.5] {
            vertices.push([t, width * side, j as f32, 0., 1., 0., 0.5 + side, t, 0., 0.]);
        }
        if j != 0 {
            let a = offset + 2 * (j as u16 - 1);
            indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
    }
    debug_assert_eq!(indices.len(), needles().end as usize);
    (
        buffer(
            device,
            "Shingle and tillers",
            bytemuck::cast_slice(&vertices),
            w::BufferUsages::VERTEX,
        ),
        buffer(
            device,
            "Shingle indices",
            bytemuck::cast_slice(&indices),
            w::BufferUsages::INDEX,
        ),
    )
}
// Integrate a bent leaf of almost constant length. Younger blades stand
// upright. Outer ones arc back, twisting away from their neighbours. A
// subset of the same sheaf persists at distance without a second model.
fn tillers(vertices: &mut Vec<[f32; 10]>, indices: &mut Vec<u16>) {
    for (n, (length, lean, curl, width, twist)) in [
        (1.048f32, 0.105f32, 0.331f32, 0.013f32, -0.87f32),
        (0.879, 0.153, 1.228, 0.017, 0.65),
        (0.651, 0.233, 1.562, 0.015, -1.26),
        (0.903, 0.216, 0.601, 0.014, -0.49),
        (0.571, 0.383, 1.332, 0.016, 0.723),
        (0.850, 0.161, 0.827, 0.014, 1.115),
        (0.660, 0.055, 0.312, 0.011, -0.391),
        (0.815, 0.223, 1.479, 0.013, 1.301),
        (0.374, 0.310, 1.702, 0.018, 0.671),
        (0.560, 0.261, 1.582, 0.010, -1.162),
        (0.775, 0.520, 1.211, 0.013, -0.536),
        (0.670, 0.531, 1.863, 0.015, 0.931),
    ]
    .into_iter()
    .enumerate()
    {
        let start = vertices.len() as u16;
        let theta = n as f32 * 2.39 + 0.74 + (n as f32 * 7.14).sin() * 0.227;
        let (s, c) = theta.sin_cos();
        // The blades emerge together from a small sheath. Delay the
        // full radial splay until they are clear of the support plane.
        let mut radial = 0.002 + lean * 0.032;
        let mut y = 0.;
        let mut last = 0.;
        for j in 0..=SPANS {
            let frac = j as f32 / SPANS as f32;
            let u = frac * (1.22 - 0.22 * frac);
            let m = (u + last) * 0.5;
            let slope =
                lean * (0.32 + 0.68 * (m * 3.8).min(1.0)) + curl * ((0.153 + 0.847 * m) * m);
            radial += length * (u - last) * slope.sin();
            y += length * (u - last) * slope.cos();
            last = u;
            let (ds, dc) = (theta + twist * u * (0.6 + 0.4 * u)).sin_cos();
            let collar = 0.54 + 0.46 * (3.4 * u).min(1.);
            let taper =
                collar * (0.8 + 0.24 * (3.46 * u).sin()) * (1. - u.powf(3.1)).max(0.).powf(0.7);
            for k in if j == SPANS {
                &[0f32][..]
            } else {
                &[-1., 1.][..]
            } {
                let w = width * taper * k;
                // Upper bounds from close_grass, for any rotation, packed
                // width, wind direction, terrain support or blade phase.
                if j == 0 {
                    // integration/tiller-contact checks this entire base at
                    // every supported width and yaw against the fine floor.
                    assert!(radial.hypot(w) <= 0.021);
                }
                // At most 2.91 blade widths per edge away from the support.
                let reach = 1.312 * (radial.abs() + w.abs() * 2.91) + 0.25 * u * u + 0.086 * u;
                let rise = 1.36 * y.abs() + std::f32::consts::SQRT_2 * reach * (0.87 - 0.64 * u);
                assert!(BLADE_BOUND > (reach + 0.47).max(rise + 0.066));
                vertices.push([
                    c * radial,
                    y,
                    s * radial,
                    -dc * 0.336 - ds * k * 0.17,
                    0.75 + 0.18 * slope.sin(),
                    -ds * 0.336 + dc * k * 0.17,
                    n as f32 + 0.5 + 0.48 * k,
                    u,
                    -ds * w,
                    dc * w,
                ]);
            }
        }
        for j in 0..(SPANS as u16) {
            let i = start + j * 2;
            indices.extend([i, i + 2, i + 1]);
            if j + 1 < SPANS as u16 {
                indices.extend([i + 1, i + 2, i + 3]);
            }
        }
    }
    debug_assert_eq!(indices.len(), 3 * (FACES + BLADES));
    debug_assert_eq!(vertices.len(), shingle::VERTICES + SHEAF * (SPANS * 2 + 1));
}

fn texture(surface: &SceneSurface<'_>, grain: bool, relief: &[u8]) -> w::TextureView {
    let side = if grain {
        relief.len().isqrt() as u32
    } else {
        1
    };
    let size = w::Extent3d {
        width: side,
        height: side,
        depth_or_array_layers: if grain { 2 } else { 1 },
    };
    let mut pixels = vec![255u8; (side * side * 4) as usize];
    if grain {
        let patch = side as usize / 2;
        for (i, p) in pixels.chunks_exact_mut(4).enumerate() {
            let at = |v: usize| ((v % patch) as f32 + 0.5) / patch as f32 - 0.5;
            let u = at(i % side as usize);
            let v = at(i / side as usize);
            let contact = 1. - 0.62 * ((u.hypot(v) - 0.231) * 4.65).clamp(0., 1.);
            let tone = relief[i] as f32;
            // Cool the lighter mineral inclusions. The shared palette
            // supplies the dominant hue and the darkening at the waterline.
            let fleck = (tone - 164.) * 0.12;
            p[0] = ((tone - fleck) * contact) as u8;
            p[1] = (tone * contact) as u8;
            p[2] = ((tone + fleck) * contact) as u8;
        }
    }
    let levels = side.ilog2() + 1;
    let texture = surface.device.create_texture(&w::TextureDescriptor {
        label: Some("Ground cover tones"),
        size,
        mip_level_count: levels,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba8Unorm,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for layer in 0..size.depth_or_array_layers {
        if layer == 1 {
            pixels = vec![255; (side * side * 4) as usize];
            for (i, p) in pixels.chunks_exact_mut(4).enumerate() {
                let x = (i % side as usize) as f32 / (side - 1) as f32;
                let u = x * 2. - 1.;
                let t = (i / side as usize) as f32 / (side - 1) as f32;
                let v = u + 0.048 * (2.1 * t + 1.8 * u).sin() + 0.026 * (4.7 * t - u).sin();
                let veins = (v * 19. + t * 0.8).cos() * 0.074
                    + (v * 47. + t * 0.6).cos() * 0.046
                    + (v * 84. - 2.8 * t).cos() * 0.023;
                let rib = 0.18 * (-69. * v * v).exp() + 0.096 * u.powi(8);
                let pale = (t + 0.047 * (v * 9.4).sin() - 0.77).max(0.) * 1.03;
                let fresh = (0.061 + 0.815 * (t * 1.23).min(1.).powf(1.27)) * (0.88 + veins + rib);
                p[0] = (255. * fresh * (0.76 + t * t * 0.39 + 0.86 * pale)) as u8;
                p[1] = (255. * fresh * (1.03 - 0.283 * pale)) as u8;
                p[2] = (255. * fresh * (0.87 - 0.261 * pale)) as u8;
            }
        }
        let mut n = side as usize;
        for mip in 0..levels {
            let mut dst = texture.as_image_copy();
            dst.mip_level = mip;
            dst.origin.z = layer;
            surface.queue.write_texture(
                dst,
                &pixels,
                w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n as u32 * 4),
                    rows_per_image: None,
                },
                w::Extent3d {
                    width: n as u32,
                    height: n as u32,
                    depth_or_array_layers: 1,
                },
            );
            for z in 0..n / 2 {
                for x in 0..n / 2 {
                    for c in 0..4 {
                        let base = 8 * (x + z * n) + c;
                        let sum = [base, base + 4, base + 4 * n, base + 4 * n + 4]
                            .iter()
                            .map(|&i| pixels[i] as u32)
                            .sum::<u32>();
                        pixels[4 * (x + z * n / 2) + c] = ((sum + 2) / 4) as u8;
                    }
                }
            }
            n /= 2;
            pixels.truncate(n * n * 4);
        }
    }
    texture.create_view(&w::TextureViewDescriptor {
        dimension: Some(w::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn materials(surface: &SceneSurface<'_>, relief: &[u8]) -> w::BindGroup {
    let tints: [[f32; 3]; 6] = [
        [0.115, 0.119, 0.128],
        [0.182, 0.193, 0.181],
        [0.246, 0.154, 0.098],
        [0.302, 0.274, 0.255],
        [0.321, 0.258, 0.186],
        [0.522, 0.513, 0.485],
    ];
    let leaves: [[f32; 3]; 12] = [
        [0.082, 0.183, 0.048],
        [0.153, 0.248, 0.068],
        [0.237, 0.312, 0.086],
        [0.323, 0.342, 0.128],
        [0.426, 0.321, 0.122],
        [0.678, 0.495, 0.239],
        [0.053, 0.148, 0.117],
        [0.099, 0.216, 0.133],
        [0.192, 0.274, 0.151],
        [0.368, 0.312, 0.176],
        [0.477, 0.221, 0.101],
        [0.667, 0.451, 0.279],
    ];
    let litter = [
        [0.193, 0.099, 0.039],
        [0.323, 0.168, 0.058],
        [0.461, 0.265, 0.104],
        [0.209, 0.222, 0.062],
    ];
    let records: [Material; PALETTE] = std::array::from_fn(|i| {
        let wet = (6..12).contains(&i);
        let [r, g, b] = if i >= 24 {
            litter[i - 24]
        } else if i >= 12 {
            leaves[i - 12]
        } else {
            tints[i % 6].map(|n| n * if wet { 0.73 } else { 1.12 })
        };
        Material {
            base_rgba: [r, g, b, 1.],
            emissive_cutoff: [0.; 4],
            surface: [
                1.,
                if wet {
                    0.49 + 0.022 * (i % 4) as f32
                } else {
                    0.792
                },
                0.,
                1.,
            ],
            flags: [0; 4],
            textures: [u32::from(i >= 12), 0, 0, 0],
            transmission: if (12..24).contains(&i) {
                [0.64, 0.84, 0.28, 0.28]
            } else {
                [1., 1., 1., 0.]
            },
        }
    });
    let device = surface.device;
    let palette = buffer(
        device,
        "Shingle palette",
        bytemuck::cast_slice(&records),
        w::BufferUsages::STORAGE,
    );
    let grain = texture(surface, true, relief);
    let white = texture(surface, false, relief);
    let sampler = device.create_sampler(&w::SamplerDescriptor {
        label: Some("Ground cover sampling"),
        address_mode_u: w::AddressMode::Repeat,
        mag_filter: w::FilterMode::Linear,
        min_filter: w::FilterMode::Linear,
        mipmap_filter: w::MipmapFilterMode::Linear,
        ..Default::default()
    });
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("Ground cover material"),
        layout: surface.material_layout,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: palette.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: w::BindingResource::TextureView(&grain),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::TextureView(&white),
            },
            w::BindGroupEntry {
                binding: 3,
                resource: w::BindingResource::TextureView(&white),
            },
            w::BindGroupEntry {
                binding: 4,
                resource: w::BindingResource::TextureView(&white),
            },
            w::BindGroupEntry {
                binding: 5,
                resource: w::BindingResource::Sampler(&sampler),
            },
        ],
    })
}
impl Patches {
    pub(super) fn new(surface: &SceneSurface<'_>, relief: &[u8], chart: &shingle::Chart) -> Self {
        let d = surface.device;
        let frame_buffer = d.create_buffer(&w::BufferDescriptor {
            label: Some("Patch history"),
            size: 48,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = d.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("Patch frame"),
            entries: &[w::BindGroupLayoutEntry {
                binding: 8,
                visibility: w::ShaderStages::VERTEX,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let clock = d.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Patch frame"),
            layout: &group,
            entries: &[w::BindGroupEntry {
                binding: 8,
                resource: frame_buffer.as_entire_binding(),
            }],
        });
        let layout = d.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("Ground cover"),
            bind_group_layouts: &[
                Some(surface.view_layout),
                Some(surface.light_layout),
                Some(surface.material_layout),
                Some(&group),
            ],
            immediate_size: 0,
        });
        let tangent = if surface.shader_source.contains("fn shadow_tangent_surface(") {
            "output.shadow_surface=vec4(rest*k,dot(rest*k,normalize(output.normal)));"
        } else {
            ""
        };
        let vertex = include_str!("scatter.wgsl").replace("// SCATTER_TANGENT", tangent);
        let source = format!("{}\n{}", surface.shader_source, vertex);
        let shader = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Ground cover"),
            source: w::ShaderSource::Wgsl(source.into()),
        });
        let targets = surface.color_formats.map(|format| {
            Some(w::ColorTargetState {
                format,
                blend: None,
                write_mask: w::ColorWrites::ALL,
            })
        });
        let pipeline = d.render(&w::RenderPipelineDescriptor {
            label: Some("Ground cover"),
            layout: Some(&layout),
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some("close_surface"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(w::VertexBufferLayout {
                        array_stride: 40,
                        step_mode: w::VertexStepMode::Vertex,
                        attributes: &w::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,6=>Float32x2],
                    }),
                    Some(w::VertexBufferLayout {
                        array_stride: super::RECORD as u64,
                        step_mode: w::VertexStepMode::Instance,
                        attributes: &w::vertex_attr_array![3=>Float32x4,4=>Snorm16x4,5=>Unorm8x4],
                    }),
                ],
            },
            primitive: w::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(w::DepthStencilState {
                format: surface.depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(w::FragmentState {
                module: &shader,
                entry_point: Some(surface.fragment_entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        let (vertices, indices) = shingle(d, chart);
        Self {
            device: (**d).clone(),
            pipeline,
            materials: materials(surface, relief),
            clock,
            frame_buffer,
            vertices,
            indices,
            current: [0.; 4],
            previous: None,
        }
    }

    pub(super) fn instances(&self, bytes: &[u8]) -> w::Buffer {
        buffer(
            &self.device,
            "Live ground cover",
            bytes,
            w::BufferUsages::VERTEX,
        )
    }
    pub(super) fn frame(
        &mut self,
        encoder: &mut w::CommandEncoder,
        frame: &ContributionFrame,
        breeze: crate::grove::Breeze,
    ) {
        let t = (frame.time.tick as f64 + frame.time.alpha as f64)
            * frame.time.tick_duration.as_secs_f64();
        let [x, y, z] = frame.camera;
        self.current = [x, y, z, t as f32];
        let valid = self.previous.is_some() && !frame.history_reset;
        let mut last = self.previous.unwrap_or(self.current);
        let wind = breeze.at(t as f32);
        let old = breeze.at(last[3]);
        if !valid {
            last[3] = -1.;
        }
        let data = [self.current, last, [wind[0], wind[1], old[0], old[1]]];
        let input = buffer(
            &self.device,
            "Patch observer",
            bytemuck::cast_slice(&data),
            w::BufferUsages::COPY_SRC,
        );
        encoder.copy_buffer_to_buffer(&input, 0, &self.frame_buffer, 0, 48);
    }
    pub(super) fn submitted(&mut self, advanced: bool) {
        if advanced {
            self.previous = Some(self.current);
        }
    }
    pub(super) fn bind(&self, pass: &mut w::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(2, &self.materials, &[]);
        pass.set_bind_group(3, &self.clock, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint16);
    }
    pub(super) fn draw(
        &self,
        pass: &mut w::RenderPass<'_>,
        data: &w::Buffer,
        instances: std::ops::Range<u32>,
        range: std::ops::Range<u32>,
    ) {
        pass.set_vertex_buffer(1, data.slice(..));
        pass.draw_indexed(range, 0, instances);
    }
}

pub(super) fn stones(close: bool) -> std::ops::Range<u32> {
    let edge = (3 * shingle::BASE) as u32;
    if close {
        edge..(3 * FACES) as u32
    } else {
        0..edge
    }
}
pub(super) fn grass(band: usize) -> std::ops::Range<u32> {
    (3 * FACES) as u32..(3 * (FACES + BAND_FACES[band])) as u32
}
pub(super) fn needles() -> std::ops::Range<u32> {
    (3 * (FACES + BLADES)) as u32..(3 * (FACES + BLADES + NEEDLE_FACES)) as u32
}
