//! A game-owned photographic look applied to the live HDR scene. The
//! effects run after the river, clouds and mist. Thrum still meters,
//! reconstructs and tone maps the view. Motion and reactivity pass through.
use serde::Deserialize;
use thrum_render::{
    contribution::{
        AfterOpaqueImages, AfterOpaqueKind, AfterOpaquePass, ContributionFrame, ContributionPasses,
        EffectCadence, EffectGraph, SceneContribution, SceneSurface,
    },
    runtime::FrameError,
};

#[derive(Deserialize)]
pub struct Look {
    contrast: f32,
    saturation: f32,
    shadow: [f32; 3],
    mid: Option<[f32; 3]>,
    sunlit: [f32; 3],
    roll: f32,
}
pub struct Grade {
    look: Look,
    controls: Option<wgpu::BindGroup>,
    colour: Option<wgpu::ComputePipeline>,
    resolve: Option<wgpu::RenderPipeline>,
}
impl Grade {
    pub fn new(look: Look) -> Result<Self, &'static str> {
        if !(0.6..=1.5).contains(&look.contrast)
            || !(0.0..=2.0).contains(&look.saturation)
            || !(0.0..=1.0).contains(&look.roll)
            || !look
                .shadow
                .into_iter()
                .chain(look.sunlit)
                .chain(look.mid.unwrap_or([1.; 3]))
                .all(|c| (0.25..=2.0).contains(&c))
        {
            return Err("Invalid photographic look");
        }
        Ok(Self {
            look,
            controls: None,
            colour: None,
            resolve: None,
        })
    }
}
fn passes() -> [AfterOpaquePass; 2] {
    let make = |name: &str, kind, images| AfterOpaquePass {
        name: name.into(),
        kind,
        cadence: EffectCadence::EveryFrame,
        accesses: vec![],
        depth: false,
        write_depth: false,
        refraction: false,
        images,
    };
    [
        make(
            "Grove colour",
            AfterOpaqueKind::Compute,
            AfterOpaqueImages::Capture(&[wgpu::TextureFormat::Rgba16Float]),
        ),
        make(
            "Grove compose",
            AfterOpaqueKind::Render,
            AfterOpaqueImages::Sample {
                producer: 0,
                count: 1,
            },
        ),
    ]
}
impl SceneContribution for Grade {
    fn passes(&self) -> ContributionPasses {
        ContributionPasses::default()
    }
    fn effect_graph(&self) -> EffectGraph {
        EffectGraph {
            after_opaque: passes().into(),
            ..Default::default()
        }
    }
    fn rebuild(&mut self, surface: &SceneSurface<'_>) -> Result<(), FrameError> {
        let device = surface.device;
        let [first, second] = passes();
        let layout = |p: &AfterOpaquePass| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&p.name),
                bind_group_layouts: &[Some(surface.view_layout), Some(&p.input_layout(device))],
                immediate_size: 0,
            })
        };
        let descriptor = |name, source| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(source),
            })
        };
        // Keep the pipeline and shader identical across games and
        // lighting variants. Each look costs one small block of data.
        let l = &self.look;
        let mid = l.mid.unwrap_or([1.; 3]);
        let parameters = [
            l.shadow[0],
            l.shadow[1],
            l.shadow[2],
            l.contrast - 1.,
            mid[0],
            mid[1],
            mid[2],
            l.saturation,
            l.sunlit[0],
            l.sunlit[1],
            l.sunlit[2],
            l.roll,
        ];
        let bytes: Vec<u8> = parameters.into_iter().flat_map(f32::to_le_bytes).collect();
        let data = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Grove look"),
            size: bytes.len() as u64,
            mapped_at_creation: true,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        data.slice(..)
            .get_mapped_range_mut()
            .map_err(|_| FrameError::InvalidState("Cannot write the game look"))?
            .copy_from_slice(&bytes);
        data.unmap();
        let controls = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Grove look"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        self.controls = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Grove look"),
            layout: &controls,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: data.as_entire_binding(),
            }],
        }));
        let process_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&first.name),
            bind_group_layouts: &[
                Some(surface.view_layout),
                Some(&first.input_layout(device)),
                Some(&controls),
            ],
            immediate_size: 0,
        });
        let shader = descriptor(&first.name, include_str!("grade.wgsl").into());
        self.colour = Some(device.compute(&wgpu::ComputePipelineDescriptor {
            label: Some(&first.name),
            layout: Some(&process_layout),
            module: &shader,
            entry_point: Some("grade"),
            compilation_options: Default::default(),
            cache: None,
        }));
        let shader = descriptor(&second.name, include_str!("graded-scene.wgsl").into());
        let targets = std::array::from_fn::<_, 3, _>(|i| {
            Some(wgpu::ColorTargetState {
                format: surface.color_formats[i],
                blend: None,
                write_mask: if i == 0 {
                    wgpu::ColorWrites::ALL
                } else {
                    wgpu::ColorWrites::empty()
                },
            })
        });
        self.resolve = Some(device.render(&wgpu::RenderPipelineDescriptor {
            label: Some(&second.name),
            layout: Some(&layout(&second)),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        }));
        Ok(())
    }
    fn encode_upload(&mut self, _: &mut wgpu::CommandEncoder, _: &ContributionFrame) {}
    fn encode_after_opaque(
        &mut self,
        _: usize,
        pass: &mut wgpu::ComputePass<'_>,
        frame: &ContributionFrame,
    ) {
        pass.set_pipeline(self.colour.as_ref().unwrap());
        pass.set_bind_group(2, self.controls.as_ref().unwrap(), &[]);
        let [w, h] = frame.render_extent;
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
    fn draw_after_opaque(&self, _: usize, pass: &mut wgpu::RenderPass<'_>, _: &ContributionFrame) {
        pass.set_pipeline(self.resolve.as_ref().unwrap());
        pass.draw(0..3, 0..1);
    }
}
