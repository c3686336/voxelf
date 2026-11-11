use super::{context::GpuContext, resources::SceneResources};
use crate::render::CameraView;
use anyhow::{bail, ensure, Context, Result};
use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

const RESERVOIR_STRIDE: u64 = std::mem::size_of::<shader::reservoir::Reservoir>() as u64;

pub(super) struct RaymarchPass {
    pipeline: wgpu::RenderPipeline,
    scene_layout: wgpu::BindGroupLayout,
    scene_bind_group: wgpu::BindGroup,
    frame_layout: wgpu::BindGroupLayout,
    history: Option<ReservoirHistory>,
    extent: [u32; 2],
    camera_buffer: wgpu::Buffer,
    constants_buffer: wgpu::Buffer,
    vertex_buffer: wgpu::Buffer,
}

struct ReservoirHistory {
    _buffers: [wgpu::Buffer; 2],
    bind_groups: [wgpu::BindGroup; 2],
    next_write: usize,
}

impl RaymarchPass {
    pub fn new(
        context: &GpuContext,
        scene: &SceneResources,
        format: wgpu::TextureFormat,
        extent: [u32; 2],
    ) -> Result<Self> {
        let device = &context.device;
        let reservoir_bytes = if extent.contains(&0) {
            None
        } else {
            Some(Self::reservoir_buffer_size(&device.limits(), extent)?)
        };
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Voxel raymarch shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!(env!("VOXELF_SHADER_WGSL")).into()),
        });
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Scene layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(4),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Frame layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(80),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(48),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(RESERVOIR_STRIDE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(RESERVOIR_STRIDE),
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Raymarch pipeline layout"),
            bind_group_layouts: &[&scene_layout, &frame_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Raymarch pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("main_vs"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2],
                }],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("main_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera basis"),
            size: 80,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let constants_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Render constants"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let history = reservoir_bytes.map(|bytes| {
            Self::create_history(context, &frame_layout, &camera_buffer, &constants_buffer, bytes)
        });
        let scene_bind_group = Self::scene_bind_group(context, &scene_layout, scene);
        // WebGPU maps clip-space +Y to the top row. Preserve the old renderer's
        // UV origin there without changing the camera's up basis.
        let vertices = [
            [3.0_f32, 1.0, 2.0, 0.0],
            [-1.0, -3.0, 0.0, 2.0],
            [-1.0, 1.0, 0.0, 0.0],
        ];
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Fullscreen triangle"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            bail!("Creating raymarch pipeline: {error}");
        }
        Ok(Self {
            pipeline,
            scene_layout,
            scene_bind_group,
            frame_layout,
            history,
            extent,
            camera_buffer,
            constants_buffer,
            vertex_buffer,
        })
    }

    fn reservoir_buffer_size(limits: &wgpu::Limits, extent: [u32; 2]) -> Result<u64> {
        ensure!(!extent.contains(&0), "Reservoir extent must be nonzero");
        ensure!(
            extent.iter().all(|&dimension| dimension <= limits.max_texture_dimension_2d),
            "Reservoir extent {extent:?} exceeds the device's texture extent limit {}",
            limits.max_texture_dimension_2d
        );
        ensure!(
            extent.iter().all(|&dimension| dimension <= (1 << 24)),
            "Reservoir extent {extent:?} cannot be represented exactly in the camera viewport"
        );
        let pixels = u64::from(extent[0]) * u64::from(extent[1]);
        ensure!(
            pixels <= u64::from(u32::MAX),
            "Reservoir extent {extent:?} exceeds the shader's pixel index limit"
        );
        let bytes = pixels.checked_mul(RESERVOIR_STRIDE).context("Reservoir buffer size overflow")?;
        usize::try_from(bytes).context("Reservoir buffer exceeds the host address space")?;
        ensure!(
            bytes <= u64::from(limits.max_storage_buffer_binding_size),
            "Reservoir extent {extent:?} requires {bytes} bytes per buffer, exceeding the storage binding limit {}",
            limits.max_storage_buffer_binding_size
        );
        ensure!(
            bytes <= limits.max_buffer_size,
            "Reservoir extent {extent:?} requires {bytes} bytes per buffer, exceeding the buffer limit {}",
            limits.max_buffer_size
        );
        Ok(bytes)
    }

    fn create_history(
        context: &GpuContext,
        layout: &wgpu::BindGroupLayout,
        camera: &wgpu::Buffer,
        constants: &wgpu::Buffer,
        bytes: u64,
    ) -> ReservoirHistory {
        let buffers: [wgpu::Buffer; 2] = std::array::from_fn(|index| {
            context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if index == 0 { "Reservoir A" } else { "Reservoir B" }),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let bind_groups = std::array::from_fn(|current| {
            context.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Frame bindings"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: constants.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffers[1 - current].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buffers[current].as_entire_binding(),
                    },
                ],
            })
        });
        ReservoirHistory {
            _buffers: buffers,
            bind_groups,
            next_write: 0,
        }
    }

    pub fn resize(&mut self, context: &GpuContext, extent: [u32; 2]) -> Result<()> {
        if extent.contains(&0) || extent == self.extent {
            return Ok(());
        }
        let bytes = Self::reservoir_buffer_size(&context.device.limits(), extent)?;
        self.history = Some(Self::create_history(
            context,
            &self.frame_layout,
            &self.camera_buffer,
            &self.constants_buffer,
            bytes,
        ));
        self.extent = extent;
        Ok(())
    }

    pub fn advance_submitted_frame(&mut self) {
        if let Some(history) = &mut self.history {
            history.next_write = 1 - history.next_write;
        }
    }

    fn scene_bind_group(
        context: &GpuContext,
        layout: &wgpu::BindGroupLayout,
        scene: &SceneResources,
    ) -> wgpu::BindGroup {
        context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Scene bindings"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: scene.svodag_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&scene.environment.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&scene.environment.sampler),
                    },
                ],
            })
    }

    pub fn rebind_scene(&mut self, context: &GpuContext, scene: &SceneResources) {
        self.scene_bind_group = Self::scene_bind_group(context, &self.scene_layout, scene);
    }

    pub fn write_frame(
        &self,
        context: &GpuContext,
        camera: CameraView,
        constants: shader::RenderParams,
    ) {
        let extend = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        let camera = [
            extend(camera.origin),
            extend(camera.direction),
            extend(camera.up),
            extend(camera.right),
            [
                self.extent[0] as f32 / self.extent[1] as f32,
                self.extent[0] as f32,
                self.extent[1] as f32,
                0.0,
            ],
        ];
        context
            .queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&camera));
        context
            .queue
            .write_buffer(&self.constants_buffer, 0, bytemuck::bytes_of(&constants));
    }

    /// Captures have fixed camera/material settings; only their independent seed changes.
    pub fn write_seed(&self, context: &GpuContext, seed: u32) {
        context.queue.write_buffer(
            &self.constants_buffer,
            std::mem::offset_of!(shader::RenderParams, seed) as u64,
            bytemuck::bytes_of(&seed),
        );
    }

    pub fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Raymarch"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.scene_bind_group, &[]);
        let history = self.history.as_ref().expect("Cannot draw a zero-sized reservoir extent");
        pass.set_bind_group(1, &history.bind_groups[history.next_write], &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..3, 0..1);
    }
}
