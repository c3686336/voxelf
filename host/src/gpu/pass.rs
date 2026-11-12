use super::{context::GpuContext, resources::SceneResources};
use crate::render::CameraView;
use anyhow::{bail, ensure, Context, Result};
use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

const REUSE_PIXEL_STRIDE: u64 = std::mem::size_of::<shader::integrator::ReusePixel>() as u64;

type CameraData = [[f32; 4]; 5];

pub(super) struct RaymarchPass {
    pipeline: wgpu::RenderPipeline,
    temporal_pipeline: wgpu::RenderPipeline,
    scene_layout: wgpu::BindGroupLayout,
    scene_bind_group: wgpu::BindGroup,
    frame_layout: wgpu::BindGroupLayout,
    history: Option<ReservoirHistory>,
    extent: [u32; 2],
    renderer: shader::RendererMode,
    camera_buffer: wgpu::Buffer,
    current_camera: Option<CameraData>,
    previous_camera: Option<CameraData>,
    reuse_settings: Option<ReuseSettings>,
    constants_buffer: wgpu::Buffer,
    vertex_buffer: wgpu::Buffer,
}

#[derive(Clone, Copy, PartialEq)]
struct ReuseSettings {
    samples_per_pixel: u32,
    target_lod: f32,
    target_environment: u32,
    spatial_radius: f32,
    spatial_neighbors: u32,
    temporal_reuse: u32,
    history_cap: u32,
}

impl From<&shader::RenderParams> for ReuseSettings {
    fn from(constants: &shader::RenderParams) -> Self {
        Self {
            samples_per_pixel: constants.samples_per_pixel,
            target_lod: constants.target_lod,
            target_environment: constants.target_environment,
            spatial_radius: constants.spatial_radius,
            spatial_neighbors: constants.spatial_neighbors,
            temporal_reuse: constants.temporal_reuse,
            history_cap: constants.history_cap,
        }
    }
}

struct ReservoirHistory {
    buffers: [wgpu::Buffer; 2],
    bind_groups: [wgpu::BindGroup; 2],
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
                        min_binding_size: NonZeroU64::new(160),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<shader::RenderParams>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(REUSE_PIXEL_STRIDE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(REUSE_PIXEL_STRIDE),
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
        let create_pipeline = |entry_point: &str, write_mask| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry_point),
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
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let temporal_pipeline = create_pipeline("main_fs_temporal", wgpu::ColorWrites::empty());
        let pipeline = create_pipeline("main_fs", wgpu::ColorWrites::ALL);
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera basis"),
            size: 160,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let constants_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Render constants"),
            size: std::mem::size_of::<shader::RenderParams>() as u64,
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
            temporal_pipeline,
            scene_layout,
            scene_bind_group,
            frame_layout,
            history,
            extent,
            renderer: shader::RendererMode::Reference,
            camera_buffer,
            current_camera: None,
            previous_camera: None,
            reuse_settings: None,
            constants_buffer,
            vertex_buffer,
        })
    }

    fn reservoir_buffer_size(limits: &wgpu::Limits, extent: [u32; 2]) -> Result<u64> {
        ensure!(!extent.contains(&0), "Reuse pixel extent must be nonzero");
        ensure!(
            extent.iter().all(|&dimension| dimension <= limits.max_texture_dimension_2d),
            "Reuse pixel extent {extent:?} exceeds the device's texture extent limit {}",
            limits.max_texture_dimension_2d
        );
        ensure!(
            extent.iter().all(|&dimension| dimension <= (1 << 24)),
            "Reuse pixel extent {extent:?} cannot be represented exactly in the camera viewport"
        );
        let pixels = u64::from(extent[0]) * u64::from(extent[1]);
        ensure!(
            pixels <= u64::from(u32::MAX),
            "Reuse pixel extent {extent:?} exceeds the shader's pixel index limit"
        );
        let bytes = pixels.checked_mul(REUSE_PIXEL_STRIDE).context("Reuse pixel buffer size overflow")?;
        usize::try_from(bytes).context("Reuse pixel buffer exceeds the host address space")?;
        ensure!(
            bytes <= u64::from(limits.max_storage_buffer_binding_size),
            "Reuse pixel extent {extent:?} requires {bytes} bytes per buffer, exceeding the storage binding limit {}",
            limits.max_storage_buffer_binding_size
        );
        ensure!(
            bytes <= limits.max_buffer_size,
            "Reuse pixel extent {extent:?} requires {bytes} bytes per buffer, exceeding the buffer limit {}",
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
                label: Some(if index == 0 { "Temporal reuse pixels" } else { "Final reuse pixels" }),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let bind_groups = std::array::from_fn(|current| {
            context.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if current == 0 { "Temporal frame bindings" } else { "Spatial frame bindings" }),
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
            buffers,
            bind_groups,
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
        self.previous_camera = None;
        Ok(())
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
        &mut self,
        context: &GpuContext,
        camera: CameraView,
        constants: shader::RenderParams,
    ) {
        self.renderer = constants.renderer;
        let reuse_settings = ReuseSettings::from(&constants);
        if self.reuse_settings != Some(reuse_settings) {
            self.previous_camera = None;
            self.reuse_settings = Some(reuse_settings);
        }
        let extend = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        self.current_camera = Some([
            extend(camera.origin),
            extend(camera.direction),
            extend(camera.up),
            extend(camera.right),
            [0.0; 4],
        ]);
        self.write_cameras(context);
        context
            .queue
            .write_buffer(&self.constants_buffer, 0, bytemuck::bytes_of(&constants));
    }

    pub(super) fn write_cameras(&mut self, context: &GpuContext) {
        let Some(current) = self.current_camera.as_mut() else {
            return;
        };
        current[4] = [
            self.extent[0] as f32 / self.extent[1] as f32,
            self.extent[0] as f32,
            self.extent[1] as f32,
            if self.previous_camera.is_some() { 1.0 } else { 0.0 },
        ];
        let cameras = [*current, self.previous_camera.unwrap_or(*current)];
        context.queue.write_buffer(
            &self.camera_buffer,
            0,
            bytemuck::cast_slice(&cameras),
        );
    }

    pub fn frame_submitted(&mut self) {
        self.previous_camera = self.current_camera;
    }

    /// Captures have fixed camera/material settings; only their frame seed changes.
    pub fn write_seed(&mut self, context: &GpuContext, seed: u32) {
        self.write_cameras(context);
        context.queue.write_buffer(
            &self.constants_buffer,
            std::mem::offset_of!(shader::RenderParams, seed) as u64,
            bytemuck::bytes_of(&seed),
        );
    }

    /// Invalidates history; the next full-frame draw overwrites both packet buffers.
    pub(super) fn reset_history(&mut self) {
        self.previous_camera = None;
    }

    /// Encoded copies, unlike queue writes, preserve a distinct seed per draw.
    pub(super) fn copy_seed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        offset: u64,
    ) {
        encoder.copy_buffer_to_buffer(
            source,
            offset,
            &self.constants_buffer,
            std::mem::offset_of!(shader::RenderParams, seed) as u64,
            std::mem::size_of::<u32>() as u64,
        );
    }

    /// Copies the production temporal and final packets, in that order.
    pub(super) fn copy_reservoirs(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
    ) {
        let history = self.history.as_ref().expect("Cannot snapshot a zero-sized extent");
        let bytes = history.buffers[0].size();
        for (index, buffer) in history.buffers.iter().enumerate() {
            encoder.copy_buffer_to_buffer(buffer, 0, destination, index as u64 * bytes, bytes);
        }
    }

    pub fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<&wgpu::QuerySet>,
    ) {
        let history = self.history.as_ref().expect("Cannot draw a zero-sized reservoir extent");
        let restir = self.renderer == shader::RendererMode::RestirDI;
        if restir {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ReSTIR temporal"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timestamps.map(|query_set| wgpu::RenderPassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.temporal_pipeline);
            pass.set_bind_group(0, &self.scene_bind_group, &[]);
            pass.set_bind_group(1, &history.bind_groups[0], &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.draw(0..3, 0..1);
        }
        // Ending the temporal render pass makes all reservoir writes visible to
        // the spatial pass through wgpu's storage-buffer hazard tracking.
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(if restir { "ReSTIR spatial and display" } else { "Raymarch draw" }),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps.map(|query_set| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: Some(3),
            }),
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.scene_bind_group, &[]);
        pass.set_bind_group(1, &history.bind_groups[1], &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..3, 0..1);
    }
}
