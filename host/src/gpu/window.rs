use super::context::GpuContext;
use super::pass::RaymarchPass;
use super::resources::SceneResources;
use crate::render::{CameraView, RenderSettings, RendererMode};
use anyhow::{Context, Result};
use shader::SvoIndex;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::Window;

const GPU_TIMING_SAMPLE_COUNT: usize = 240;

struct Material {
    albedo_srgb: [u8; 3],
    metallic: f32,
    roughness: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            albedo_srgb: [255, 0, 0],
            metallic: 0.0,
            roughness: 0.5,
        }
    }
}

impl Material {
    fn linear_albedo(&self) -> [f32; 3] {
        let [r, g, b] = self.albedo_srgb;
        let [r, g, b, _] = egui::Rgba::from(egui::Color32::from_rgb(r, g, b)).to_array();
        [r, g, b]
    }
}

struct PendingScene {
    words: Vec<u32>,
    environment: Option<PathBuf>,
}

pub struct WgpuRenderer {
    pending: Option<PendingScene>,
    state: Option<WindowState>,
    svodag_depth: u32,
    material: Material,
    renderer: RendererMode,
    samples_per_pixel: u32,
    target_lod: f32,
    target_environment: bool,
    spatial_radius: f32,
    spatial_neighbors: u32,
    temporal_reuse: bool,
    history_cap: u32,
    seed: u32,
}

impl WgpuRenderer {
    pub fn new(
        _event_loop: &EventLoop<()>,
        words: &[u32],
        svodag_depth: u32,
        environment: Option<&Path>,
    ) -> Result<Self> {
        // Adapter selection must wait until winit can create a compatible surface.
        Ok(Self {
            pending: Some(PendingScene {
                words: words.to_vec(),
                environment: environment.map(Path::to_path_buf),
            }),
            state: None,
            svodag_depth,
            material: Material::default(),
            renderer: RendererMode::Reference,
            samples_per_pixel: 16,
            target_lod: 1.5,
            target_environment: true,
            spatial_radius: 16.0,
            spatial_neighbors: 4,
            temporal_reuse: true,
            history_cap: 20,
            seed: 0,
        })
    }

    /// Uploads edits only after the previous submitted frame has completed.
    pub fn sync_svodag(&mut self, words: &[u32], dirty: &[Range<usize>]) -> Result<()> {
        for range in dirty {
            anyhow::ensure!(
                range.start <= range.end && range.end <= words.len(),
                "SVODAG dirty range is outside the supplied snapshot"
            );
        }
        if let Some(state) = &mut self.state {
            if state.scene.sync(&state.context, words, dirty)? {
                state.raymarch.rebind_scene(&state.context, &state.scene);
            }
        } else if let Some(pending) = &mut self.pending {
            if pending.words.len() != words.len() {
                pending.words.clear();
                pending.words.extend_from_slice(words);
            } else {
                for range in dirty {
                    pending.words[range.clone()].copy_from_slice(&words[range.clone()]);
                }
            }
        }
        Ok(())
    }

    pub fn resumed(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        if let Some(state) = &mut self.state {
            state.needs_configure = true;
            state.window.request_redraw();
        } else {
            let pending = self.pending.as_ref().context("Missing initial scene")?;
            let state = WindowState::new(event_loop, pending)?;
            self.state = Some(state);
            self.pending = None;
        }
        Ok(())
    }

    pub fn resized(&mut self) -> Result<()> {
        if let Some(state) = &mut self.state {
            state.needs_configure = true;
        }
        Ok(())
    }

    pub fn window_event(&mut self, event: &WindowEvent) -> bool {
        self.state.as_mut().is_some_and(|state| {
            let response = state.egui_state.on_window_event(&state.window, event);
            if response.repaint {
                state.window.request_redraw();
            }
            response.consumed
        })
    }

    pub fn request_redraw(&self) {
        if let Some(state) = &self.state {
            state.window.request_redraw();
        }
    }

    pub fn redraw(&mut self, roots: &[SvoIndex], camera: CameraView, fps: f32) -> Result<bool> {
        let Some(&root) = roots.first() else {
            return Ok(false);
        };
        let state = self.state.as_mut().context("Renderer is not resumed")?;
        if !state.configure()? {
            return Ok(false);
        }
        let frame = match state.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                state.needs_configure = true;
                return Ok(false);
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        state.needs_configure |= frame.suboptimal;
        let target = frame.texture.create_view(&Default::default());
        let raw_input = state.egui_state.take_egui_input(&state.window);
        let output = state.egui_context.run(raw_input, |ctx| {
            egui::Window::new("Voxelf")
                .default_pos([12.0, 12.0])
                .max_height((ctx.screen_rect().height() - 24.0).max(1.0))
                .vscroll(true)
                .show(ctx, |ui| {
                    ui.heading("Voxelf");
                    ui.label(format!("SVoDAG depth: {}", self.svodag_depth));
                    ui.label(format!("Root objects: {}", roots.len()));
                    ui.label(format!(
                        "Camera: {:.2}, {:.2}, {:.2}",
                        camera.origin[0], camera.origin[1], camera.origin[2]
                    ));
                    ui.label(format!("Environment: {}", state.scene.environment.source));
                    let extent = state.scene.environment.extent;
                    ui.label(format!("Environment size: {}x{}", extent[0], extent[1]));
                    ui.label(format!("FPS: {:.0}", fps));
                    ui.separator();
                    ui.heading("Renderer");
                    ui.radio_value(
                        &mut self.renderer,
                        RendererMode::Reference,
                        "Reference direct illumination",
                    );
                    ui.radio_value(&mut self.renderer, RendererMode::RestirDI, "ReSTIR DI");
                    ui.radio_value(&mut self.renderer, RendererMode::Albedo, "Albedo debug");
                    let mut settings_changed = ui
                        .add(
                            egui::Slider::new(&mut self.samples_per_pixel, 1..=1024)
                                .text("Samples per pixel"),
                        )
                        .changed();
                    if self.renderer == RendererMode::RestirDI {
                        settings_changed |= ui
                            .checkbox(
                                &mut self.target_environment,
                                "Evaluate environment in target",
                            )
                            .changed();
                        let max_lod = extent[0].max(extent[1]).ilog2() as f32;
                        settings_changed |= ui
                            .add_enabled(
                                self.target_environment,
                                egui::Slider::new(&mut self.target_lod, 0.0..=max_lod)
                                    .text("Target environment LOD"),
                            )
                            .changed();
                        settings_changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.spatial_neighbors,
                                    0..=shader::kernels::MAX_SPATIAL_NEIGHBORS,
                                )
                                .text("Spatial neighbors"),
                            )
                            .on_hover_text(
                                "Neighbor count is the number of attempts; rejected, duplicate, \
                                 and self sources reduce the accepted count. Zero disables spatial reuse.",
                            )
                            .changed();
                        settings_changed |= ui
                            .add(
                                egui::Slider::new(&mut self.spatial_radius, 0.0..=128.0)
                                    .text("Spatial radius (physical pixels)"),
                            )
                            .changed();
                        settings_changed |= ui
                            .checkbox(&mut self.temporal_reuse, "Temporal reuse")
                            .changed();
                        settings_changed |= ui
                            .add_enabled(
                                self.temporal_reuse,
                                egui::Slider::new(&mut self.history_cap, 1..=256)
                                    .text("Temporal history cap"),
                            )
                            .changed();
                    }
                    if let Some(timing) = &mut state.timing {
                        timing.history.set_renderer(self.renderer);
                        if settings_changed {
                            timing.history.reset();
                        }
                        if let Some(summary) = timing.history.summary() {
                            if let Some(temporal) = summary.temporal {
                                ui.label(format!(
                                    "GPU Temporal: {:.2} ms (mean {:.2} ms)",
                                    temporal.latest_ms, temporal.mean_ms
                                ));
                            }
                            let draw_label = match self.renderer {
                                RendererMode::RestirDI => "Spatial",
                                RendererMode::Reference => "Reference draw",
                                RendererMode::Albedo => "Albedo draw",
                            };
                            ui.label(format!(
                                "GPU {}: {:.2} ms (mean {:.2} ms)",
                                draw_label, summary.draw.latest_ms, summary.draw.mean_ms
                            ));
                            ui.label(format!("GPU Total: {:.2} ms", summary.total.latest_ms));
                            ui.label(format!(
                                "Total Mean/P50/P95/Max: {:.2}/{:.2}/{:.2}/{:.2} ms",
                                summary.total.mean_ms,
                                summary.total.p50_ms,
                                summary.total.p95_ms,
                                summary.total.max_ms
                            ));
                            ui.label(format!(
                                "GPU-only capacity: {:.0} FPS",
                                1000.0 / summary.total.mean_ms
                            ));
                        } else {
                            ui.label("GPU timing: waiting for first sample");
                        }
                    } else {
                        ui.label("GPU timing: unavailable (timestamp queries unsupported)");
                    }
                    ui.separator();
                    ui.heading("Material");
                    ui.horizontal(|ui| {
                        ui.label("Albedo");
                        ui.color_edit_button_srgb(&mut self.material.albedo_srgb);
                    });
                    ui.add(egui::Slider::new(&mut self.material.metallic, 0.0..=1.0).text("Metallic"));
                    ui.add(egui::Slider::new(&mut self.material.roughness, 0.0..=1.0).text("Roughness"));
                    ui.separator();
                    ui.label("W/A/S/D move, Q/E rise/drop, left mouse drag looks around. Z removes / X adds voxel at view center.");
                });
        });
        state
            .egui_state
            .handle_platform_output(&state.window, output.platform_output);
        let paint_jobs = state
            .egui_context
            .tessellate(output.shapes, output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [state.config.width, state.config.height],
            pixels_per_point: output.pixels_per_point,
        };
        for (id, delta) in &output.textures_delta.set {
            state.egui_renderer.update_texture(
                &state.context.device,
                &state.context.queue,
                *id,
                delta,
            );
        }
        let settings = RenderSettings {
            camera,
            renderer: self.renderer,
            material: crate::render::Material {
                albedo: self.material.linear_albedo(),
                metallic: self.material.metallic,
                roughness: self.material.roughness,
            },
            samples_per_pixel: self.samples_per_pixel,
            target_lod: self.target_lod,
            target_environment: self.target_environment,
            spatial_radius: self.spatial_radius,
            spatial_neighbors: self.spatial_neighbors,
            temporal_reuse: self.temporal_reuse,
            history_cap: self.history_cap,
        };
        state.raymarch.write_frame(
            &state.context,
            camera,
            settings.shader_params(
                self.svodag_depth, root, !state.config.format.is_srgb(), self.seed, false,
            ),
        );
        let mut encoder =
            state
                .context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Voxelf frame"),
                });
        let gui_commands = state.egui_renderer.update_buffers(
            &state.context.device,
            &state.context.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        let timestamps = state.timing.as_ref().map(|timing| &timing.query_set);
        state.raymarch.record(&mut encoder, &target, timestamps);
        {
            // The overlay must load, not clear, the completed scene attachment.
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Voxelf GUI"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            state.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        if let Some(timing) = &state.timing {
            // Resolve only queries written by this mode. Every resolve starts at
            // offset zero to satisfy QUERY_RESOLVE_BUFFER_ALIGNMENT.
            let queries = if self.renderer == RendererMode::RestirDI { 0..4 } else { 2..4 };
            let bytes = u64::from(queries.end - queries.start) * 8;
            encoder.resolve_query_set(&timing.query_set, queries, &timing.resolve, 0);
            encoder.copy_buffer_to_buffer(&timing.resolve, 0, &timing.readback, 0, bytes);
        }
        let submission = state.context.queue.submit(
            gui_commands
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        state.raymarch.frame_submitted();
        if let Some(timing) = &state.timing {
            let sender = timing.sender.clone();
            timing
                .readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
        }
        state.window.pre_present_notify();
        frame.present();
        // One in-flight frame keeps camera/storage writes and subsequent scene edits safe.
        state
            .context
            .device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
        self.seed = self.seed.wrapping_add(1);
        for id in &output.textures_delta.free {
            state.egui_renderer.free_texture(id);
        }
        if let Some(timing) = &mut state.timing {
            timing.finish()?;
        }
        Ok(true)
    }
}

struct WindowState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    context: GpuContext,
    scene: SceneResources,
    raymarch: RaymarchPass,
    config: wgpu::SurfaceConfiguration,
    needs_configure: bool,
    egui_context: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    timing: Option<GpuTiming>,
}

impl WindowState {
    fn new(event_loop: &ActiveEventLoop, pending: &PendingScene) -> Result<Self> {
        let window =
            Arc::new(event_loop.create_window(Window::default_attributes().with_title("Voxelf"))?);
        let instance = GpuContext::instance();
        let surface = instance.create_surface(window.clone())?;
        let context = GpuContext::new(instance, Some(&surface))?;
        let capabilities = surface.get_capabilities(&context.adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| capabilities.formats.first().copied())
            .context("Surface reported no formats")?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: window.inner_size().width,
            height: window.inner_size().height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: *capabilities
                .alpha_modes
                .first()
                .context("Surface reported no alpha modes")?,
            view_formats: vec![],
        };
        let scene = SceneResources::new(&context, &pending.words, pending.environment.as_deref())?;
        let raymarch = RaymarchPass::new(
            &context,
            &scene,
            format,
            [config.width, config.height],
        )?;
        let egui_context = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_context.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(context.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(&context.device, format, None, 1, false);
        let timing = context
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTiming::new(&context));
        let mut state = Self {
            window,
            surface,
            context,
            scene,
            raymarch,
            config,
            needs_configure: true,
            egui_context,
            egui_state,
            egui_renderer,
            timing,
        };
        state.configure()?;
        state.window.request_redraw();
        Ok(state)
    }

    fn configure(&mut self) -> Result<bool> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(false);
        }
        if self.needs_configure
            || size.width != self.config.width
            || size.height != self.config.height
        {
            let limit = self.context.device.limits().max_texture_dimension_2d;
            anyhow::ensure!(
                size.width <= limit && size.height <= limit,
                "Window exceeds the device texture extent limit"
            );
            self.raymarch
                .resize(&self.context, [size.width, size.height])?;
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.context.device, &self.config);
            self.needs_configure = false;
        }
        Ok(true)
    }
}

struct GpuTiming {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    sender: mpsc::SyncSender<std::result::Result<(), wgpu::BufferAsyncError>>,
    receiver: mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    period_ns: f64,
    history: GpuTimingHistory,
}

#[derive(Clone, Copy, Default)]
struct GpuTimingSample {
    total_ms: f64,
    temporal_ms: Option<f64>,
    draw_ms: f64,
}

impl GpuTimingSample {
    /// Non-ReSTIR resolves compact queries 2/3 into the first two entries.
    fn decode(timestamps: &[u64], renderer: RendererMode, period_ns: f64) -> Self {
        let elapsed = |start: usize, end: usize| {
            timestamps[end].wrapping_sub(timestamps[start]) as f64 * period_ns / 1_000_000.0
        };
        if renderer == RendererMode::RestirDI {
            Self {
                total_ms: elapsed(0, 3),
                temporal_ms: Some(elapsed(0, 1)),
                draw_ms: elapsed(2, 3),
            }
        } else {
            let draw_ms = elapsed(0, 1);
            Self { total_ms: draw_ms, temporal_ms: None, draw_ms }
        }
    }
}

struct GpuTimingHistory {
    renderer: RendererMode,
    samples: [GpuTimingSample; GPU_TIMING_SAMPLE_COUNT],
    next: usize,
    count: usize,
}

struct GpuTimingSummary {
    latest_ms: f64,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    max_ms: f64,
}

struct GpuPassTimingSummary {
    latest_ms: f64,
    mean_ms: f64,
}

struct GpuFrameTimingSummary {
    total: GpuTimingSummary,
    temporal: Option<GpuPassTimingSummary>,
    draw: GpuPassTimingSummary,
}

impl GpuTiming {
    fn new(context: &GpuContext) -> Self {
        let query_set = context.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Voxelf draw timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        });
        let resolve = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voxelf resolved timestamps"),
            size: 32,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voxelf timestamp readback"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (sender, receiver) = mpsc::sync_channel(1);
        Self {
            query_set,
            resolve,
            readback,
            sender,
            receiver,
            period_ns: f64::from(context.queue.get_timestamp_period()),
            history: GpuTimingHistory::new(),
        }
    }

    fn finish(&mut self) -> Result<()> {
        self.receiver
            .recv()
            .context("Timestamp mapping callback disconnected")??;
        let timestamp_count = if self.history.renderer == RendererMode::RestirDI { 4 } else { 2 };
        let mapped = self.readback.slice(..timestamp_count as u64 * 8).get_mapped_range();
        let mut timestamps = [0_u64; 4];
        for (timestamp, bytes) in timestamps.iter_mut().zip(mapped.chunks_exact(8)) {
            *timestamp = u64::from_ne_bytes(bytes.try_into()?);
        }
        let sample = GpuTimingSample::decode(
            &timestamps[..timestamp_count],
            self.history.renderer,
            self.period_ns,
        );
        drop(mapped);
        self.readback.unmap();
        self.history.push(sample);
        Ok(())
    }
}

impl GpuTimingHistory {
    fn new() -> Self {
        Self {
            renderer: RendererMode::Reference,
            samples: [GpuTimingSample::default(); GPU_TIMING_SAMPLE_COUNT],
            next: 0,
            count: 0,
        }
    }

    fn set_renderer(&mut self, renderer: RendererMode) {
        if renderer != self.renderer {
            self.renderer = renderer;
            self.reset();
        }
    }

    fn reset(&mut self) {
        self.next = 0;
        self.count = 0;
    }

    fn push(&mut self, sample: GpuTimingSample) {
        self.samples[self.next] = sample;
        self.next = (self.next + 1) % GPU_TIMING_SAMPLE_COUNT;
        self.count = (self.count + 1).min(GPU_TIMING_SAMPLE_COUNT);
    }

    fn summary(&self) -> Option<GpuFrameTimingSummary> {
        if self.count == 0 {
            return None;
        }
        let mut sorted = [0.0; GPU_TIMING_SAMPLE_COUNT];
        for (value, sample) in sorted.iter_mut().zip(&self.samples[..self.count]) {
            *value = sample.total_ms;
        }
        let sorted = &mut sorted[..self.count];
        sorted.sort_unstable_by(f64::total_cmp);
        let latest = self.samples[(self.next + GPU_TIMING_SAMPLE_COUNT - 1) % GPU_TIMING_SAMPLE_COUNT];
        let samples = &self.samples[..self.count];
        Some(GpuFrameTimingSummary {
            total: GpuTimingSummary {
                latest_ms: latest.total_ms,
                mean_ms: sorted.iter().sum::<f64>() / self.count as f64,
                p50_ms: sorted[(self.count - 1) * 50 / 100],
                p95_ms: sorted[(self.count - 1) * 95 / 100],
                max_ms: sorted[self.count - 1],
            },
            temporal: latest.temporal_ms.map(|latest_ms| GpuPassTimingSummary {
                latest_ms,
                mean_ms: samples.iter().filter_map(|sample| sample.temporal_ms).sum::<f64>()
                    / self.count as f64,
            }),
            draw: GpuPassTimingSummary {
                latest_ms: latest.draw_ms,
                mean_ms: samples.iter().map(|sample| sample.draw_ms).sum::<f64>() / self.count as f64,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuTimingHistory, GpuTimingSample, Material, RendererMode, GPU_TIMING_SAMPLE_COUNT};

    #[test]
    fn material_albedo_is_converted_from_srgb_to_linear() {
        let material = Material {
            albedo_srgb: [0, 128, 255],
            ..Material::default()
        };
        let linear = material.linear_albedo();
        assert_eq!(linear[0], 0.0);
        assert!((linear[1] - 0.215_86).abs() < 0.000_1);
        assert_eq!(linear[2], 1.0);
    }

    #[test]
    fn restir_total_includes_gap_between_passes() {
        let sample = GpuTimingSample::decode(&[10, 30, 40, 70], RendererMode::RestirDI, 1_000_000.0);
        assert_eq!(sample.temporal_ms, Some(20.0));
        assert_eq!(sample.draw_ms, 30.0);
        assert_eq!(sample.total_ms, 60.0);
    }

    #[test]
    fn single_draw_decodes_only_current_queries_and_handles_counter_wrap() {
        for renderer in [RendererMode::Reference, RendererMode::Albedo] {
            let sample = GpuTimingSample::decode(&[u64::MAX - 4, 5], renderer, 1_000_000.0);
            assert_eq!(sample.temporal_ms, None);
            assert_eq!(sample.draw_ms, 10.0);
            assert_eq!(sample.total_ms, sample.draw_ms);
        }
    }

    #[test]
    fn timing_history_resets_between_modes_and_stays_bounded() {
        let mut history = GpuTimingHistory::new();
        history.set_renderer(RendererMode::RestirDI);
        history.push(GpuTimingSample::decode(
            &[0, 20, 30, 60],
            RendererMode::RestirDI,
            1_000_000.0,
        ));
        history.set_renderer(RendererMode::RestirDI);
        assert!(history.summary().unwrap().temporal.is_some());
        history.set_renderer(RendererMode::Reference);
        assert!(history.summary().is_none());
        history.push(GpuTimingSample::decode(&[0, 10], RendererMode::Reference, 1_000_000.0));
        for _ in 0..GPU_TIMING_SAMPLE_COUNT {
            history.push(GpuTimingSample::decode(&[0, 2], RendererMode::Reference, 1_000_000.0));
        }
        let summary = history.summary().unwrap();
        assert_eq!(history.count, GPU_TIMING_SAMPLE_COUNT);
        assert!(summary.temporal.is_none());
        assert_eq!(summary.total.mean_ms, 2.0);
        assert_eq!(summary.draw.mean_ms, 2.0);
        history.set_renderer(RendererMode::Albedo);
        assert!(history.summary().is_none());
        history.set_renderer(RendererMode::RestirDI);
        assert!(history.summary().is_none());
    }
}
