use super::{FrameTiming, ReuseSnapshot};
use crate::gpu::{context::GpuContext, pass::RaymarchPass, resources::SceneResources};
use crate::render::{RenderSettings, RendererMode};
use anyhow::{ensure, Context, Result};
use shader::integrator::ReusePixel;
use std::sync::mpsc;

const SEED_BYTES: u64 = std::mem::size_of::<u32>() as u64;
const TIMESTAMP_BYTES: u64 = 4 * std::mem::size_of::<u64>() as u64;
const QUERY_STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;

pub(super) struct GpuRunner<'a> {
    context: &'a GpuContext,
    pass: RaymarchPass,
    texture: wgpu::Texture,
    target: wgpu::TextureView,
    extent: [u32; 2],
    linear: bool,
    settings: Option<RenderSettings>,
    padded_bytes_per_row: u32,
    image_readback: Option<wgpu::Buffer>,
    reservoir_readback: Option<wgpu::Buffer>,
    seeds: Vec<u32>,
    seed_upload: wgpu::Buffer,
    timing: Option<TimingBuffers>,
    map_sender: mpsc::SyncSender<std::result::Result<(), wgpu::BufferAsyncError>>,
    map_receiver: mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
}

struct TimingBuffers {
    queries: Vec<wgpu::QuerySet>,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl<'a> GpuRunner<'a> {
    pub(super) fn new(
        context: &'a GpuContext,
        scene: &SceneResources,
        extent: [u32; 2],
        linear: bool,
        timed_frames: usize,
    ) -> Result<Self> {
        ensure!(!extent.contains(&0), "Benchmark extent must be nonzero");
        let format = if linear {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Bgra8UnormSrgb
        };
        let pass = RaymarchPass::new(context, scene, format, extent)?;
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        ensure!(
            context
                .adapter
                .get_texture_format_features(format)
                .allowed_usages
                .contains(usage),
            "Adapter cannot render and read back {format:?}"
        );
        let row_bytes = extent[0]
            .checked_mul(std::mem::size_of::<[f32; 4]>() as u32)
            .context("Benchmark row size overflow")?;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = row_bytes
            .checked_add(alignment - 1)
            .context("Benchmark row padding overflow")?
            / alignment
            * alignment;
        let image_bytes = u64::from(padded_bytes_per_row) * u64::from(extent[1]);
        let packet_bytes =
            u64::from(extent[0]) * u64::from(extent[1]) * std::mem::size_of::<ReusePixel>() as u64;
        let limits = context.device.limits();
        ensure!(
            image_bytes <= limits.max_buffer_size && packet_bytes * 2 <= limits.max_buffer_size,
            "Benchmark readback exceeds the device's buffer limit"
        );
        usize::try_from(image_bytes).context("Benchmark image exceeds the host address space")?;
        usize::try_from(packet_bytes * 2)
            .context("Benchmark packets exceed the host address space")?;
        let texture = context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Benchmark render target"),
            size: wgpu::Extent3d {
                width: extent[0],
                height: extent[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let target = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let image_readback =
            linear.then(|| readback(context, "Benchmark radiance readback", image_bytes));
        let seed_capacity = timed_frames.max(1);
        let seed_bytes = (seed_capacity as u64)
            .checked_mul(SEED_BYTES)
            .context("Seed upload size overflow")?;
        ensure!(
            seed_bytes <= limits.max_buffer_size,
            "Seed upload exceeds the device buffer limit"
        );
        let seed_upload = seed_buffer(context, seed_bytes);
        let timing = if timed_frames == 0 {
            None
        } else {
            ensure!(
                context
                    .device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY),
                "Benchmark timing requires GPU timestamp queries"
            );
            let bytes = (timed_frames as u64)
                .checked_mul(QUERY_STRIDE)
                .context("Timestamp buffer size overflow")?;
            ensure!(
                bytes <= limits.max_buffer_size,
                "Timestamp readback exceeds the device buffer limit"
            );
            Some(TimingBuffers {
                queries: (0..timed_frames)
                    .map(|_| {
                        context.device.create_query_set(&wgpu::QuerySetDescriptor {
                            label: Some("Benchmark frame timestamps"),
                            ty: wgpu::QueryType::Timestamp,
                            count: 4,
                        })
                    })
                    .collect(),
                resolve: context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Benchmark resolved timestamps"),
                    size: bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: readback(context, "Benchmark timestamp readback", bytes),
            })
        };
        let (map_sender, map_receiver) = mpsc::sync_channel(1);
        Ok(Self {
            context,
            pass,
            texture,
            target,
            extent,
            linear,
            settings: None,
            padded_bytes_per_row,
            image_readback,
            reservoir_readback: None,
            seeds: Vec::with_capacity(seed_capacity),
            seed_upload,
            timing,
            map_sender,
            map_receiver,
        })
    }

    pub(super) fn configure(
        &mut self,
        settings: RenderSettings,
        depth: u32,
        root: shader::SvoIndex,
    ) -> Result<()> {
        ensure!(
            (1..=1024).contains(&settings.samples_per_pixel),
            "Samples per pixel must be within 1..=1024"
        );
        self.pass.reset_history();
        self.pass.write_frame(
            self.context,
            settings.camera,
            settings.shader_params(depth, root, false, 0, self.linear),
        );
        self.settings = Some(settings);
        Ok(())
    }

    pub(super) fn batch(
        &mut self,
        seed: u32,
        frames: usize,
        timed: bool,
    ) -> Result<Vec<FrameTiming>> {
        let settings = self
            .settings
            .context("Configure the benchmark runner before rendering")?;
        if timed {
            ensure!(
                self.timing
                    .as_ref()
                    .is_some_and(|timing| frames <= timing.queries.len()),
                "Timed batch exceeds the configured timestamp capacity"
            );
        }
        if frames == 0 {
            return Ok(Vec::new());
        }
        let seed_bytes = (frames as u64)
            .checked_mul(SEED_BYTES)
            .context("Seed upload size overflow")?;
        ensure!(
            seed_bytes <= self.context.device.limits().max_buffer_size,
            "Seed upload exceeds the device buffer limit"
        );
        if seed_bytes > self.seed_upload.size() {
            self.seed_upload = seed_buffer(self.context, seed_bytes);
        }
        self.seeds.clear();
        self.seeds
            .extend((0..frames).map(|index| seed.wrapping_add(index as u32)));
        self.context
            .queue
            .write_buffer(&self.seed_upload, 0, bytemuck::cast_slice(&self.seeds));
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Benchmark frame batch"),
                });
        let restir = settings.renderer == RendererMode::RestirDI;
        for index in 0..frames {
            self.pass
                .copy_seed(&mut encoder, &self.seed_upload, index as u64 * SEED_BYTES);
            let queries = if timed {
                Some(&self.timing.as_ref().unwrap().queries[index])
            } else {
                None
            };
            self.pass.record(&mut encoder, &self.target, queries);
            if let Some(queries) = queries {
                encoder.resolve_query_set(
                    queries,
                    if restir { 0..4 } else { 2..4 },
                    &self.timing.as_ref().unwrap().resolve,
                    index as u64 * QUERY_STRIDE,
                );
            }
        }
        if timed {
            let timing = self.timing.as_ref().unwrap();
            encoder.copy_buffer_to_buffer(
                &timing.resolve,
                0,
                &timing.readback,
                0,
                frames as u64 * QUERY_STRIDE,
            );
        }
        self.context.queue.submit([encoder.finish()]);
        self.pass.frame_submitted();
        // The fixed camera now has valid history. In particular, the batch after
        // the initial priming draw must not keep viewport.w at zero.
        self.pass.write_cameras(self.context);
        if !timed {
            return Ok(Vec::new());
        }
        let timing = self.timing.as_ref().unwrap();
        self.map(&timing.readback)?;
        let mapped = timing.readback.slice(..).get_mapped_range();
        let period = f64::from(self.context.queue.get_timestamp_period()) / 1_000_000.0;
        let mut values = Vec::with_capacity(frames);
        for bytes in mapped.chunks_exact(QUERY_STRIDE as usize).take(frames) {
            let timestamps: &[u64] = bytemuck::cast_slice(&bytes[..TIMESTAMP_BYTES as usize]);
            let elapsed = |start: usize, end: usize| {
                timestamps[end].wrapping_sub(timestamps[start]) as f64 * period
            };
            values.push(if restir {
                FrameTiming {
                    total_ms: elapsed(0, 3),
                    temporal_ms: elapsed(0, 1),
                    spatial_ms: elapsed(2, 3),
                }
            } else {
                FrameTiming {
                    total_ms: elapsed(0, 1),
                    temporal_ms: 0.0,
                    spatial_ms: elapsed(0, 1),
                }
            });
        }
        drop(mapped);
        timing.readback.unmap();
        Ok(values)
    }

    pub(super) fn frame(
        &mut self,
        seed: u32,
        mut consume: impl FnMut(usize, &[[f32; 4]]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            self.settings.is_some(),
            "Configure the benchmark runner before rendering"
        );
        let staging = self
            .image_readback
            .as_ref()
            .context("Linear readback requires a linear runner")?;
        self.pass.write_seed(self.context, seed);
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Benchmark quality frame"),
                });
        self.pass.record(&mut encoder, &self.target, None);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.extent[1]),
                },
            },
            self.texture.size(),
        );
        self.context.queue.submit([encoder.finish()]);
        self.pass.frame_submitted();
        self.pass.write_cameras(self.context);
        self.map(staging)?;
        let result = (|| {
            let mapped = staging.slice(..).get_mapped_range();
            let row_bytes = self.extent[0] as usize * std::mem::size_of::<[f32; 4]>();
            for (row, bytes) in mapped
                .chunks_exact(self.padded_bytes_per_row as usize)
                .enumerate()
            {
                consume(row, bytemuck::cast_slice(&bytes[..row_bytes]))?;
            }
            Ok(())
        })();
        staging.unmap();
        result
    }

    pub(super) fn snapshot(&mut self) -> Result<ReuseSnapshot> {
        let settings = self
            .settings
            .context("Configure the benchmark runner before taking a snapshot")?;
        ensure!(
            settings.renderer == RendererMode::RestirDI,
            "Reservoir snapshots require ReSTIR DI"
        );
        let pixels = self.extent[0] as usize * self.extent[1] as usize;
        if self.reservoir_readback.is_none() {
            self.reservoir_readback = Some(readback(
                self.context,
                "Benchmark reservoir readback",
                pixels as u64 * std::mem::size_of::<ReusePixel>() as u64 * 2,
            ));
        }
        let staging = self.reservoir_readback.as_ref().unwrap();
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Benchmark reservoir snapshot"),
                });
        self.pass.copy_reservoirs(&mut encoder, staging);
        self.context.queue.submit([encoder.finish()]);
        self.map(staging)?;
        let result = (|| {
            let mapped = staging.slice(..).get_mapped_range();
            let packets: &[ReusePixel] = bytemuck::cast_slice(&mapped);
            let (temporal, final_pixels) = packets.split_at(pixels);
            let initial = settings.samples_per_pixel;
            let temporal_enabled = settings.temporal_reuse && settings.history_cap > 0;
            let max_temporal = u64::from(initial)
                + if temporal_enabled {
                    u64::from(settings.history_cap)
                } else {
                    0
                };
            let spatial_enabled = settings.spatial_neighbors > 0 && settings.spatial_radius > 0.0;
            let max_neighbors = u64::from(
                settings
                    .spatial_neighbors
                    .min(shader::kernels::MAX_SPATIAL_NEIGHBORS),
            );
            let mut geometry_mask = Vec::with_capacity(pixels);
            let mut reusable_pixels = 0;
            let mut accepted = 0;
            let mut expansion = 0.0;
            for (index, (temporal, final_pixel)) in temporal.iter().zip(final_pixels).enumerate() {
                let found = temporal.surface.found();
                geometry_mask.push(found);
                ensure!(
                    found == final_pixel.surface.found(),
                    "Surface coverage changed between passes at pixel {index}"
                );
                let tm = temporal.reservoir.m;
                let fm = final_pixel.reservoir.m;
                if !found {
                    ensure!(
                        tm == 0 && fm == 0,
                        "Sky reservoir has nonzero confidence at pixel {index}"
                    );
                    continue;
                }
                ensure!(
                    tm >= initial && u64::from(tm) <= max_temporal,
                    "Temporal confidence {tm} outside {initial}..={max_temporal} at pixel {index}"
                );
                if !temporal_enabled {
                    ensure!(
                        tm == initial,
                        "Disabled temporal reuse changed confidence at pixel {index}"
                    );
                }
                if !spatial_enabled {
                    ensure!(
                        fm == tm,
                        "Disabled spatial reuse changed confidence at pixel {index}"
                    );
                }
                ensure!(
                    fm >= tm && u64::from(fm) <= u64::from(tm) + max_neighbors * max_temporal,
                    "Spatial confidence outside source confidence bounds at pixel {index}"
                );
                if temporal.surface.is_reusable() {
                    reusable_pixels += 1;
                    accepted += usize::from(tm > initial);
                    // Temporal source M varies: this is confidence expansion,
                    // not a count of accepted spatial neighbors.
                    expansion += f64::from(fm) / f64::from(tm) - 1.0;
                }
            }
            let denominator = reusable_pixels.max(1) as f64;
            Ok(ReuseSnapshot {
                geometry_mask,
                reusable_pixels,
                temporal_acceptance: accepted as f64 / denominator,
                confidence_expansion: expansion / denominator,
            })
        })();
        staging.unmap();
        result
    }

    fn map(&self, buffer: &wgpu::Buffer) -> Result<()> {
        let sender = self.map_sender.clone();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        let _ = self.context.device.poll(wgpu::Maintain::Wait);
        self.map_receiver
            .recv()
            .context("Waiting for benchmark readback")?
            .context("Mapping benchmark readback")
    }
}

fn readback(context: &GpuContext, label: &str, size: u64) -> wgpu::Buffer {
    context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

fn seed_buffer(context: &GpuContext, size: u64) -> wgpu::Buffer {
    context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Benchmark per-frame seeds"),
        size,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svodag::Svodag;
    use glam::uvec3;

    struct TestEnvironment(std::path::PathBuf);

    impl TestEnvironment {
        fn new() -> Result<Self> {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let path =
                std::env::temp_dir().join(format!("voxelf-gpu-{}-{stamp}.hdr", std::process::id()));
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            let fixture = Self(path);
            // Nonuniform positive radiance makes mip levels differ without changing support.
            let pixels: Vec<_> = (0..8)
                .flat_map(|y| {
                    (0..16).map(move |x| {
                        let red = if (x + 3 * y) % 7 == 0 {
                            128.0
                        } else {
                            1.0 + (2 * x + y) as f32
                        };
                        image::Rgb([red, 1.0 + y as f32, 1.0 + x as f32])
                    })
                })
                .collect();
            image::codecs::hdr::HdrEncoder::new(file).encode(&pixels, 16, 8)?;
            Ok(fixture)
        }
    }

    impl Drop for TestEnvironment {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn solid_cube() -> (Svodag, shader::SvoIndex) {
        let mut dag = Svodag::new(2);
        let mut root = None;
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    root = Some(dag.insert(root.as_ref(), uvec3(x, y, z), 2));
                }
            }
        }
        (dag, root.unwrap())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn matching_normals_reuse_static_history_and_obey_confidence_bounds() -> Result<()> {
        let context = GpuContext::new(GpuContext::instance(), None)?;
        let (dag, root) = solid_cube();
        let scene = SceneResources::new(&context, dag.data(), None)?;
        let mut runner = GpuRunner::new(&context, &scene, [37, 29], true, 2)?;
        let base = RenderSettings {
            renderer: RendererMode::RestirDI,
            samples_per_pixel: 4,
            spatial_neighbors: 0,
            temporal_reuse: true,
            ..RenderSettings::default()
        };
        for (temporal, cap, neighbors, radius) in [
            (true, 20, 0, 16.0),
            (false, 20, 0, 16.0),
            (true, 0, 0, 16.0),
            (true, 1, 0, 16.0),
            (true, 20, 4, 0.0),
            (true, 20, 4, 8.0),
        ] {
            runner.configure(
                RenderSettings {
                    temporal_reuse: temporal,
                    history_cap: cap,
                    spatial_neighbors: neighbors,
                    spatial_radius: radius,
                    ..base
                },
                dag.depth,
                root,
            )?;
            runner.batch(100, 1, false)?;
            let primed = runner.snapshot()?;
            assert_eq!(
                primed.temporal_acceptance, 0.0,
                "History must reset between cases"
            );
            // Deliberately longer than the timestamp capacity: untimed warmups
            // must not index the per-timed-frame query sets.
            runner.batch(101, 8, false)?;
            let snapshot = runner.snapshot()?;
            assert!(snapshot.reusable_pixels > 100);
            if temporal && cap > 0 {
                assert!(
                    snapshot.temporal_acceptance > 0.99,
                    "Matching static normals rejected history: {}",
                    snapshot.temporal_acceptance
                );
            } else {
                assert_eq!(snapshot.temporal_acceptance, 0.0);
            }
            if neighbors == 0 || radius == 0.0 {
                assert_eq!(snapshot.confidence_expansion, 0.0);
            } else {
                assert!(snapshot.confidence_expansion > 0.0);
                let bound = f64::from(neighbors) * f64::from(base.samples_per_pixel + cap)
                    / f64::from(base.samples_per_pixel);
                assert!(snapshot.confidence_expansion <= bound);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn singleton_ris_matches_reference_across_target_options() -> Result<()> {
        let context = GpuContext::new(GpuContext::instance(), None)?;
        let (dag, root) = solid_cube();
        let environment = TestEnvironment::new()?;
        let scene = SceneResources::new(&context, dag.data(), Some(&environment.0))?;
        let extent = [37, 29];
        let mut runner = GpuRunner::new(&context, &scene, extent, true, 0)?;
        let base = RenderSettings {
            samples_per_pixel: 1,
            spatial_neighbors: 0,
            temporal_reuse: false,
            ..RenderSettings::default()
        };
        let mut reference = vec![[0.0_f32; 4]; extent[0] as usize * extent[1] as usize];
        for seed in [0, 17, u32::MAX] {
            runner.configure(base, dag.depth, root)?;
            runner.frame(seed, |row, pixels| {
                let start = row * extent[0] as usize;
                reference[start..start + pixels.len()].copy_from_slice(pixels);
                Ok(())
            })?;
            assert!(reference.iter().any(|pixel| pixel[0] > 0.0));
            for target_lod in [0.0, 1.5, 3.0, 6.0] {
                for target_environment in [false, true] {
                    runner.configure(
                        RenderSettings {
                            renderer: RendererMode::RestirDI,
                            target_lod,
                            target_environment,
                            ..base
                        },
                        dag.depth,
                        root,
                    )?;
                    runner.frame(seed, |row, pixels| {
                        for (column, (actual, expected)) in pixels.iter()
                            .zip(&reference[row * extent[0] as usize..]).enumerate() {
                            for channel in 0..3 {
                                ensure!(actual[channel].is_finite()
                                    && (actual[channel] - expected[channel]).abs() <= 2e-5 + expected[channel].abs() * 1e-4,
                                    "Singleton mismatch at ({column}, {row}), channel {channel}, seed {seed}, LOD {target_lod}, env {target_environment}: {} != {}",
                                    actual[channel], expected[channel]);
                            }
                        }
                        Ok(())
                    })?;
                }
            }
        }
        // A rejected consumer must still release/unmap the reusable staging buffer.
        assert!(runner
            .frame(7, |_, _| anyhow::bail!("intentional consumer failure"))
            .is_err());
        runner.frame(7, |_, _| Ok(()))?;
        Ok(())
    }
}
