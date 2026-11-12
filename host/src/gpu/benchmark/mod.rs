//! Reproducible ReSTIR parameter measurements using the production render pass.
mod metrics;
mod presets;
mod report;
mod runner;

use super::{context::GpuContext, resources::SceneResources};
use crate::render::{CameraView, RenderSettings, RendererMode};
use anyhow::{ensure, Context, Result};
use std::{
    path::PathBuf,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub use presets::default_presets;

/// Full measurements by default; `quick()` keeps the matrix but lowers sample budgets.
#[derive(Clone, Debug)]
pub struct BenchmarkOptions {
    pub extent: [u32; 2],
    pub timed_frames: usize,
    pub rounds: usize,
    pub warmup_frames: usize,
    pub quality_frames: usize,
    pub quality_warmup_frames: usize,
    pub reference_frames: usize,
    pub reference_samples_per_frame: u32,
    pub environment: Option<PathBuf>,
    pub output_dir: PathBuf,
    pub selected_presets: Vec<String>,
    pub quick: bool,
}

impl Default for BenchmarkOptions {
    fn default() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        Self {
            extent: [640, 480],
            timed_frames: 32,
            rounds: 4,
            warmup_frames: 8,
            quality_frames: 16,
            quality_warmup_frames: 32,
            reference_frames: 64,
            reference_samples_per_frame: 128,
            environment: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../res/envmap.hdr")),
            output_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
                "../target/benchmarks/run-{stamp}-{}",
                std::process::id()
            )),
            selected_presets: Vec::new(),
            quick: false,
        }
    }
}

impl BenchmarkOptions {
    pub fn quick() -> Self {
        Self {
            timed_frames: 8,
            rounds: 1,
            warmup_frames: 4,
            quality_frames: 4,
            quality_warmup_frames: 8,
            reference_frames: 8,
            reference_samples_per_frame: 64,
            quick: true,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.extent.contains(&0),
            "benchmark dimensions must be nonzero"
        );
        ensure!(
            self.timed_frames > 0 && self.rounds > 0,
            "timing frames and rounds must be nonzero"
        );
        ensure!(
            self.warmup_frames > 0 && self.quality_warmup_frames > 0,
            "warmup budgets must be nonzero"
        );
        ensure!(self.quality_frames > 0, "quality frames must be nonzero");
        ensure!(
            self.reference_frames >= 2 && self.reference_frames % 2 == 0,
            "reference_frames must be even and at least two for split-half uncertainty"
        );
        ensure!(
            self.reference_samples_per_frame > 0,
            "reference samples per frame must be nonzero"
        );
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct BenchmarkPreset {
    pub name: String,
    pub settings: RenderSettings,
}

#[derive(Clone, Debug)]
pub struct BenchmarkView {
    pub name: String,
    pub camera: CameraView,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTiming {
    pub total_ms: f64,
    pub temporal_ms: f64,
    pub spatial_ms: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TimingSummary {
    pub total_median_ms: f64,
    pub total_p95_ms: f64,
    pub temporal_median_ms: f64,
    pub spatial_median_ms: f64,
    pub paired_speedup: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct QualitySummary {
    pub frame_nrmse: f64,
    pub mean_nrmse: f64,
    pub temporal_acceptance: f64,
    pub confidence_expansion: f64,
    pub geometry_coverage: f64,
    pub reference_noise_floor: f64,
}

#[derive(Clone, Debug)]
pub struct BenchmarkResult {
    pub view: BenchmarkView,
    pub preset: BenchmarkPreset,
    pub timing: TimingSummary,
    pub quality: QualitySummary,
}

#[derive(Clone, Debug)]
pub struct RunMetadata {
    pub adapter: String,
    pub driver: String,
    pub backend: String,
    pub environment: String,
    pub environment_extent: [u32; 2],
}

#[derive(Debug)]
pub struct BenchmarkReport {
    pub output_dir: PathBuf,
    pub results: Vec<BenchmarkResult>,
    pub metadata: RunMetadata,
}

pub(super) struct ReuseSnapshot {
    pub geometry_mask: Vec<bool>,
    pub reusable_pixels: usize,
    pub temporal_acceptance: f64,
    pub confidence_expansion: f64,
}

#[derive(Default)]
struct TimingAccumulator {
    frames: Vec<FrameTiming>,
    paired_speedups: Vec<f64>,
}

impl TimingAccumulator {
    fn summarize(&self) -> TimingSummary {
        let column = |get: fn(&FrameTiming) -> f64| self.frames.iter().map(get).collect::<Vec<_>>();
        TimingSummary {
            total_median_ms: metrics::percentile(&column(|v| v.total_ms), 50),
            total_p95_ms: metrics::percentile(&column(|v| v.total_ms), 95),
            temporal_median_ms: metrics::percentile(&column(|v| v.temporal_ms), 50),
            spatial_median_ms: metrics::percentile(&column(|v| v.spatial_ms), 50),
            paired_speedup: metrics::percentile(&self.paired_speedups, 50),
        }
    }
}

fn warm_up(runner: &mut runner::GpuRunner<'_>, seed: u32, frames: usize) -> Result<()> {
    // The first submitted frame establishes a previous camera. Subsequent warmup
    // frames must actually see that camera; a whole camera-invalid batch would
    // not warm functioning temporal reuse.
    runner.batch(seed.wrapping_sub(1), 1, false)?;
    runner.batch(seed, frames, false)?;
    Ok(())
}

fn timed_case(
    runner: &mut runner::GpuRunner<'_>,
    preset: &BenchmarkPreset,
    view: &BenchmarkView,
    depth: u32,
    root: shader::SvoIndex,
    options: &BenchmarkOptions,
    seed: u32,
) -> Result<Vec<FrameTiming>> {
    let settings = RenderSettings {
        camera: view.camera,
        ..preset.settings
    };
    runner.configure(settings, depth, root)?;
    warm_up(
        runner,
        seed.wrapping_sub(options.warmup_frames as u32 + 1),
        options.warmup_frames,
    )?;
    runner.batch(seed, options.timed_frames, true)
}

/// Run the retained parameter suite and save raw timings, aggregates and Markdown.
///
/// This never edits renderer defaults. Compare measured error over the full
/// quality window when temporal reuse is enabled: frames are correlated.
pub fn run_benchmark(options: BenchmarkOptions) -> Result<BenchmarkReport> {
    options.validate()?;
    let all_presets = default_presets();
    for name in &options.selected_presets {
        ensure!(
            all_presets.iter().any(|preset| &preset.name == name),
            "Unknown preset {name:?}; use --list-presets"
        );
    }
    let presets: Vec<_> = all_presets
        .into_iter()
        .filter(|preset| {
            preset.name == "previous_defaults"
                || options.selected_presets.is_empty()
                || options.selected_presets.contains(&preset.name)
        })
        .collect();
    let views = [
        BenchmarkView {
            name: "wide".into(),
            camera: CameraView::default(),
        },
        BenchmarkView {
            name: "close".into(),
            camera: CameraView {
                origin: [1.5, 1.5, 2.25],
                ..CameraView::default()
            },
        },
    ];
    let mut writer = report::ReportWriter::new(&options)?;
    let started = Instant::now();
    let context = GpuContext::new(GpuContext::instance(), None)?;
    ensure!(
        context
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY),
        "This adapter does not support timestamp queries; GPU timing is required"
    );
    let (scene, root) = crate::svodag::get_example_svodag(7);
    let resources = SceneResources::new(&context, scene.data(), options.environment.as_deref())?;
    let info = context.adapter.get_info();
    let metadata = RunMetadata {
        adapter: info.name,
        driver: format!("{} / {}", info.driver, info.driver_info),
        backend: format!("{:?}", info.backend),
        environment: resources.environment.source.clone(),
        environment_extent: resources.environment.extent,
    };
    println!(
        "{} presets, {} views, {}x{}; output: {}",
        presets.len(),
        views.len(),
        options.extent[0],
        options.extent[1],
        options.output_dir.display()
    );
    if options.quick {
        println!("QUICK MODE: smoke-test budgets, not default-tuning evidence.");
    }
    let mut timings: Vec<Vec<TimingAccumulator>> = (0..views.len())
        .map(|_| {
            (0..presets.len())
                .map(|_| TimingAccumulator::default())
                .collect()
        })
        .collect();
    {
        let mut renderer = runner::GpuRunner::new(
            &context,
            &resources,
            options.extent,
            false,
            options.timed_frames,
        )?;
        for (view_index, view) in views.iter().enumerate() {
            for round in 0..options.rounds {
                let order: Vec<_> = if round % 2 == 0 {
                    (0..presets.len()).collect()
                } else {
                    (0..presets.len()).rev().collect()
                };
                for index in order {
                    let seed = 1000u32.wrapping_add((round as u32).wrapping_mul(128));
                    let actual;
                    let speedup;
                    if index == 0 {
                        actual = timed_case(
                            &mut renderer,
                            &presets[index],
                            view,
                            scene.depth,
                            root,
                            &options,
                            seed,
                        )?;
                        writer.record_timings(
                            &view.name,
                            &presets[index].name,
                            round,
                            "preset",
                            seed,
                            &actual,
                        )?;
                        speedup = 1.0;
                    } else {
                        let anchor;
                        if (round + index) % 2 == 0 {
                            actual = timed_case(
                                &mut renderer,
                                &presets[index],
                                view,
                                scene.depth,
                                root,
                                &options,
                                seed,
                            )?;
                            anchor = timed_case(
                                &mut renderer,
                                &presets[0],
                                view,
                                scene.depth,
                                root,
                                &options,
                                seed,
                            )?;
                        } else {
                            anchor = timed_case(
                                &mut renderer,
                                &presets[0],
                                view,
                                scene.depth,
                                root,
                                &options,
                                seed,
                            )?;
                            actual = timed_case(
                                &mut renderer,
                                &presets[index],
                                view,
                                scene.depth,
                                root,
                                &options,
                                seed,
                            )?;
                        }
                        writer.record_timings(
                            &view.name,
                            &presets[index].name,
                            round,
                            "preset",
                            seed,
                            &actual,
                        )?;
                        writer.record_timings(
                            &view.name,
                            &presets[index].name,
                            round,
                            "baseline",
                            seed,
                            &anchor,
                        )?;
                        let candidate: Vec<_> = actual.iter().map(|value| value.total_ms).collect();
                        let baseline: Vec<_> = anchor.iter().map(|value| value.total_ms).collect();
                        speedup = metrics::percentile(&baseline, 50)
                            / metrics::percentile(&candidate, 50);
                    }
                    let accumulator = &mut timings[view_index][index];
                    accumulator.frames.extend(actual);
                    accumulator.paired_speedups.push(speedup);
                }
                writer.flush_timings()?;
                println!(
                    "Timing {} round {}/{} complete ({:.1}s)",
                    view.name,
                    round + 1,
                    options.rounds,
                    started.elapsed().as_secs_f64()
                );
            }
        }
    }
    let mut results = Vec::with_capacity(views.len() * presets.len());
    let mut renderer = runner::GpuRunner::new(&context, &resources, options.extent, true, 0)?;
    let width = options.extent[0] as usize;
    let pixel_count = width
        .checked_mul(options.extent[1] as usize)
        .context("Benchmark image size overflow")?;
    for (view_index, view) in views.iter().enumerate() {
        let settings = RenderSettings {
            camera: view.camera,
            ..presets[0].settings
        };
        renderer.configure(settings, scene.depth, root)?;
        warm_up(&mut renderer, 9000, options.quality_warmup_frames)?;
        let initial = renderer.snapshot()?;
        let mask = initial.geometry_mask;
        let coverage = mask.iter().filter(|&&hit| hit).count() as f64 / pixel_count as f64;
        let mut reference = vec![[0.0f64; 3]; pixel_count];
        let mut split = vec![[0.0f64; 3]; pixel_count];
        let reference_settings = RenderSettings {
            renderer: RendererMode::Reference,
            samples_per_pixel: options.reference_samples_per_frame,
            ..settings
        };
        renderer.configure(reference_settings, scene.depth, root)?;
        for frame in 0..options.reference_frames {
            let sign = if frame < options.reference_frames / 2 {
                1.0
            } else {
                -1.0
            };
            renderer.frame(10000u32.wrapping_add(frame as u32), |y, row| {
                for (x, pixel) in row.iter().enumerate() {
                    let index = y * width + x;
                    if !mask[index] {
                        continue;
                    }
                    for channel in 0..3 {
                        let value = f64::from(pixel[channel]);
                        ensure!(
                            value.is_finite() && value >= 0.0,
                            "Invalid Reference radiance"
                        );
                        reference[index][channel] += value / options.reference_frames as f64;
                        split[index][channel] += sign * value / options.reference_frames as f64;
                    }
                }
                Ok(())
            })?;
        }
        let reference_floor = metrics::reference_noise_floor(&reference, &split, &mask)?;
        println!(
            "Reference {}: coverage {:.2}%, estimated noise {:.2}%",
            view.name,
            coverage * 100.0,
            reference_floor * 100.0
        );
        for (index, preset) in presets.iter().enumerate() {
            let settings = RenderSettings {
                camera: view.camera,
                ..preset.settings
            };
            renderer.configure(settings, scene.depth, root)?;
            warm_up(&mut renderer, 9000, options.quality_warmup_frames)?;
            let mut error =
                metrics::ImageError::new(&reference, &mask, width, options.quality_frames)?;
            for frame in 0..options.quality_frames {
                renderer.frame(20000u32.wrapping_add(frame as u32), |y, row| {
                    error.add_row(y, row)
                })?;
            }
            let (frame_nrmse, mean_nrmse) = error.finish()?;
            let snapshot = renderer.snapshot()?;
            let result = BenchmarkResult {
                view: view.clone(),
                preset: preset.clone(),
                timing: timings[view_index][index].summarize(),
                quality: QualitySummary {
                    frame_nrmse,
                    mean_nrmse,
                    temporal_acceptance: snapshot.temporal_acceptance,
                    confidence_expansion: snapshot.confidence_expansion,
                    geometry_coverage: coverage,
                    reference_noise_floor: reference_floor,
                },
            };
            println!("Quality {} / {}: frame {:.3}, mean-window {:.3}, history {:.1}% ({} eligible pixels)",
                view.name, preset.name, frame_nrmse, mean_nrmse, snapshot.temporal_acceptance * 100.0, snapshot.reusable_pixels);
            writer.record_result(&result)?;
            results.push(result);
        }
    }
    writer.finish(&options, &metadata, &results)?;
    println!(
        "Completed in {:.1}s: {}",
        started.elapsed().as_secs_f64(),
        options.output_dir.display()
    );
    Ok(BenchmarkReport {
        output_dir: options.output_dir,
        results,
        metadata,
    })
}
