use super::{BenchmarkOptions, BenchmarkResult, FrameTiming, RunMetadata};
use anyhow::{Context, Result};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
};

pub(super) struct ReportWriter {
    timings: BufWriter<File>,
    results: BufWriter<File>,
    report: BufWriter<File>,
    groups: Vec<TimingGroup>,
}

struct TimingGroup {
    view: String,
    preset: String,
    role: String,
    total: Vec<f64>,
    temporal: Vec<f64>,
    spatial: Vec<f64>,
    sorted: bool,
}

impl TimingGroup {
    fn sort(&mut self) {
        if !self.sorted {
            self.total.sort_unstable_by(f64::total_cmp);
            self.temporal.sort_unstable_by(f64::total_cmp);
            self.spatial.sort_unstable_by(f64::total_cmp);
            self.sorted = true;
        }
    }
}

impl ReportWriter {
    pub(super) fn new(options: &BenchmarkOptions) -> Result<Self> {
        fs::create_dir_all(&options.output_dir)
            .with_context(|| format!("creating {}", options.output_dir.display()))?;
        // Reserve every output before rendering. create_new also protects against races.
        for name in ["timings.csv", "results.csv", "report.md"] {
            let path = options.output_dir.join(name);
            anyhow::ensure!(!path.exists(), "refusing to overwrite {}", path.display());
        }
        let mut writer = Self {
            timings: create(&options.output_dir.join("timings.csv"))?,
            results: create(&options.output_dir.join("results.csv"))?,
            report: create(&options.output_dir.join("report.md"))?,
            groups: Vec::new(),
        };
        csv_row(
            &mut writer.timings,
            [
                "view",
                "preset",
                "round",
                "role",
                "seed_base",
                "frame",
                "total_ms",
                "temporal_ms",
                "spatial_ms",
            ],
        )?;
        csv_row(
            &mut writer.results,
            [
                "view",
                "preset",
                "renderer",
                "samples_per_pixel",
                "target_lod",
                "target_environment",
                "spatial_radius",
                "spatial_neighbors",
                "temporal_reuse",
                "history_cap",
                "albedo_r",
                "albedo_g",
                "albedo_b",
                "metallic",
                "roughness",
                "camera_origin_x",
                "camera_origin_y",
                "camera_origin_z",
                "camera_direction_x",
                "camera_direction_y",
                "camera_direction_z",
                "camera_up_x",
                "camera_up_y",
                "camera_up_z",
                "camera_right_x",
                "camera_right_y",
                "camera_right_z",
                "total_median_ms",
                "total_p95_ms",
                "temporal_median_ms",
                "temporal_p95_ms",
                "spatial_median_ms",
                "spatial_p95_ms",
                "paired_speedup",
                "frame_nrmse",
                "mean_window_nrmse",
                "temporal_acceptance",
                "confidence_expansion",
                "geometry_coverage",
                "reference_noise_floor",
            ],
        )?;
        writer.timings.flush()?;
        writer.results.flush()?;
        Ok(writer)
    }

    pub(super) fn record_timings(
        &mut self,
        view: &str,
        preset: &str,
        round: usize,
        role: &str,
        seed_base: u32,
        values: &[FrameTiming],
    ) -> Result<()> {
        for (frame, timing) in values.iter().enumerate() {
            csv_row(
                &mut self.timings,
                [
                    view.to_owned(),
                    preset.to_owned(),
                    round.to_string(),
                    role.to_owned(),
                    seed_base.to_string(),
                    frame.to_string(),
                    timing.total_ms.to_string(),
                    timing.temporal_ms.to_string(),
                    timing.spatial_ms.to_string(),
                ],
            )?;
        }
        self.timings.flush().context("flushing per-frame timings")?;
        let index = self
            .groups
            .iter()
            .position(|group| group.view == view && group.preset == preset && group.role == role);
        let index = index.unwrap_or_else(|| {
            self.groups.push(TimingGroup {
                view: view.to_owned(),
                preset: preset.to_owned(),
                role: role.to_owned(),
                total: Vec::new(),
                temporal: Vec::new(),
                spatial: Vec::new(),
                sorted: false,
            });
            self.groups.len() - 1
        });
        let group = &mut self.groups[index];
        for timing in values {
            group.total.push(timing.total_ms);
            group.temporal.push(timing.temporal_ms);
            group.spatial.push(timing.spatial_ms);
        }
        group.sorted = false;
        Ok(())
    }

    pub(super) fn flush_timings(&mut self) -> Result<()> {
        self.timings.flush().context("flushing per-frame timings")
    }

    pub(super) fn record_result(&mut self, result: &BenchmarkResult) -> Result<()> {
        let settings = &result.preset.settings;
        let timing = &result.timing;
        let quality = &result.quality;
        let group = self
            .groups
            .iter_mut()
            .find(|group| {
                group.view == result.view.name
                    && group.preset == result.preset.name
                    && group.role == "preset"
            })
            .map(|group| {
                group.sort();
                &*group
            });
        let mut values = vec![
            result.view.name.clone(),
            result.preset.name.clone(),
            format!("{:?}", settings.renderer),
            settings.samples_per_pixel.to_string(),
            settings.target_lod.to_string(),
            settings.target_environment.to_string(),
            settings.spatial_radius.to_string(),
            settings.spatial_neighbors.to_string(),
            settings.temporal_reuse.to_string(),
            settings.history_cap.to_string(),
        ];
        values.extend(settings.material.albedo.iter().map(ToString::to_string));
        values.extend([
            settings.material.metallic.to_string(),
            settings.material.roughness.to_string(),
        ]);
        for vector in [
            result.view.camera.origin,
            result.view.camera.direction,
            result.view.camera.up,
            result.view.camera.right,
        ] {
            values.extend(vector.iter().map(ToString::to_string));
        }
        values.extend([
            timing.total_median_ms.to_string(),
            timing.total_p95_ms.to_string(),
            timing.temporal_median_ms.to_string(),
            percentile(group.map(|g| g.temporal.as_slice()), 0.95),
            timing.spatial_median_ms.to_string(),
            percentile(group.map(|g| g.spatial.as_slice()), 0.95),
            timing.paired_speedup.to_string(),
            quality.frame_nrmse.to_string(),
            quality.mean_nrmse.to_string(),
            quality.temporal_acceptance.to_string(),
            quality.confidence_expansion.to_string(),
            quality.geometry_coverage.to_string(),
            quality.reference_noise_floor.to_string(),
        ]);
        csv_row(&mut self.results, values)?;
        self.results
            .flush()
            .context("flushing completed aggregate result")
    }

    pub(super) fn finish(
        mut self,
        options: &BenchmarkOptions,
        metadata: &RunMetadata,
        results: &[BenchmarkResult],
    ) -> Result<()> {
        self.flush_timings()?;
        self.results.flush()?;
        writeln!(self.report, "# ReSTIR benchmark\n")?;
        if options.quick {
            writeln!(self.report, "**QUICK MODE: reduced timing, warmup, quality, and Reference budgets. Not comparable to a full sweep; do not use this run alone to choose defaults.**\n")?;
        }
        writeln!(self.report, "## Run and GPU\n\n- Adapter: {}\n- Driver: {}\n- Backend: {}\n- Environment: {} ({} × {})\n- Output: {}\n", md(&metadata.adapter), md(&metadata.driver), md(&metadata.backend), md(&metadata.environment), metadata.environment_extent[0], metadata.environment_extent[1], md(&options.output_dir.display().to_string()))?;
        writeln!(
            self.report,
            "## Complete options\n\n```text\n{options:#?}\n```\n"
        )?;
        writeln!(self.report, "Reference budget: {} frames × {} spp = {} spp per view. Timing: {} paired rounds × {} measured frames per role; {} warmup frames. Quality: {} measured frames after {} warmup frames. History is reset for configuration changes and primed before history-enabled warmup.\n", options.reference_frames, options.reference_samples_per_frame, options.reference_frames as u64 * u64::from(options.reference_samples_per_frame), options.rounds, options.timed_frames, options.warmup_frames, options.quality_frames, options.quality_warmup_frames)?;
        writeln!(self.report, "Timing uses a BGRA8 sRGB attachment; quality uses linear RGBA32Float. GPU timestamps exclude readback, CPU work, and presentation.\n")?;
        writeln!(self.report, "## Scope and interpretation\n\nThis sweep measures static views of the example scene, not camera motion, disocclusion, or a general scene corpus. All quality values are measured in linear radiance over the geometry mask. The finite-sample Reference is noisy: the reported split-half Reference floor estimates its uncertainty, not a zero-error ground truth. GPU timings contain scheduling noise/jitter; paired baseline ratios reduce but do not eliminate it.\n\nFrame NRMSE measures individual-frame error; mean-window NRMSE measures the average of the configured quality window. Temporal reuse correlates frames, so do **not** blindly rank configurations by independent-frame time × MSE or infer independent-sample convergence from frame NRMSE. Compare observed mean-window error, timing, and the Reference floor together; no default recommendation is inferred automatically.\n\nTemporal acceptance is the fraction of reusable pixels whose temporal reservoir count exceeds the initial candidate count, not an accepted-neighbor count. Confidence expansion is the measured mean of final M / temporal M − 1; varying temporal M makes it different from a spatial-neighbor acceptance rate. Geometry coverage is the fraction of image pixels on geometry.\n")?;
        writeln!(self.report, "## Measured results\n\nPaired speedup is paired baseline time / preset time (greater than one is faster). Times are GPU milliseconds. NRMSE and coverage/acceptance are unitless fractions. No quality entries below are placeholders.\n\n| View | Preset | Total median | Total P95 | Paired speedup | Frame NRMSE | Mean-window NRMSE | Temporal acceptance | Confidence expansion | Geometry coverage | Reference floor |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
        for result in results {
            let t = result.timing;
            let q = result.quality;
            writeln!(self.report, "| {} | {} | {:.6} | {:.6} | {:.6} | {:.8} | {:.8} | {:.6} | {:.6} | {:.6} | {:.8} |", md(&result.view.name), md(&result.preset.name), t.total_median_ms, t.total_p95_ms, t.paired_speedup, q.frame_nrmse, q.mean_nrmse, q.temporal_acceptance, q.confidence_expansion, q.geometry_coverage, q.reference_noise_floor)?;
        }
        writeln!(self.report, "\n## Stage timing distributions\n\nPooled measured frames for each role (including each paired baseline); median and nearest-rank P95 in milliseconds. Warmup and readback are excluded.\n\n| View | Preset | Role | Frames | Total median | Total P95 | Temporal median | Temporal P95 | Spatial median | Spatial P95 |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|")?;
        for group in &mut self.groups {
            group.sort();
            writeln!(
                self.report,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                md(&group.view),
                md(&group.preset),
                md(&group.role),
                group.total.len(),
                percentile(Some(&group.total), 0.5),
                percentile(Some(&group.total), 0.95),
                percentile(Some(&group.temporal), 0.5),
                percentile(Some(&group.temporal), 0.95),
                percentile(Some(&group.spatial), 0.5),
                percentile(Some(&group.spatial), 0.95)
            )?;
        }
        writeln!(self.report, "\n## Parameter matrix\n\nThe CSV stores every renderer, material, reuse, target, and camera field. Presets are listed once below; camera values are recorded per view in the CSV.\n\n| Preset | Initial samples | Neighbors | Radius | Target LOD | Target environment | Temporal | History cap |\n|---|---:|---:|---:|---:|---|---|---:|")?;
        for (index, result) in results.iter().enumerate() {
            if results[..index]
                .iter()
                .any(|other| other.preset.name == result.preset.name)
            {
                continue;
            }
            let s = result.preset.settings;
            writeln!(
                self.report,
                "| {} | {} | {} | {} | {} | {} | {} | {} |",
                md(&result.preset.name),
                s.samples_per_pixel,
                s.spatial_neighbors,
                s.spatial_radius,
                s.target_lod,
                s.target_environment,
                s.temporal_reuse,
                s.history_cap
            )?;
        }
        writeln!(self.report, "\n`timings.csv` retains every measured frame, round, role, and seed. Completed CSV rows are flushed during the sweep and retained if a later measurement fails.\n")?;
        self.report.flush().context("flushing Markdown report")
    }
}

fn create(path: &Path) -> Result<BufWriter<File>> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map(BufWriter::new)
        .with_context(|| format!("creating {} without overwriting", path.display()))
}

fn csv_row<W: Write, S: AsRef<str>>(
    writer: &mut W,
    values: impl IntoIterator<Item = S>,
) -> Result<()> {
    for (index, value) in values.into_iter().enumerate() {
        if index != 0 {
            writer.write_all(b",")?;
        }
        let value = value.as_ref();
        if value.contains([',', '"', '\r', '\n']) {
            writer.write_all(b"\"")?;
            writer.write_all(value.replace('"', "\"\"").as_bytes())?;
            writer.write_all(b"\"")?;
        } else {
            writer.write_all(value.as_bytes())?;
        }
    }
    writer.write_all(b"\n")?;
    Ok(())
}

fn percentile(values: Option<&[f64]>, quantile: f64) -> String {
    let Some(values) = values.filter(|values| !values.is_empty()) else {
        return String::new();
    };
    format!(
        "{:.9}",
        super::metrics::percentile_sorted(values, (quantile * 100.0).round() as usize)
    )
}

fn md(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('|', "&#124;")
        .replace('`', "&#96;")
        .replace(['\r', '\n'], " ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Output(PathBuf);

    impl Output {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            Self(std::env::temp_dir().join(format!(
                "voxelf-report-test-{}-{stamp}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            )))
        }

        fn options(&self) -> BenchmarkOptions {
            BenchmarkOptions {
                output_dir: self.0.clone(),
                ..BenchmarkOptions::quick()
            }
        }
    }

    impl Drop for Output {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    use std::path::PathBuf;

    #[test]
    fn csv_escapes_delimiters_quotes_and_newlines() {
        let mut bytes = Vec::new();
        csv_row(&mut bytes, ["plain", "a,b", "a\"b", "a\nb", ""]).unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "plain,\"a,b\",\"a\"\"b\",\"a\nb\",\n"
        );
    }

    #[test]
    fn every_existing_output_is_protected() {
        for name in ["timings.csv", "results.csv", "report.md"] {
            let output = Output::new();
            fs::create_dir_all(&output.0).unwrap();
            fs::write(output.0.join(name), "existing contents").unwrap();
            assert!(ReportWriter::new(&output.options()).is_err());
            assert_eq!(
                fs::read_to_string(output.0.join(name)).unwrap(),
                "existing contents"
            );
            assert_eq!(fs::read_dir(&output.0).unwrap().count(), 1);
        }
    }

    #[test]
    fn stage_percentiles_sort_and_keep_missing_data_absent() {
        let mut group = TimingGroup {
            view: String::new(),
            preset: String::new(),
            role: String::new(),
            total: vec![4.0, 1.0, 3.0, 2.0],
            temporal: vec![0.4, 0.1],
            spatial: Vec::new(),
            sorted: false,
        };
        group.sort();
        assert_eq!(percentile(Some(&group.total), 0.5), "2.500000000");
        assert_eq!(percentile(Some(&group.total), 0.95), "4.000000000");
        assert_eq!(percentile(Some(&group.temporal), 0.95), "0.400000000");
        assert_eq!(percentile(Some(&group.spatial), 0.95), "");
        assert_eq!(percentile(None, 0.95), "");
    }
}
