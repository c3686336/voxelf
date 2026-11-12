# ReSTIR sweep after the temporal-normal fix

## Verdict

Balanced defaults are now **16 initial candidates, 4 spatial neighbor attempts, radius 16 pixels, target environment enabled at LOD 1.5, temporal reuse enabled, absolute history cap 20**. The measured preset is `temporal_c16_lod1_5_cap20`. Actual shading and sky remain at LOD 0; only the importance target is minified. The initial renderer mode remains Reference.

For higher quality, use the same settings with **target LOD 0** (`temporal_c16_lod0_cap20`). It outperformed increasing to 32 candidates at LOD 3 in both quality metrics. Its normalized timing cost versus LOD 1.5 was about 9% wide / 2% close; hardware and scene coverage matter.

Your corrected `normal_similarity <= 0.9` rejection is intact. History acceptance is now **100% of eligible static geometry pixels** in both views, rather than the previous sweep's 0%. No MIS or rejection algorithm was changed by the benchmark work.

### What changed in the findings

- At matched C16/N4/R16/LOD3 settings, enabling temporal reuse reduced individual-frame NRMSE by **16.5% wide / 17.0% close**, with no clear timing penalty. Mean16 error changed by only +0.7% / −0.7%; a quieter frame is not evidence of independently accumulating samples.
- Cap 80 reduced frame error further but was not a consistent improvement for the averaged image. At C8, close-view mean16 error rose from 55.82% with cap 20 to 79.57% with cap 80. At C16 it rose from 49.41% to 53.37%. Keep cap 20 provisionally; motion/disocclusion were not tested.
- With C16/history20, **LOD 1.5 versus LOD 3** reduced frame error about 28% / 23% and mean16 error about **27% / 21%**, for approximately **3% / 1%** more paired-normalized GPU time. This is the new balanced setting.
- The previous report's enormous LOD-0 slowdown **did not reproduce**. In the history-enabled matched checks, LOD 0 cost roughly 12% / 3% more normalized GPU time than LOD 3 and lowered mean16 error 32% / 24%. The old timing claim is superseded, not used to justify these defaults.
- Target LODs 5/8 and skipping target environment evaluation still substantially increased error for this HDR map. Large spatial radii and 16 neighbor attempts were poor general tradeoffs in the original matched cases. Keep four attempts at radius 16; attempts are not guaranteed accepted neighbors.
- Do not rank functioning temporal reuse using independent-frame time×MSE. The report measures the actual 16-frame average, including correlation. These measurements are not an unbiasedness proof.

## Repeat it

```sh
cargo run --bin benchmark
cargo run --bin benchmark -- --quick
cargo run --bin benchmark -- --list-presets
cargo run --bin benchmark -- --preset temporal_c16_lod1_5_cap20 --preset temporal_c16_lod0_cap20
```

No arguments runs all 35 presets in both views. Quick mode reduces timing, warmup, quality and Reference budgets; it is a smoke check, not a default-selection experiment. `--help` documents `--output DIR`, `--size WIDTHxHEIGHT`, `--environment PATH`, and repeatable `--preset NAME`. The old parameter preset is always included as the paired control.

Each run creates a unique `target/benchmarks/run-*` directory with `report.md`, `results.csv`, and per-frame `timings.csv`. Explicit output files are never overwritten. CSVs are flushed during execution so completed measurements survive a later failure. The generated report includes full run options, GPU identity, stage median/P95 distributions, the parameter matrix, geometry coverage, Reference uncertainty, and history diagnostics.

The sources are permanent: `host/src/bin/benchmark.rs` and `host/src/gpu/benchmark/`. They use production `RaymarchPass`, shared `RenderSettings::shader_params`, and typed `ReusePixel` readbacks—no copied renderer or private-source includes. Preset tuning fields are explicit, so changing application defaults cannot silently change a control. `balanced` is a historical C8/temporal-off case name, not the current application default.

Retained checks:

```sh
cargo test -p voxelf --lib gpu::benchmark -- --include-ignored --test-threads=1
cargo test -p voxelf --bin benchmark
```

The opt-in GPU checks cover aligned-normal history acceptance, confidence caps/reset/disabled paths, spatial-disable boundaries, padded readback, and singleton RIS versus Reference with target environment on/off and integer/fractional LODs. CPU checks cover quality accumulation/correlation, invalid/incomplete image data, CSV escaping, output protection, statistics, and CLI error/override handling. Ordinary tests skip GPU checks unless explicitly enabled.

## Measurement method

- Intel(R) Graphics (LNL), integrated GPU; Vulkan; Intel open-source Mesa 26.2.5-arch1.1.
- Supplied depth-7 example scene, 2048×1024 HDR map, red linear-albedo (1,0,0) dielectric, metallic 0, roughness 0.5.
- 640×480 for timings and quality. Wide origin (1.5,1.5,3); close (1.5,1.5,2.25). Both use forward (0,0,−1), up (0,1,0), right (1,0,0).
- Original 28 cases plus four matched history cases in the main sweep; three matched target/candidate cases in a full-budget follow-up. All 35 unique cases appear below. The follow-up has its own paired old-preset control.
- Four timing rounds × 32 measured frames per preset/view. Each case resets history, primes one frame, then warms eight frames. Warmup respects each preset's reuse flags; history is active when configured on. Pair order alternates and sweep order reverses between rounds.
- Timings use BGRA8 sRGB. Total spans temporal-begin to spatial-end, including the inter-pass gap. CPU, readback, GUI, presentation, scene upload and mip generation are excluded. A shared runner reuses pipelines/buffers; seed-only copies occur before measured passes. No GUI renderer ran alongside the sweep.
- All cases use the same compiled shader. This compares parameter choices, not old versus new renderer binaries.
- Quality uses linear RGBA32Float, one priming frame plus 32 warmup frames with the configured reuse flags, then 16 consecutive measured frames with common seeds. Reference is independent: 64 short draws × 128 spp = 8192 spp per view.
- Geometry-hit pixels only; sky is excluded. Frame NRMSE is the root of mean individual-frame squared RGB error divided by Reference signal energy. Mean16 NRMSE uses the actual average image, not frame error divided by sqrt(16). Error may exceed 100% for this HDR estimator.
- Reference split-half noise estimates are 7.80% wide / 11.05% close; geometry coverage is 3.41% / 23.50%. Small quality differences are not decisive.
- Temporal acceptance is the fraction of eligible pixels with temporal M greater than initial M. Confidence expansion is mean(final M / temporal M − 1), **not** a neighbor acceptance rate when M varies.
- GPU clocks/contention were not controlled. Prefer paired-normalized times. Medians average the middle pair; P95 uses nearest rank. No confidence intervals, motion study, other-material study or GI forecast is claimed.

## Complete parameter matrix

| Preset | Initial candidates | Neighbor attempts | Radius px | Target LOD | Target environment | Temporal | History cap |
|---|---:|---:|---:|---:|---|---|---:|
| previous_defaults | 16 | 5 | 30 | 3 | true | true | 20 |
| balanced | 8 | 4 | 16 | 3 | true | false | 20 |
| c1_n0 | 1 | 0 | 16 | 3 | true | false | 20 |
| c4_n0 | 4 | 0 | 16 | 3 | true | false | 20 |
| c8_n0 | 8 | 0 | 16 | 3 | true | false | 20 |
| c16_n0 | 16 | 0 | 16 | 3 | true | false | 20 |
| c32_n0 | 32 | 0 | 16 | 3 | true | false | 20 |
| n1_r30 | 8 | 1 | 30 | 3 | true | false | 20 |
| n2_r30 | 8 | 2 | 30 | 3 | true | false | 20 |
| n4_r30 | 8 | 4 | 30 | 3 | true | false | 20 |
| n5_r30 | 8 | 5 | 30 | 3 | true | false | 20 |
| n8_r30 | 8 | 8 | 30 | 3 | true | false | 20 |
| n16_r30 | 8 | 16 | 30 | 3 | true | false | 20 |
| r8 | 8 | 4 | 8 | 3 | true | false | 20 |
| r60 | 8 | 4 | 60 | 3 | true | false | 20 |
| r120 | 8 | 4 | 120 | 3 | true | false | 20 |
| c1_n4 | 1 | 4 | 16 | 3 | true | false | 20 |
| c4_n4 | 4 | 4 | 16 | 3 | true | false | 20 |
| c16_n4 | 16 | 4 | 16 | 3 | true | false | 20 |
| c32_n4 | 32 | 4 | 16 | 3 | true | false | 20 |
| lod0 | 8 | 4 | 16 | 0 | true | false | 20 |
| lod1_5 | 8 | 4 | 16 | 1.5 | true | false | 20 |
| lod5 | 8 | 4 | 16 | 5 | true | false | 20 |
| lod8 | 8 | 4 | 16 | 8 | true | false | 20 |
| no_target_environment | 8 | 4 | 16 | 3 | false | false | 20 |
| temporal_cap5 | 8 | 4 | 16 | 3 | true | true | 5 |
| temporal_cap20 | 8 | 4 | 16 | 3 | true | true | 20 |
| temporal_cap80 | 8 | 4 | 16 | 3 | true | true | 80 |
| temporal_c16_cap5 | 16 | 4 | 16 | 3 | true | true | 5 |
| temporal_c16_cap20 | 16 | 4 | 16 | 3 | true | true | 20 |
| temporal_c16_cap80 | 16 | 4 | 16 | 3 | true | true | 80 |
| temporal_only_cap20 | 8 | 0 | 16 | 3 | true | true | 20 |
| temporal_c16_lod0_cap20 | 16 | 4 | 16 | 0 | true | true | 20 |
| temporal_c16_lod1_5_cap20 | 16 | 4 | 16 | 1.5 | true | true | 20 |
| temporal_c32_cap20 | 32 | 4 | 16 | 3 | true | true | 20 |

## Complete measured tradeoffs

Times are pooled GPU medians in milliseconds. Errors are geometry-only NRMSE percentages; lower is better. Paired time is preset/control, with that run's old-preset control = 100%. W/C means wide/close.

The final three presets were measured in the follow-up: its raw control medians were 0.8826 / 1.8515 ms, versus 0.8066 / 1.8483 ms in the main sweep. **Do not compare raw wide medians across runs as if GPU clocks were fixed.** Cross-run timing comparisons above use their common paired-control normalization.

| Preset | GPU ms wide | GPU ms close | Paired time W/C | Frame error wide | Frame error close | Mean16 error wide | Mean16 error close |
|---|---:|---:|---|---:|---:|---:|---:|
| previous_defaults | 0.8066 | 1.8483 | 100.0% / 100.0% | 138.79% | 160.00% | 42.18% | 48.59% |
| balanced | 0.7733 | 1.6693 | 95.3% / 90.4% | 191.03% | 242.25% | 47.67% | 61.41% |
| c1_n0 | 0.6961 | 1.2661 | 85.3% / 69.0% | 655.16% | 1004.09% | 164.45% | 251.49% |
| c4_n0 | 0.6955 | 1.3407 | 85.4% / 72.7% | 341.86% | 459.13% | 85.08% | 114.93% |
| c8_n0 | 0.7076 | 1.4322 | 87.4% / 77.7% | 258.85% | 340.33% | 64.49% | 85.35% |
| c16_n0 | 0.7391 | 1.5746 | 91.3% / 85.6% | 198.21% | 263.90% | 50.12% | 66.91% |
| c32_n0 | 0.7882 | 1.9022 | 97.6% / 103.9% | 158.86% | 213.16% | 39.93% | 54.26% |
| n1_r30 | 0.7446 | 1.5389 | 91.9% / 84.0% | 239.69% | 310.20% | 59.70% | 77.89% |
| n2_r30 | 0.7616 | 1.5803 | 94.4% / 86.1% | 226.34% | 286.04% | 56.50% | 72.07% |
| n4_r30 | 0.7678 | 1.6717 | 95.2% / 91.3% | 206.09% | 262.18% | 51.49% | 66.31% |
| n5_r30 | 0.7707 | 1.7260 | 95.8% / 94.3% | 201.01% | 252.36% | 50.20% | 63.87% |
| n8_r30 | 0.7828 | 1.9149 | 97.4% / 104.5% | 218.23% | 233.70% | 54.68% | 59.28% |
| n16_r30 | 0.8623 | 2.5915 | 107.1% / 142.1% | 190.28% | 202.92% | 48.27% | 51.63% |
| r8 | 0.7589 | 1.6573 | 94.5% / 90.1% | 184.90% | 234.23% | 46.82% | 59.31% |
| r60 | 0.7790 | 1.6867 | 96.7% / 91.8% | 213.87% | 373.82% | 53.27% | 93.68% |
| r120 | 0.7916 | 1.7417 | 96.3% / 94.6% | 232.91% | 296.18% | 58.02% | 75.07% |
| c1_n4 | 0.7398 | 1.5627 | 90.3% / 84.9% | 450.25% | 712.51% | 112.54% | 178.14% |
| c4_n4 | 0.7571 | 1.6106 | 94.4% / 87.6% | 249.51% | 329.04% | 62.16% | 82.99% |
| c16_n4 | 0.7943 | 1.7972 | 98.1% / 97.4% | 159.71% | 194.37% | 40.44% | 49.76% |
| c32_n4 | 0.8523 | 2.1080 | 105.4% / 114.7% | 133.06% | 166.51% | 34.08% | 42.97% |
| lod0 | 0.8295 | 1.7258 | 103.3% / 93.7% | 170.12% | 221.96% | 42.36% | 56.30% |
| lod1_5 | 0.7899 | 1.6885 | 98.2% / 92.0% | 174.55% | 225.53% | 43.63% | 57.22% |
| lod5 | 0.7581 | 1.6476 | 94.2% / 89.4% | 241.88% | 500.06% | 60.07% | 125.19% |
| lod8 | 0.7654 | 1.7224 | 95.3% / 93.7% | 1254.11% | 1273.99% | 314.08% | 318.17% |
| no_target_environment | 0.7494 | 1.6486 | 92.2% / 89.7% | 673.88% | 830.59% | 170.34% | 207.35% |
| temporal_cap5 | 0.7778 | 1.6480 | 95.4% / 89.2% | 170.60% | 215.48% | 46.41% | 59.67% |
| temporal_cap20 | 0.7635 | 1.6041 | 95.2% / 86.8% | 126.88% | 161.84% | 42.51% | 55.82% |
| temporal_cap80 | 0.7624 | 1.6002 | 94.7% / 87.0% | 107.28% | 145.61% | 45.46% | 79.57% |
| temporal_c16_cap5 | 0.8035 | 1.8092 | 100.2% / 98.3% | 157.15% | 190.25% | 41.31% | 50.22% |
| temporal_c16_cap20 | 0.7911 | 1.7768 | 98.3% / 96.3% | 133.29% | 161.32% | 40.72% | 49.41% |
| temporal_c16_cap80 | 0.7902 | 1.7816 | 98.4% / 96.7% | 103.99% | 131.53% | 39.04% | 53.37% |
| temporal_only_cap20 | 0.6999 | 1.3918 | 87.2% / 75.7% | 166.45% | 213.28% | 68.33% | 89.73% |
| temporal_c16_lod0_cap20 | 0.9553 | 1.8372 | 109.6% / 99.2% | 88.78% | 118.19% | 27.68% | 37.55% |
| temporal_c16_lod1_5_cap20 | 0.8665 | 1.7893 | 100.9% / 97.0% | 95.74% | 124.33% | 29.67% | 39.14% |
| temporal_c32_cap20 | 0.9100 | 2.1571 | 104.2% / 116.3% | 125.85% | 157.14% | 35.51% | 43.87% |

## Saved runs

- Main corrected sweep: `target/benchmarks/corrected-normal-full/` (32 presets × two views).
- Matched target/candidate check: `target/benchmarks/corrected-normal-target-check/` (three additional presets plus the control, two views).
- CLI smoke run: `target/benchmarks/corrected-normal-quick/` (reduced budgets; excluded from recommendations).

Each directory contains the generated detailed Markdown and raw CSV evidence. Keep a separate `--output` directory when results must survive `cargo clean`.
