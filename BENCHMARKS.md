# ReSTIR parameter sweep — current renderer

## Verdict

Balanced defaults now set in GUI, capture settings, and shader constructor: **16 initial candidates, 4 spatial neighbor attempts, radius 16 physical pixels, target environment enabled at LOD 3, temporal reuse off, history cap 20**.

Use **32 candidates** with the same settings as the quality preset: it had the best measured time×MSE efficiency. The 16-candidate default preserves the old preset’s quality with lower paired latency; the quality preset trades some latency for lower noise.

Temporal is off provisionally because the existing `normal_dot > 0.9` rejection policy rejected aligned source surfaces. The policy itself was not changed. All sampled static-view diagnostics reported zero temporal acceptance. History caps 5/20/80 therefore produced identical quality; this sweep cannot identify an optimal cap for functioning temporal reuse or camera motion.

## Method

- Intel Graphics (LNL), integrated GPU; Vulkan; Intel open-source Mesa 26.2.5-arch1.1.
- Supplied depth-7 example scene and 2048×1024 HDR environment. Red dielectric material: linear albedo (1,0,0), metallic 0, roughness 0.5.
- 640×480 for both timing and quality: spatial radii retain exactly the same physical-pixel meaning.
- Wide camera origin (1.5,1.5,3.0); close origin (1.5,1.5,2.25), same forward/up/right bases.
- 28 presets × 2 views. Each timing result uses 4 rounds × 32 measured frames, with 8 warmup frames before each case. Each variant was paired with the old parameter preset using alternating pair order and reversed sweep order.
- One pipeline/buffer allocation per timing runner. Per-frame seed changes were GPU-buffer copies before the measured render passes. This session did not run a GUI renderer alongside the timed sweep; other desktop activity was not controlled.
- GPU timings use BGRA8 sRGB, matching the interactive output policy. Total spans temporal-begin to spatial-end and includes the inter-pass gap; CPU, readback, GUI, presentation, and startup/mipmap generation are excluded.
- All variants, including the old parameter preset, use the same new shader supporting up to 16 neighbor attempts. This is a parameter comparison, not a comparison against an older compiled renderer.
- Quality uses linear RGBA32Float, 16 individual frames with common seeds across presets, and an independent Reference estimate of 8192 samples/pixel (64 short 128-spp renders). Geometry-hit pixels only; sky is excluded so it cannot hide surface noise.
- Frame NRMSE is sqrt(mean of individual-frame squared RGB errors / squared Reference RGB signal), summed over geometry pixels. Mean16 NRMSE measures the averaged 16-frame image. Values above 100% are possible for this noisy HDR estimator.
- Split-half Reference estimates quantify remaining Reference noise below. Small quality differences are not strong evidence; no confidence interval or unbiasedness proof is claimed.
- GPU clocks/contention varied. Prefer the within-pair time ratio for comparisons; independently pooled raw medians can disagree slightly. Percentages below are measured ratios, not fabricated normalized milliseconds.

| View | Geometry coverage | Estimated Reference noise floor |
|---|---:|---:|
| wide | 3.41% | 7.80% |
| close | 23.50% | 11.05% |

## Representative tradeoffs

GPU time and frame error are relative to the old parameter preset in each view; 100% is baseline. Lower is better. W/C = wide/close. All rows use environment LOD 3 and temporal off unless their name says otherwise; old preset uses temporal on.

| Preset | Candidates / neighbors / radius | Target | Paired GPU time W/C | Frame error W/C |
|---|---|---|---:|---:|
| Old parameter preset | 16 / 5 / 30 | LOD 3 | 100.0% / 100.0% | 100.0% / 100.0% |
| New balanced default | 16 / 4 / 16 | LOD 3 | 97.4% / 92.8% | 97.0% / 99.8% |
| Quality preset | 32 / 4 / 16 | LOD 3 | 103.7% / 106.3% | 80.8% / 85.5% |
| 8-candidate compromise | 8 / 4 / 16 | LOD 3 | 96.5% / 88.6% | 116.1% / 124.4% |
| c8_n0 | 8 / 0 / 16 | LOD 3 | 83.2% / 70.0% | 157.3% / 174.8% |
| n16_r30 | 8 / 16 / 30 | LOD 3 | 112.0% / 139.5% | 115.6% / 104.2% |
| lod0 | 8 / 4 / 16 | LOD 0 | 151.7% / 521.8% | 103.4% / 114.0% |
| lod5 | 8 / 4 / 16 | LOD 5 | 93.9% / 84.1% | 147.0% / 256.8% |
| lod8 | 8 / 4 / 16 | LOD 8 | 95.0% / 88.4% | 761.9% / 654.3% |
| no_target_environment | 8 / 4 / 16 | off | 97.2% / 94.0% | 409.4% / 426.6% |

### Interpretation

- Four attempts at radius 16 preserve baseline quality. Increasing attempts to 16 costs significantly more and was not the best tradeoff. These are attempts, not guaranteed accepted sources.
- Radius 8 slightly improved the tested 8-candidate preset; radii 60/120 reduced useful accepted confidence and generally worsened error. The shipped 16-candidate/radius-16 combination was measured directly; no untested combination is presented as measured.
- Reducing initial candidates to 8 saves some time but raises noise; reducing to 1/4 is unsuitable as the current general default.
- LOD 0 improves the matched 8-candidate preset’s frame error only modestly, but was very expensive in the close view. LOD 5/8 discard too much lighting structure. LOD 3 is the useful current compromise.
- Environment-free targets provided no reliable end-to-end win against the matched environment-enabled 8-candidate preset and raised frame error roughly 3.4–3.5×. Keep environment evaluation enabled for this HDR map.
- Temporal/history-cap performance differences here are overhead/noise, not evidence of successful accumulation. Re-evaluate after changing the rejection policy and testing motion.
- The 32-candidate/4-neighbor/radius-16 preset had relative time×MSE efficiency about 0.726 versus baseline 1.000, combining the two views geometrically. This assumes independent-frame convergence and is not a prediction for effective temporal reuse.
- Recommendations are local to this hardware, scene, material and direct-lighting workload. Revisit them for other materials, camera motion, and GI.

## Complete parameter matrix

| Preset | Initial candidates | Neighbor attempts | Radius px | Target | Temporal | History cap |
|---|---:|---:|---:|---|---|---:|
| previous_defaults | 16 | 5 | 30 | LOD 3 | true | 20 |
| balanced | 8 | 4 | 16 | LOD 3 | false | 20 |
| c1_n0 | 1 | 0 | 16 | LOD 3 | false | 20 |
| c4_n0 | 4 | 0 | 16 | LOD 3 | false | 20 |
| c8_n0 | 8 | 0 | 16 | LOD 3 | false | 20 |
| c16_n0 | 16 | 0 | 16 | LOD 3 | false | 20 |
| c32_n0 | 32 | 0 | 16 | LOD 3 | false | 20 |
| n1_r30 | 8 | 1 | 30 | LOD 3 | false | 20 |
| n2_r30 | 8 | 2 | 30 | LOD 3 | false | 20 |
| n4_r30 | 8 | 4 | 30 | LOD 3 | false | 20 |
| n5_r30 | 8 | 5 | 30 | LOD 3 | false | 20 |
| n8_r30 | 8 | 8 | 30 | LOD 3 | false | 20 |
| n16_r30 | 8 | 16 | 30 | LOD 3 | false | 20 |
| r8 | 8 | 4 | 8 | LOD 3 | false | 20 |
| r60 | 8 | 4 | 60 | LOD 3 | false | 20 |
| r120 | 8 | 4 | 120 | LOD 3 | false | 20 |
| c1_n4 | 1 | 4 | 16 | LOD 3 | false | 20 |
| c4_n4 | 4 | 4 | 16 | LOD 3 | false | 20 |
| c16_n4 | 16 | 4 | 16 | LOD 3 | false | 20 |
| c32_n4 | 32 | 4 | 16 | LOD 3 | false | 20 |
| lod0 | 8 | 4 | 16 | LOD 0 | false | 20 |
| lod1_5 | 8 | 4 | 16 | LOD 1.5 | false | 20 |
| lod5 | 8 | 4 | 16 | LOD 5 | false | 20 |
| lod8 | 8 | 4 | 16 | LOD 8 | false | 20 |
| no_target_environment | 8 | 4 | 16 | off | false | 20 |
| temporal_cap5 | 8 | 4 | 16 | LOD 3 | true | 5 |
| temporal_cap20 | 8 | 4 | 16 | LOD 3 | true | 20 |
| temporal_cap80 | 8 | 4 | 16 | LOD 3 | true | 80 |

## Wide GPU timings

Raw durations in milliseconds. Paired time is variant/baseline, expressed as a percentage.

| Preset | Initial/temporal median | Spatial/final median | Total median | Total P95 | Paired time |
|---|---:|---:|---:|---:|---:|
| previous_defaults | 0.3252 | 0.4936 | 0.8378 | 1.2521 | 100.0% |
| balanced | 0.2906 | 0.4916 | 0.8020 | 1.4618 | 96.5% |
| c1_n0 | 0.2636 | 0.4137 | 0.6936 | 1.1841 | 83.6% |
| c4_n0 | 0.2779 | 0.4160 | 0.7119 | 1.1525 | 84.8% |
| c8_n0 | 0.2981 | 0.4176 | 0.7356 | 1.1682 | 83.2% |
| c16_n0 | 0.3445 | 0.4242 | 0.7885 | 1.1724 | 94.0% |
| c32_n0 | 0.4038 | 0.4144 | 0.8370 | 1.2289 | 96.6% |
| n1_r30 | 0.3073 | 0.4606 | 0.7842 | 1.1971 | 93.1% |
| n2_r30 | 0.3190 | 0.4991 | 0.8336 | 1.2285 | 93.9% |
| n4_r30 | 0.3366 | 0.5483 | 0.9033 | 1.2571 | 98.9% |
| n5_r30 | 0.3371 | 0.5546 | 0.9144 | 1.2555 | 104.2% |
| n8_r30 | 0.3212 | 0.5460 | 0.8902 | 1.2779 | 100.8% |
| n16_r30 | 0.3272 | 0.6291 | 0.9773 | 1.4324 | 112.0% |
| r8 | 0.3178 | 0.5043 | 0.8403 | 1.2417 | 95.6% |
| r60 | 0.3097 | 0.5265 | 0.8485 | 1.2589 | 97.2% |
| r120 | 0.3138 | 0.5454 | 0.8768 | 1.2998 | 98.5% |
| c1_n4 | 0.2964 | 0.5410 | 0.8512 | 1.2812 | 93.6% |
| c4_n4 | 0.3142 | 0.5410 | 0.8797 | 1.2338 | 94.6% |
| c16_n4 | 0.3490 | 0.5066 | 0.8867 | 1.2418 | 97.4% |
| c32_n4 | 0.4141 | 0.5016 | 0.9405 | 1.3554 | 103.7% |
| lod0 | 0.6746 | 0.6369 | 1.3305 | 2.0165 | 151.7% |
| lod1_5 | 0.3483 | 0.5732 | 0.9463 | 1.4016 | 105.9% |
| lod5 | 0.3039 | 0.4940 | 0.8178 | 1.2122 | 93.9% |
| lod8 | 0.3068 | 0.5136 | 0.8441 | 1.3281 | 95.0% |
| no_target_environment | 0.3145 | 0.5285 | 0.8609 | 1.2571 | 97.2% |
| temporal_cap5 | 0.3234 | 0.5120 | 0.8522 | 1.4308 | 96.9% |
| temporal_cap20 | 0.3171 | 0.5143 | 0.8489 | 1.2323 | 95.7% |
| temporal_cap80 | 0.3367 | 0.5354 | 0.8954 | 1.4437 | 97.2% |

## Close GPU timings

Raw durations in milliseconds. Paired time is variant/baseline, expressed as a percentage.

| Preset | Initial/temporal median | Spatial/final median | Total median | Total P95 | Paired time |
|---|---:|---:|---:|---:|---:|
| previous_defaults | 0.7937 | 1.3587 | 2.1690 | 2.6507 | 100.0% |
| balanced | 0.6013 | 1.2794 | 1.9033 | 2.4224 | 88.6% |
| c1_n0 | 0.4519 | 0.8969 | 1.3690 | 1.9879 | 63.5% |
| c4_n0 | 0.5107 | 0.8867 | 1.4141 | 1.9857 | 66.1% |
| c8_n0 | 0.6016 | 0.8777 | 1.4966 | 2.0082 | 70.0% |
| c16_n0 | 0.7835 | 0.8644 | 1.6735 | 2.1072 | 77.8% |
| c32_n0 | 1.1402 | 0.8127 | 1.9786 | 2.4485 | 91.7% |
| n1_r30 | 0.6257 | 1.1288 | 1.7707 | 2.5863 | 80.7% |
| n2_r30 | 0.6257 | 1.2068 | 1.8489 | 2.5952 | 84.9% |
| n4_r30 | 0.6415 | 1.4006 | 2.0646 | 3.6305 | 92.6% |
| n5_r30 | 0.6599 | 1.6425 | 2.3287 | 3.6821 | 103.3% |
| n8_r30 | 0.6618 | 1.8915 | 2.5931 | 3.9007 | 116.6% |
| n16_r30 | 0.6612 | 2.5779 | 3.2860 | 3.9158 | 139.5% |
| r8 | 0.6266 | 1.2108 | 1.8656 | 2.5159 | 84.2% |
| r60 | 0.6258 | 1.4526 | 2.0943 | 2.7542 | 95.1% |
| r120 | 0.6263 | 1.4980 | 2.1484 | 2.7307 | 98.3% |
| c1_n4 | 0.4666 | 1.4930 | 1.9959 | 2.7743 | 90.5% |
| c4_n4 | 0.5342 | 1.3849 | 1.9405 | 2.5820 | 88.0% |
| c16_n4 | 0.8167 | 1.2095 | 2.0477 | 2.4422 | 92.8% |
| c32_n4 | 1.2053 | 1.1156 | 2.3446 | 3.6129 | 106.3% |
| lod0 | 4.8035 | 5.6815 | 10.6448 | 11.6676 | 521.8% |
| lod1_5 | 0.5931 | 2.3803 | 2.9809 | 3.2920 | 141.3% |
| lod5 | 0.5972 | 1.1817 | 1.7950 | 2.2952 | 84.1% |
| lod8 | 0.5926 | 1.2689 | 1.8807 | 2.4535 | 88.4% |
| no_target_environment | 0.5709 | 1.3912 | 1.9808 | 2.8943 | 94.0% |
| temporal_cap5 | 0.5900 | 1.2709 | 1.8805 | 2.3447 | 89.1% |
| temporal_cap20 | 0.5892 | 1.2735 | 1.8827 | 2.3423 | 88.3% |
| temporal_cap80 | 0.5946 | 1.2774 | 1.8930 | 2.3607 | 89.1% |

## Complete quality results

NRMSE expressed as a percentage of the geometry-only Reference signal. Neighbor figures are confidence-equivalent accepted neighbors on the final diagnostic frame; here temporal acceptance was zero, so temporal counts equal the initial candidate count.

| Preset | Wide frame error | Close frame error | Wide mean16 error | Close mean16 error | Accepted neighbors W/C | Temporal acceptance W/C |
|---|---:|---:|---:|---:|---:|---:|
| previous_defaults | 164.59% | 194.70% | 41.90% | 49.82% | 2.69 / 3.53 | 0.0% / 0.0% |
| balanced | 191.03% | 242.25% | 47.67% | 61.41% | 2.66 / 3.17 | 0.0% / 0.0% |
| c1_n0 | 655.16% | 1004.09% | 164.45% | 251.49% | 0.00 / 0.00 | 0.0% / 0.0% |
| c4_n0 | 341.86% | 459.13% | 85.08% | 114.93% | 0.00 / 0.00 | 0.0% / 0.0% |
| c8_n0 | 258.85% | 340.33% | 64.49% | 85.35% | 0.00 / 0.00 | 0.0% / 0.0% |
| c16_n0 | 198.21% | 263.90% | 50.12% | 66.91% | 0.00 / 0.00 | 0.0% / 0.0% |
| c32_n0 | 158.86% | 213.16% | 39.93% | 54.26% | 0.00 / 0.00 | 0.0% / 0.0% |
| n1_r30 | 239.69% | 310.20% | 59.70% | 77.89% | 0.53 / 0.71 | 0.0% / 0.0% |
| n2_r30 | 226.34% | 286.04% | 56.50% | 72.07% | 1.08 / 1.42 | 0.0% / 0.0% |
| n4_r30 | 206.09% | 262.18% | 51.49% | 66.31% | 2.16 / 2.83 | 0.0% / 0.0% |
| n5_r30 | 201.01% | 252.36% | 50.20% | 63.87% | 2.69 / 3.53 | 0.0% / 0.0% |
| n8_r30 | 218.23% | 233.70% | 54.68% | 59.28% | 4.31 / 5.65 | 0.0% / 0.0% |
| n16_r30 | 190.28% | 202.92% | 48.27% | 51.63% | 8.62 / 11.30 | 0.0% / 0.0% |
| r8 | 184.90% | 234.23% | 46.82% | 59.31% | 3.10 / 3.45 | 0.0% / 0.0% |
| r60 | 213.87% | 373.82% | 53.27% | 93.68% | 1.64 / 2.39 | 0.0% / 0.0% |
| r120 | 232.91% | 296.18% | 58.02% | 75.07% | 0.88 / 1.88 | 0.0% / 0.0% |
| c1_n4 | 450.25% | 712.51% | 112.54% | 178.14% | 2.66 / 3.17 | 0.0% / 0.0% |
| c4_n4 | 249.51% | 329.04% | 62.16% | 82.99% | 2.66 / 3.17 | 0.0% / 0.0% |
| c16_n4 | 159.71% | 194.37% | 40.44% | 49.76% | 2.66 / 3.17 | 0.0% / 0.0% |
| c32_n4 | 133.06% | 166.51% | 34.08% | 42.97% | 2.66 / 3.17 | 0.0% / 0.0% |
| lod0 | 170.12% | 221.96% | 42.36% | 56.30% | 2.66 / 3.17 | 0.0% / 0.0% |
| lod1_5 | 174.55% | 225.53% | 43.63% | 57.22% | 2.66 / 3.17 | 0.0% / 0.0% |
| lod5 | 241.88% | 500.06% | 60.07% | 125.19% | 2.66 / 3.17 | 0.0% / 0.0% |
| lod8 | 1254.11% | 1273.99% | 314.08% | 318.17% | 2.66 / 3.17 | 0.0% / 0.0% |
| no_target_environment | 673.88% | 830.59% | 170.34% | 207.35% | 2.66 / 3.17 | 0.0% / 0.0% |
| temporal_cap5 | 191.03% | 242.25% | 47.67% | 61.41% | 2.66 / 3.17 | 0.0% / 0.0% |
| temporal_cap20 | 191.03% | 242.25% | 47.67% | 61.41% | 2.66 / 3.17 | 0.0% / 0.0% |
| temporal_cap80 | 191.03% | 242.25% | 47.67% | 61.41% | 2.66 / 3.17 | 0.0% / 0.0% |
