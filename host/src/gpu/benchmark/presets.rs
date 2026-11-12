use super::BenchmarkPreset;
use crate::render::{Material, RenderSettings, RendererMode};

/// The original 28 cases plus matched history, target-LOD, and candidate-count controls.
/// Every tuning field is explicit so changing application defaults does not change this control.
pub fn default_presets() -> Vec<BenchmarkPreset> {
    let base = RenderSettings {
        renderer: RendererMode::RestirDI,
        material: Material {
            albedo: [1.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.5,
        },
        samples_per_pixel: 8,
        target_lod: 3.0,
        target_environment: true,
        spatial_radius: 16.0,
        spatial_neighbors: 4,
        temporal_reuse: false,
        history_cap: 20,
        ..RenderSettings::default()
    };
    let cases = [
        (
            "previous_defaults",
            RenderSettings {
                samples_per_pixel: 16,
                spatial_neighbors: 5,
                spatial_radius: 30.0,
                temporal_reuse: true,
                ..base
            },
        ),
        ("balanced", base),
        (
            "c1_n0",
            RenderSettings {
                samples_per_pixel: 1,
                spatial_neighbors: 0,
                ..base
            },
        ),
        (
            "c4_n0",
            RenderSettings {
                samples_per_pixel: 4,
                spatial_neighbors: 0,
                ..base
            },
        ),
        (
            "c8_n0",
            RenderSettings {
                spatial_neighbors: 0,
                ..base
            },
        ),
        (
            "c16_n0",
            RenderSettings {
                samples_per_pixel: 16,
                spatial_neighbors: 0,
                ..base
            },
        ),
        (
            "c32_n0",
            RenderSettings {
                samples_per_pixel: 32,
                spatial_neighbors: 0,
                ..base
            },
        ),
        (
            "n1_r30",
            RenderSettings {
                spatial_neighbors: 1,
                spatial_radius: 30.0,
                ..base
            },
        ),
        (
            "n2_r30",
            RenderSettings {
                spatial_neighbors: 2,
                spatial_radius: 30.0,
                ..base
            },
        ),
        (
            "n4_r30",
            RenderSettings {
                spatial_radius: 30.0,
                ..base
            },
        ),
        (
            "n5_r30",
            RenderSettings {
                spatial_neighbors: 5,
                spatial_radius: 30.0,
                ..base
            },
        ),
        (
            "n8_r30",
            RenderSettings {
                spatial_neighbors: 8,
                spatial_radius: 30.0,
                ..base
            },
        ),
        (
            "n16_r30",
            RenderSettings {
                spatial_neighbors: 16,
                spatial_radius: 30.0,
                ..base
            },
        ),
        (
            "r8",
            RenderSettings {
                spatial_radius: 8.0,
                ..base
            },
        ),
        (
            "r60",
            RenderSettings {
                spatial_radius: 60.0,
                ..base
            },
        ),
        (
            "r120",
            RenderSettings {
                spatial_radius: 120.0,
                ..base
            },
        ),
        (
            "c1_n4",
            RenderSettings {
                samples_per_pixel: 1,
                ..base
            },
        ),
        (
            "c4_n4",
            RenderSettings {
                samples_per_pixel: 4,
                ..base
            },
        ),
        (
            "c16_n4",
            RenderSettings {
                samples_per_pixel: 16,
                ..base
            },
        ),
        (
            "c32_n4",
            RenderSettings {
                samples_per_pixel: 32,
                ..base
            },
        ),
        (
            "lod0",
            RenderSettings {
                target_lod: 0.0,
                ..base
            },
        ),
        (
            "lod1_5",
            RenderSettings {
                target_lod: 1.5,
                ..base
            },
        ),
        (
            "lod5",
            RenderSettings {
                target_lod: 5.0,
                ..base
            },
        ),
        (
            "lod8",
            RenderSettings {
                target_lod: 8.0,
                ..base
            },
        ),
        (
            "no_target_environment",
            RenderSettings {
                target_environment: false,
                ..base
            },
        ),
        (
            "temporal_cap5",
            RenderSettings {
                temporal_reuse: true,
                history_cap: 5,
                ..base
            },
        ),
        (
            "temporal_cap20",
            RenderSettings {
                temporal_reuse: true,
                ..base
            },
        ),
        (
            "temporal_cap80",
            RenderSettings {
                temporal_reuse: true,
                history_cap: 80,
                ..base
            },
        ),
        (
            "temporal_c16_cap5",
            RenderSettings {
                samples_per_pixel: 16,
                temporal_reuse: true,
                history_cap: 5,
                ..base
            },
        ),
        (
            "temporal_c16_cap20",
            RenderSettings {
                samples_per_pixel: 16,
                temporal_reuse: true,
                ..base
            },
        ),
        (
            "temporal_c16_cap80",
            RenderSettings {
                samples_per_pixel: 16,
                temporal_reuse: true,
                history_cap: 80,
                ..base
            },
        ),
        (
            "temporal_only_cap20",
            RenderSettings {
                spatial_neighbors: 0,
                temporal_reuse: true,
                ..base
            },
        ),
        (
            "temporal_c16_lod0_cap20",
            RenderSettings {
                samples_per_pixel: 16,
                target_lod: 0.0,
                temporal_reuse: true,
                ..base
            },
        ),
        (
            "temporal_c16_lod1_5_cap20",
            RenderSettings {
                samples_per_pixel: 16,
                target_lod: 1.5,
                temporal_reuse: true,
                ..base
            },
        ),
        (
            "temporal_c32_cap20",
            RenderSettings {
                samples_per_pixel: 32,
                temporal_reuse: true,
                ..base
            },
        ),
    ];
    cases
        .into_iter()
        .map(|(name, settings)| BenchmarkPreset {
            name: name.to_owned(),
            settings,
        })
        .collect()
}
