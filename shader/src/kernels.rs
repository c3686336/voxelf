use spirv_std::glam::{UVec2, Vec2, Vec3, vec3};
use spirv_std::image::Image2d;
use spirv_std::Sampler;

use crate::{CameraData, Hit, RenderParams, SvodagView, integrator};
use crate::motion::MotionVector;
use crate::integrator::{ShadingPoint, environment_radiance};
use crate::reservoir::{
    LightSample, Reservoir, ReservoirBuilder, TargetEvaluation, TargetEvaluator,
    pairwise_canonical, pairwise_neighbor,
};
use crate::rng;

const SPATIAL_SAMPLES: u32 = 5;
const SPATIAL_RADIUS: f32 = 30.0;

/// Initial RIS plus checked pairwise-MIS temporal reuse for environment lighting.
pub fn temporal(
    hit: Hit,
    view: Vec3,
    pixel: UVec2,
    motion: MotionVector,
    camera: &CameraData,
    constants: &RenderParams,
    _svodag: SvodagView,
    environment: &Image2d,
    sampler: &Sampler,
    previous_reservoirs: &[Reservoir],
) -> Reservoir {
    let initial = integrator::initial_reservoir(hit, view, pixel, constants, environment, sampler);
    let albedo: Vec3 = vec3(constants.albedo_r, constants.albedo_g, constants.albedo_b);
    let target = ShadingPoint::new(
        hit.normal, view, albedo, constants.metallic, constants.roughness,
    );

    let extent = UVec2::new(camera.viewport.y as u32, camera.viewport.z as u32);
    if let Some(previous_pixel) = motion.previous_pixel(pixel, extent) {
        let index = (previous_pixel.y * extent.x + previous_pixel.x) as usize;
        if index < previous_reservoirs.len() {
            let mut previous = previous_reservoirs[index];
            previous.cap_m();
            if initial.proposal_normal != 0 && previous.m > 0 && previous.proposal_normal != 0 {
                let history_incoming = match previous.sample() {
                    LightSample::Environment(light) => environment_radiance(environment, sampler, light),
                    LightSample::None => Vec3::ZERO,
                };
                previous.p_hat = target.evaluate(previous.sample(), history_incoming).p_hat();
                let mut builder = ReservoirBuilder::new();
                builder.merge(
                    pairwise_canonical(initial, previous),
                    rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::TemporalReuse, 0)),
                );
                builder.merge(
                    pairwise_neighbor(previous, initial),
                    rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::TemporalReuse, 1)),
                );
                let incoming = if builder.sample == previous.sample() {
                    history_incoming
                } else {
                    match builder.sample {
                        LightSample::Environment(light) => environment_radiance(environment, sampler, light),
                        LightSample::None => Vec3::ZERO,
                    }
                };
                let mut result = builder.finalize_mis(target.evaluate(builder.sample, incoming));
                result.proposal_normal = initial.proposal_normal;
                return result;
            }
        }
    }

    initial
}

/// Averages canonical/neighbor pair estimators from this frame's temporal buffer.
/// Input is immutable; the fragment entry point owns the final-buffer write.
pub fn spatial(
    hit: Hit,
    view: Vec3,
    pixel: UVec2,
    _motion: MotionVector,
    camera: &CameraData,
    constants: &RenderParams,
    _svodag: SvodagView,
    environment: &Image2d,
    sampler: &Sampler,
    temporal_reservoirs: &[Reservoir],
) -> Reservoir {
    let extent = UVec2::new(camera.viewport.y as u32, camera.viewport.z as u32);
    let initial = temporal_reservoirs[(pixel.y * extent.x + pixel.x) as usize];
    if initial.proposal_normal == 0 {
        return initial;
    }
    let albedo: Vec3 = vec3(constants.albedo_r, constants.albedo_g, constants.albedo_b);
    let target = ShadingPoint::new(
        hit.normal, view, albedo, constants.metallic, constants.roughness,
    );

    let origin = pixel.as_vec2() + Vec2::splat(0.5);

    let mut builder = ReservoirBuilder::new();
    let mut accepted_pairs = 0;

    for neighbor_index in 0..SPATIAL_SAMPLES {
        let u = rng::sample_2d(pixel, constants.seed, rng::merge_counter(rng::RngStream::SpatialPick, neighbor_index));
        let (neighbor_position, _) = integrator::sample_disc(origin, SPATIAL_RADIUS, u);
        let Some(index) = spatial_neighbor_index(neighbor_position, extent) else {
            continue;
        };
        if index >= temporal_reservoirs.len() {
            continue;
        }
        let mut neighbor = temporal_reservoirs[index];

        if neighbor.m > 0 && neighbor.proposal_normal != 0 {
            let neighbor_incoming = match neighbor.sample() {
                LightSample::Environment(light) => environment_radiance(environment, sampler, light),
                LightSample::None => Vec3::ZERO,
            };
            neighbor.p_hat = target.evaluate(neighbor.sample(), neighbor_incoming).p_hat();

            builder.merge(
                pairwise_canonical(initial, neighbor),
                rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::SpatialMergingCannonical, neighbor_index))
            );

            builder.merge(
                pairwise_neighbor(neighbor, initial),
                rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::SpatialMergingNeighbor, neighbor_index))
            );
            accepted_pairs += 1;
        }
    }

    let incoming = match builder.sample {
        LightSample::Environment(light) => environment_radiance(environment, sampler, light),
        LightSample::None => Vec3::ZERO,
    };

    let selected = target.evaluate(builder.sample, incoming);
    finalize_spatial(&mut builder, initial, selected, accepted_pairs)
}

fn spatial_neighbor_index(position: Vec2, extent: UVec2) -> Option<usize> {
    if !(position.x >= 0.0 && position.x < extent.x as f32
        && position.y >= 0.0 && position.y < extent.y as f32)
    {
        return None;
    }
    let pixel = position.as_uvec2();
    Some((pixel.y * extent.x + pixel.x) as usize)
}

fn finalize_spatial(
    builder: &mut ReservoirBuilder,
    canonical: Reservoir,
    selected: TargetEvaluation,
    accepted_pairs: u32,
) -> Reservoir {
    if accepted_pairs == 0 {
        return canonical;
    }
    // Each pair estimates the full integral. Average pairs, not candidate counts.
    builder.w_total /= accepted_pairs as f32;
    let mut result = builder.finalize_mis(selected);
    result.proposal_normal = canonical.proposal_normal;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirv_std::glam::vec2;

    fn canonical() -> Reservoir {
        let mut reservoir = Reservoir {
            direction: [0.0, 0.0, 1.0],
            w: 2.0,
            m: 1,
            sample_kind: 1,
            proposal_normal: 0,
            p_hat: 3.0,
        };
        reservoir.set_proposal_normal(Vec3::Z);
        reservoir
    }

    #[test]
    fn spatial_indices_use_physical_width_and_reject_before_integer_conversion() {
        let extent = UVec2::new(640, 480);
        assert_eq!(spatial_neighbor_index(vec2(639.5, 479.5), extent), Some(307199));
        assert_eq!(
            spatial_neighbor_index(vec2(479.5, 639.5), UVec2::new(480, 640)),
            Some(307199),
        );
        for position in [
            vec2(-0.1, 7.0), vec2(7.0, -0.1),
            vec2(640.0, 7.0), vec2(7.0, 480.0),
            vec2(0.0, 500.0), vec2(f32::NAN, 7.0),
            vec2(7.0, f32::INFINITY),
        ] {
            assert_eq!(spatial_neighbor_index(position, extent), None);
        }
    }

    #[test]
    fn spatial_pair_average_does_not_multiply_radiance_by_neighbor_count() {
        let canonical = canonical();
        let mut builder = ReservoirBuilder::new();
        for _ in 0..SPATIAL_SAMPLES {
            builder.merge(pairwise_canonical(canonical, canonical), 0.5);
            builder.merge(pairwise_neighbor(canonical, canonical), 0.5);
        }
        let selected = TargetEvaluation { contribution: Vec3::ONE };
        let result = finalize_spatial(&mut builder, canonical, selected, SPATIAL_SAMPLES);
        assert_eq!(result.sample(), canonical.sample());
        assert!((result.w - 2.0).abs() < 1e-6);
        assert_eq!(result.p_hat, 3.0);
    }

    #[test]
    fn spatial_without_neighbors_preserves_canonical_estimate() {
        let canonical = canonical();
        let result = finalize_spatial(
            &mut ReservoirBuilder::new(), canonical, TargetEvaluation::ZERO, 0,
        );
        assert_eq!(result.sample(), canonical.sample());
        assert_eq!(result.w, canonical.w);
        assert_eq!(result.m, canonical.m);
        assert_eq!(result.p_hat, canonical.p_hat);
        assert_eq!(result.proposal_normal, canonical.proposal_normal);
    }
}
