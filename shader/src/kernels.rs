use spirv_std::glam::{UVec2, Vec2, Vec3};
use spirv_std::image::Image2d;
use spirv_std::Sampler;

use crate::{CameraData, Hit, RenderParams, SvodagView, integrator};
use crate::motion::MotionVector;
use crate::integrator::{ReusePixel, SurfaceData, target_environment_radiance};
use crate::reservoir::{
    LightSample, Reservoir, ReservoirBuilder, TargetEvaluation, TargetEvaluator,
    pairwise_canonical, pairwise_neighbor,
};
use crate::rng;

pub const MAX_SPATIAL_NEIGHBORS: u32 = 16;

/// Fresh RIS plus one reprojected source using target-based defensive pairwise MIS.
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
    previous_pixels: &[ReusePixel],
) -> Reservoir {
    let canonical = integrator::initial_reservoir(hit, view, pixel, constants, environment, sampler);
    if constants.temporal_reuse == 0 || constants.history_cap == 0 {
        return canonical;
    }
    let surface = SurfaceData::new(hit, view, constants);
    if !surface.is_reusable() {
        return canonical;
    }
    let extent = UVec2::new(camera.viewport.y as u32, camera.viewport.z as u32);
    let Some(previous_pixel) = motion.previous_pixel(pixel, extent) else {
        return canonical;
    };
    let index = (previous_pixel.y * extent.x + previous_pixel.x) as usize;
    if index >= previous_pixels.len() {
        return canonical;
    }
    let source = &previous_pixels[index];
    let normal_similarity = Vec3::from_array(source.surface.normal).dot(Vec3::from_array(surface.normal));
    if normal_similarity <= 0.9 || !source.surface.is_reusable() || source.reservoir.m == 0 {
        return canonical;
    }

    let target = surface.shading_point();
    let source_target = source.surface.shading_point();
    let mut previous = source.reservoir;
    previous.cap_m(constants.history_cap);
    let canonical_incoming = match canonical.sample() {
        LightSample::Environment(light) => target_environment_radiance(environment, sampler, light, constants),
        LightSample::None => Vec3::ZERO,
    };
    let previous_incoming = match previous.sample() {
        LightSample::Environment(light) => target_environment_radiance(environment, sampler, light, constants),
        LightSample::None => Vec3::ZERO,
    };
    // Source caches remain source evaluations. Only the two cross-targets are new.
    let previous_evaluation = target.evaluate(previous.sample(), previous_incoming);
    let previous_at_canonical = source_target.evaluate(canonical.sample(), canonical_incoming).p_hat();
    let (candidate, canonical_correction) = pairwise_neighbor(
        previous, canonical, previous_evaluation.p_hat(), previous_at_canonical, previous.m,
    );
    let mut builder = ReservoirBuilder::new();
    let mut selected = TargetEvaluation::ZERO;
    if builder.merge(
        candidate,
        rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::TemporalReuse, 0)),
    ) {
        selected = previous_evaluation;
    }
    if builder.merge(
        pairwise_canonical(canonical, previous.m, canonical_correction),
        rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::TemporalReuse, 1)),
    ) {
        selected = target.evaluate(canonical.sample(), canonical_incoming);
    }
    builder.finalize_mis(selected)
}

/// Streams distinct source neighbors once, then merges the canonical source once.
/// Input is immutable; the fragment entry point owns the final-buffer write.
pub fn spatial(
    _hit: Hit,
    _view: Vec3,
    pixel: UVec2,
    _motion: MotionVector,
    camera: &CameraData,
    constants: &RenderParams,
    _svodag: SvodagView,
    environment: &Image2d,
    sampler: &Sampler,
    temporal_pixels: &[ReusePixel],
) -> Reservoir {
    let extent = UVec2::new(camera.viewport.y as u32, camera.viewport.z as u32);
    let current_index = (pixel.y * extent.x + pixel.x) as usize;
    let current = &temporal_pixels[current_index];
    let canonical = current.reservoir;
    if constants.spatial_neighbors == 0 || constants.spatial_radius <= 0.0 || !current.surface.is_reusable() {
        return canonical;
    }
    // Confidence Cn must be known before streaming any neighbor MIS term.
    let (indices, count, neighbor_m) = spatial_neighbor_indices(
        pixel, extent, constants.seed, temporal_pixels, constants.spatial_radius, constants.spatial_neighbors,
    );
    if count == 0 {
        return canonical;
    }

    let target = current.surface.shading_point();
    let canonical_incoming = match canonical.sample() {
        LightSample::Environment(light) => target_environment_radiance(environment, sampler, light, constants),
        LightSample::None => Vec3::ZERO,
    };
    let mut builder = ReservoirBuilder::new();
    let mut selected = TargetEvaluation::ZERO;
    let mut canonical_correction = 0.0;
    for neighbor_index in 0..count {
        let source = &temporal_pixels[indices[neighbor_index] as usize];
        let neighbor = source.reservoir;
        let neighbor_incoming = match neighbor.sample() {
            LightSample::Environment(light) => target_environment_radiance(environment, sampler, light, constants),
            LightSample::None => Vec3::ZERO,
        };
        let neighbor_evaluation = target.evaluate(neighbor.sample(), neighbor_incoming);
        let neighbor_at_canonical = source.surface.shading_point()
            .evaluate(canonical.sample(), canonical_incoming).p_hat();
        let (candidate, correction) = pairwise_neighbor(
            neighbor, canonical, neighbor_evaluation.p_hat(), neighbor_at_canonical, neighbor_m,
        );
        canonical_correction += correction;
        if builder.merge(
            candidate,
            rng::sample(
                pixel, constants.seed,
                rng::merge_counter(rng::RngStream::SpatialMergingNeighbor, neighbor_index as u32),
            ),
        ) {
            selected = neighbor_evaluation;
        }
    }
    if builder.merge(
        pairwise_canonical(canonical, neighbor_m, canonical_correction),
        rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::SpatialMergingCannonical, 0)),
    ) {
        selected = target.evaluate(canonical.sample(), canonical_incoming);
    }
    builder.finalize_mis(selected)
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

fn spatial_neighbor_indices(
    pixel: UVec2,
    extent: UVec2,
    seed: u32,
    pixels: &[ReusePixel],
    radius: f32,
    neighbors: u32,
) -> ([u32; MAX_SPATIAL_NEIGHBORS as usize], usize, u32) {
    let current_index = (pixel.y * extent.x + pixel.x) as usize;
    let origin = pixel.as_vec2() + Vec2::splat(0.5);
    let mut indices = [u32::MAX; MAX_SPATIAL_NEIGHBORS as usize];
    let mut count = 0;
    let mut total_m = 0;
    for sample_index in 0..neighbors.min(MAX_SPATIAL_NEIGHBORS) {
        let u = rng::sample_2d(pixel, seed, rng::merge_counter(rng::RngStream::SpatialPick, sample_index));
        let (position, _) = integrator::sample_disc(origin, radius, u);
        let Some(index) = spatial_neighbor_index(position, extent) else {
            continue;
        };
        if index >= pixels.len() || index == current_index {
            continue;
        }
        let source = &pixels[index];
        if !source.surface.is_reusable() || source.reservoir.m == 0 {
            continue;
        }
        let mut duplicate = false;
        for previous in 0..count {
            duplicate |= indices[previous] == index as u32;
        }
        if !duplicate {
            indices[count] = index as u32;
            count += 1;
            total_m += source.reservoir.m;
        }
    }
    (indices, count, total_m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirv_std::glam::vec2;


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

}
