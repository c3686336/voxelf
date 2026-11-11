use spirv_std::glam::{UVec2, Vec3, vec3};
use spirv_std::image::Image2d;
use spirv_std::Sampler;

use crate::{CameraData, Hit, RenderParams, SvodagView, integrator};
use crate::motion::MotionVector;
use crate::integrator::{ShadingPoint, environment_radiance};
use crate::reservoir::{LightSample, Reservoir};
use crate::rng;

/// Initial RIS plus checked, same-hemisphere temporal reuse for environment lighting.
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
    let mut initial = integrator::initial_reservoir(hit, view, pixel, constants, environment, sampler);
    let albedo: Vec3 = vec3(constants.albedo_r, constants.albedo_g, constants.albedo_b);
    let target = ShadingPoint::new(
        hit.normal, view, albedo, constants.metallic, constants.roughness,
    );

    let extent = UVec2::new(camera.viewport.y as u32, camera.viewport.z as u32);
    if let Some(previous_pixel) = motion.previous_pixel(pixel, extent) {
        let index = (previous_pixel.y * extent.x + previous_pixel.x) as usize;
        if index < previous_reservoirs.len() {
            let history = &previous_reservoirs[index];
            if history.m > 0 && history.has_matching_proposal(hit.normal) {
                let incoming = match history.sample() {
                    LightSample::Environment(light) => environment_radiance(environment, sampler, light),
                    LightSample::None => Vec3::ZERO,
                };
                let shifted = history.shift_environment(&target, incoming);
                let coin = rng::sample(
                    pixel, constants.seed, rng::merge_counter(rng::RngStream::TemporalReuse, 0),
                );
                initial.merge(shifted, coin);
            }
        }
    }

    // Merge can replace the fresh selection, including when all fresh weights are zero.
    let incoming = match initial.sample {
        LightSample::Environment(light) => environment_radiance(environment, sampler, light),
        LightSample::None => Vec3::ZERO,
    };
    let mut reservoir = initial.finalize(&target, incoming).0;
    if hit.normal.dot(view) > 0.0 {
        // Empty selections still represent proposals from this hemisphere.
        reservoir.set_proposal_normal(hit.normal);
    }
    reservoir
}

/// Spatial editing boundary. Preserves this pixel's temporal reservoir.
/// Input is immutable; the fragment entry point owns the final-buffer write.
pub fn spatial(
    _hit: Hit,
    _view: Vec3,
    pixel: UVec2,
    _motion: MotionVector,
    camera: &CameraData,
    _constants: &RenderParams,
    _svodag: SvodagView,
    _environment: &Image2d,
    _sampler: &Sampler,
    temporal_reservoirs: &[Reservoir],
) -> Reservoir {
    temporal_reservoirs[(pixel.y * camera.viewport.y as u32 + pixel.x) as usize]
}
