use spirv_std::glam::{UVec2, Vec3, vec3};
use spirv_std::image::Image2d;
use spirv_std::Sampler;

use crate::{CameraData, Hit, RenderParams, SvodagView, integrator};
use crate::motion::MotionVector;
use crate::integrator::{ShadingPoint, environment_radiance};
use crate::reservoir::{
    LightSample, Reservoir, ReservoirBuilder, TargetEvaluator,
    pairwise_canonical, pairwise_neighbor,
};
use crate::rng;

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
    let initial = temporal_reservoirs[(pixel.y * camera.viewport.y as u32 + pixel.x) as usize];

    

    initial
}
