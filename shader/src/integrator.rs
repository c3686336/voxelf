use core::f32::consts::{PI, TAU};
use spirv_std::glam::{UVec2, Vec2, Vec3, vec2, vec3};
use spirv_std::image::Image2d;
use spirv_std::Sampler;
#[allow(unused_imports)]
use spirv_std::num_traits::Float;

use crate::reservoir::{LightSample, Reservoir, ReservoirBuilder, TargetEvaluation, TargetEvaluator};
use crate::{Hit, RenderParams, SvodagView, brdf, rng, trace};

/// Source-frame shading data retained alongside each reusable reservoir.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SurfaceData {
    pub normal: [f32; 3],
    pub metallic: f32,
    pub view: [f32; 3],
    pub roughness: f32,
    pub albedo: [f32; 3],
    pub flags: u32,
}

const _: [(); 48] = [(); core::mem::size_of::<SurfaceData>()];

impl SurfaceData {
    const FOUND: u32 = 1;
    const REUSABLE: u32 = 2;

    pub const EMPTY: Self = Self {
        normal: [0.0; 3],
        metallic: 0.0,
        view: [0.0; 3],
        roughness: 0.0,
        albedo: [0.0; 3],
        flags: 0,
    };

    pub fn new(hit: Hit, view: Vec3, constants: &RenderParams) -> Self {
        if !hit.found {
            return Self::EMPTY;
        }
        Self {
            normal: hit.normal.to_array(),
            metallic: constants.metallic,
            view: view.to_array(),
            roughness: constants.roughness,
            albedo: [constants.albedo_r, constants.albedo_g, constants.albedo_b],
            flags: Self::FOUND | if hit.normal.dot(view) > 0.0 { Self::REUSABLE } else { 0 },
        }
    }

    pub fn shading_point(&self) -> ShadingPoint {
        ShadingPoint::new(
            Vec3::from_array(self.normal),
            Vec3::from_array(self.view),
            Vec3::from_array(self.albedo),
            self.metallic,
            self.roughness,
        )
    }

    pub fn found(&self) -> bool {
        self.flags & Self::FOUND != 0
    }

    pub fn is_reusable(&self) -> bool {
        self.flags & Self::REUSABLE != 0
    }

    pub fn hit(&self, origin: Vec3, distance: f32) -> Hit {
        if !self.found() {
            return Hit::miss();
        }
        Hit {
            found: true,
            position: origin - Vec3::from_array(self.view) * distance,
            normal: Vec3::from_array(self.normal),
            distance,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ReusePixel {
    pub reservoir: Reservoir,
    // Reclaims reservoir padding and keeps surface rows 16-byte aligned.
    pub distance: f32,
    pub surface: SurfaceData,
}

const _: [(); 80] = [(); core::mem::size_of::<ReusePixel>()];

impl ReusePixel {
    pub const EMPTY: Self = Self {
        reservoir: Reservoir::EMPTY,
        distance: 0.0,
        surface: SurfaceData::EMPTY,
    };
}

#[derive(Clone, Copy)]
pub struct ShadingPoint {
    normal: Vec3,
    view: Vec3,
    albedo: Vec3,
    metallic: f32,
    roughness: f32,
}

impl ShadingPoint {
    pub fn new(normal: Vec3, view: Vec3, albedo: Vec3, metallic: f32, roughness: f32) -> Self {
        Self { normal, view, albedo, metallic, roughness }
    }

    pub fn evaluate_environment(&self, direction: Vec3, incoming: Vec3) -> TargetEvaluation {
        let cosine = self.normal.dot(direction).max(0.0);
        if cosine <= 0.0 {
            return TargetEvaluation::ZERO;
        }
        let f = brdf::brdf(
            self.albedo,
            self.metallic,
            self.roughness,
            self.normal,
            self.view,
            direction,
        );
        TargetEvaluation { contribution: incoming * f * cosine }
    }
}

impl TargetEvaluator for ShadingPoint {
    fn evaluate(&self, sample: LightSample, incoming: Vec3) -> TargetEvaluation {
        match sample {
            LightSample::Environment(direction) => self.evaluate_environment(direction, incoming),
            LightSample::None => TargetEvaluation::ZERO,
        }
    }
}

/// Cosine-weighted hemisphere sampling, with density cos(theta)/pi.
fn sample_hemisphere(normal: Vec3, u: Vec2) -> (Vec3, f32) {
    let radius = u.x.sqrt();
    let phi = TAU * u.y;
    let z = (1.0 - u.x).sqrt();
    let helper = if normal.z.abs() < 0.999 {
        Vec3::Z
    } else {
        Vec3::X
    };
    let tangent = helper.cross(normal).normalize();
    let bitangent = normal.cross(tangent);
    let direction = tangent * (radius * phi.cos()) + bitangent * (radius * phi.sin()) + normal * z;
    (direction, z / PI)
}

/// Uniform area sampling of a disk; the returned density is in inverse pixel area.
#[inline]
pub fn sample_disc(origin: Vec2, radius: f32, u: Vec2) -> (Vec2, f32) {
    let r = u.x.sqrt();
    let theta = u.y * TAU;
    (vec2(r * theta.cos() * radius, r * theta.sin() * radius) + origin, 1.0 / (PI * radius * radius))
}

pub fn environment_radiance(environment: &Image2d, sampler: &Sampler, direction: Vec3) -> Vec3 {
    environment_radiance_at_lod(environment, sampler, direction, 0.0)
}

pub fn target_environment_radiance(
    environment: &Image2d,
    sampler: &Sampler,
    direction: Vec3,
    constants: &RenderParams,
) -> Vec3 {
    if constants.target_environment == 0 {
        return Vec3::ONE;
    }
    environment_radiance_at_lod(environment, sampler, direction, constants.target_lod)
}

fn environment_radiance_at_lod(
    environment: &Image2d,
    sampler: &Sampler,
    direction: Vec3,
    lod: f32,
) -> Vec3 {
    let uv = vec2(
        0.5 + direction.z.atan2(direction.x) / TAU,
        0.5 - direction.y.clamp(-1.0, 1.0).asin() / PI,
    );
    let value: spirv_std::glam::Vec4 = environment.sample_by_lod(*sampler, uv, lod);
    vec3(value.x, value.y, value.z).max(Vec3::ZERO)
}

pub fn reference(
    hit: Hit,
    view: Vec3,
    pixel: UVec2,
    constants: &RenderParams,
    svodag: SvodagView,
    environment: &Image2d,
    sampler: &Sampler,
) -> Vec3 {
    let albedo = vec3(constants.albedo_r, constants.albedo_g, constants.albedo_b);
    let epsilon = (-(constants.max_depth.min(23) as f32)).exp2() * 0.001;
    let mut radiance = Vec3::ZERO;
    let samples = constants.samples_per_pixel.max(1);
    for sample_index in 0..samples {
        let u = rng::sample_2d(pixel, constants.seed, sample_index);
        let (light, pdf) = sample_hemisphere(hit.normal, u);
        let cosine = hit.normal.dot(light).max(0.0);
        if pdf > 0.0
            && trace(
                hit.position + hit.normal * epsilon,
                light,
                constants.max_depth,
                svodag,
                constants.root_index,
            )
            .found
                == false
        {
            let incoming = environment_radiance(environment, sampler, light);
            let f = brdf::brdf(
                albedo,
                constants.metallic,
                constants.roughness,
                hit.normal,
                view,
                light,
            );
            radiance += incoming * f * (cosine / pdf);
        }
    }
    radiance / samples as f32
}

pub fn initial_reservoir(
    hit: Hit,
    view: Vec3,
    pixel: UVec2,
    constants: &RenderParams,
    environment: &Image2d,
    sampler: &Sampler,
) -> Reservoir {
    let albedo = vec3(constants.albedo_r, constants.albedo_g, constants.albedo_b);
    let target = ShadingPoint::new(
        hit.normal, view, albedo, constants.metallic, constants.roughness,
    );
    let samples = constants.samples_per_pixel.max(1);
    let mut reservoir_builder = ReservoirBuilder::new();
    let mut selected = TargetEvaluation::ZERO;
    for sample_index in 0..samples {
        let u = rng::sample_2d(pixel, constants.seed, rng::merge_counter(rng::RngStream::SamplePicking, sample_index));
        let (light, pdf) = sample_hemisphere(hit.normal, u);

        let coin = rng::sample(pixel, constants.seed, rng::merge_counter(rng::RngStream::SampleMerging, sample_index));
        let sample = LightSample::Environment(light);
        let incoming = target_environment_radiance(environment, sampler, light, constants);
        let evaluation = target.evaluate(sample, incoming);
        if reservoir_builder.update(sample, evaluation.candidate_weight(pdf), coin) {
            selected = evaluation;
        }
    }

    reservoir_builder.finalize(selected)
}

pub fn shade_reservoir(
    hit: Hit,
    view: Vec3,
    constants: &RenderParams,
    svodag: SvodagView,
    environment: &Image2d,
    sampler: &Sampler,
    reservoir: Reservoir,
) -> Vec3 {
    let albedo = vec3(constants.albedo_r, constants.albedo_g, constants.albedo_b);
    let target = ShadingPoint::new(
        hit.normal, view, albedo, constants.metallic, constants.roughness,
    );
    let incoming = match reservoir.sample() {
        LightSample::Environment(light) => environment_radiance(environment, sampler, light),
        LightSample::None => Vec3::ZERO,
    };
    let selected = target.evaluate(reservoir.sample(), incoming);
    let epsilon = (-(constants.max_depth.min(23) as f32)).exp2() * 0.001;
    let visible = match reservoir.sample() {
        LightSample::Environment(light) => {
            !trace(
                hit.position + hit.normal * epsilon,
                light,
                constants.max_depth,
                svodag,
                constants.root_index,
            )
            .found
        }
        LightSample::None => false
    };

    if visible {
        reservoir.w * selected.contribution
    } else {
        Vec3::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_sampler_covers_area_with_normalized_pdf() {
        let origin = vec2(17.0, 23.0);
        let radius = 30.0;
        let area = PI * radius * radius;
        let mut mean_radius_squared = 0.0;
        for i in 0..256 {
            let u = vec2((i as f32 + 0.5) / 256.0, i as f32 / 256.0);
            let (position, pdf) = sample_disc(origin, radius, u);
            let radius_squared = (position - origin).length_squared();
            assert!(radius_squared <= radius * radius);
            assert!((pdf * area - 1.0).abs() < 1e-6);
            mean_radius_squared += radius_squared / 256.0;
        }
        // Uniform disk area has E[r^2] = R^2 / 2, not R^2 / 3.
        assert!((mean_radius_squared - radius * radius * 0.5).abs() < 0.001);
    }

    #[test]
    fn shading_point_target_is_unoccluded_rgb_in_solid_angle() {
        let albedo = Vec3::new(0.8, 0.3, 0.1);
        let point = ShadingPoint::new(Vec3::Y, Vec3::Y, albedo, 0.2, 0.6);
        let direction = Vec3::new(0.6, 0.8, 0.0);
        let incoming = Vec3::new(2.0, 3.0, 5.0);
        let evaluation = point.evaluate_environment(direction, incoming);
        let expected = incoming
            * brdf::brdf(albedo, 0.2, 0.6, Vec3::Y, Vec3::Y, direction)
            * 0.8;
        assert!((evaluation.contribution - expected).abs().max_element() < 1.0e-6);
        assert!((evaluation.p_hat() - expected.element_sum()).abs() < 1.0e-6);
        assert!((evaluation.candidate_weight(0.25) - expected.element_sum() * 4.0).abs() < 1.0e-6);
    }

    #[test]
    fn stored_surface_preserves_historical_view_and_material() {
        let hit = Hit { found: true, position: Vec3::ZERO, normal: Vec3::Y, distance: 0.0 };
        let historical_view = vec3(0.6, 0.8, 0.0);
        let mut constants = RenderParams::new(
            8, crate::SvoIndex(0), [0.8, 0.3, 0.1], 0.7, 0.25,
            false, crate::RendererMode::RestirDI, 1, 0, false,
        );
        let surface = SurfaceData::new(hit, historical_view, &constants);
        constants.albedo_r = 0.1;
        constants.albedo_g = 0.9;
        constants.albedo_b = 0.5;
        constants.metallic = 0.0;
        constants.roughness = 0.9;

        let direction = vec3(-0.3, 0.9, 0.1).normalize();
        let incoming = vec3(2.0, 3.0, 5.0);
        let restored = surface.shading_point().evaluate_environment(direction, incoming);
        let expected = ShadingPoint::new(
            hit.normal, historical_view, vec3(0.8, 0.3, 0.1), 0.7, 0.25,
        ).evaluate_environment(direction, incoming);
        let current = SurfaceData::new(hit, Vec3::Y, &constants)
            .shading_point().evaluate_environment(direction, incoming);

        assert!(surface.is_reusable());
        assert!((restored.contribution - expected.contribution).abs().max_element() < 1.0e-6);
        assert!((restored.contribution - current.contribution).abs().max_element() > 1.0e-3);
    }

    #[test]
    fn shading_point_target_respects_destination_hemisphere_and_black_radiance() {
        let point = ShadingPoint::new(Vec3::Y, Vec3::Y, Vec3::ONE, 0.0, 0.5);
        for direction in [Vec3::NEG_Y, Vec3::X] {
            let evaluation = point.evaluate_environment(direction, Vec3::ONE);
            assert_eq!(evaluation.contribution, Vec3::ZERO);
            assert_eq!(evaluation.p_hat(), 0.0);
            assert_eq!(evaluation.candidate_weight(0.0), 0.0);
        }
        let black = point.evaluate_environment(Vec3::Y, Vec3::ZERO);
        assert_eq!(black.contribution, Vec3::ZERO);
        assert_eq!(black.candidate_weight(0.5), 0.0);
    }

    #[test]
    fn samples_are_on_hemisphere_with_correct_pdf() {
        for sample_index in 0..1024 {
            let u = rng::sample_2d(UVec2::new(3, 7), 17, sample_index);
            let (direction, pdf) = sample_hemisphere(Vec3::Y, u);
            assert!((direction.length() - 1.0).abs() < 1e-5);
            assert!(direction.y >= 0.0);
            assert!((pdf - direction.y / PI).abs() < 1e-6);
        }
    }
}
