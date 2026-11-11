use spirv_std::glam::{UVec2, Vec2, Vec3, vec2};

use crate::{CameraData, vec4_to_vec3};

/// Camera motion for a static current world-space surface hit, not object motion.
/// `delta = previous_pixel_center - current_pixel_center`, in physical framebuffer
/// pixels (x right, y down). The current center is `frag_coord.xy`, including its
/// half-pixel offset. Add `delta` to that center before choosing integer neighbors.
/// `valid` means history exists and the previous projection is forward and in bounds;
/// it does not guarantee visibility or absence of disocclusion. Invalid deltas are zero.
#[derive(Clone, Copy)]
pub struct MotionVector {
    pub delta: Vec2,
    pub valid: bool,
}

impl MotionVector {
    pub const INVALID: Self = Self {
        delta: Vec2::ZERO,
        valid: false,
    };

    /// Returns the history pixel containing the reprojected current pixel center.
    pub fn previous_pixel(self, pixel: UVec2, extent: UVec2) -> Option<UVec2> {
        if !self.valid {
            return None;
        }
        let center = pixel.as_vec2() + Vec2::splat(0.5) + self.delta;
        let extent = extent.as_vec2();
        if !(center.x >= 0.0 && center.x < extent.x
            && center.y >= 0.0 && center.y < extent.y)
        {
            return None;
        }
        Some(center.as_uvec2())
    }
}

/// Projects a static world-space hit into the last submitted camera's framebuffer.
/// Cameras must have orthonormal bases and positive viewport dimensions/aspect.
/// `current.viewport.w` indicates whether `previous` is available. Pixel centers and
/// returned motion use the raster convention documented on [`MotionVector`].
pub fn camera_motion(
    position: Vec3,
    current_pixel_center: Vec2,
    current: &CameraData,
    previous: &CameraData,
) -> MotionVector {
    if current.viewport.w == 0.0 {
        return MotionVector::INVALID;
    }
    let offset = position - vec4_to_vec3(previous.origin);
    let depth = offset.dot(vec4_to_vec3(previous.direction));
    if !(depth > 0.0) {
        return MotionVector::INVALID;
    }
    let uv = vec2(
        0.5 + offset.dot(vec4_to_vec3(previous.right)) / (2.0 * previous.viewport.x * depth),
        0.5 + offset.dot(vec4_to_vec3(previous.up)) / (2.0 * depth),
    );
    if !(uv.x >= 0.0 && uv.x < 1.0 && uv.y >= 0.0 && uv.y < 1.0) {
        return MotionVector::INVALID;
    }
    MotionVector {
        delta: uv * vec2(previous.viewport.y, previous.viewport.z) - current_pixel_center,
        valid: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirv_std::glam::{vec3, vec4};

    fn camera() -> CameraData {
        let mut camera = CameraData::new(
            [0.0, 0.0, 0.0], [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
        );
        camera.viewport = vec4(2.0, 200.0, 100.0, 1.0);
        camera
    }

    fn position(camera: &CameraData, center: Vec2, depth: f32) -> Vec3 {
        let uv = center / vec2(camera.viewport.y, camera.viewport.z);
        vec4_to_vec3(camera.origin) + depth * (
            vec4_to_vec3(camera.direction)
                + 2.0 * camera.viewport.x * (uv.x - 0.5) * vec4_to_vec3(camera.right)
                + 2.0 * (uv.y - 0.5) * vec4_to_vec3(camera.up)
        )
    }

    fn assert_delta(motion: MotionVector, expected: Vec2) {
        assert!(motion.valid);
        assert!((motion.delta - expected).length() < 0.0001);
    }

    fn assert_invalid(motion: MotionVector) {
        assert!(!motion.valid);
        assert_eq!(motion.delta, Vec2::ZERO);
    }

    #[test]
    fn stationary_off_center_half_integer() {
        let camera = camera();
        let center = vec2(137.5, 23.5);
        let motion = camera_motion(position(&camera, center, 5.0), center, &camera, &camera);
        assert_delta(motion, Vec2::ZERO);
        assert_eq!(motion.previous_pixel(UVec2::new(137, 23), UVec2::new(200, 100)), Some(UVec2::new(137, 23)));
    }

    #[test]
    fn translated_camera_horizontal_and_vertical() {
        let previous = camera();
        let mut current = previous;
        current.origin = vec4(1.0, -2.0, 0.0, 0.0);
        let center = vec2(100.5, 50.5);
        // At depth 5, one world unit spans ten pixels in either axis.
        let motion = camera_motion(position(&current, center, 5.0), center, &current, &previous);
        assert_delta(motion, vec2(10.0, -20.0));
        assert_eq!(motion.previous_pixel(UVec2::new(100, 50), UVec2::new(200, 100)), Some(UVec2::new(110, 30)));
    }

    #[test]
    fn rotated_camera_projection_round_trip() {
        let current = camera();
        let mut previous = current;
        previous.direction = vec4(0.6, 0.0, 0.8, 0.0);
        previous.right = vec4(0.8, 0.0, -0.6, 0.0);
        let previous_center = vec2(120.5, 35.5);
        let hit = position(&previous, previous_center, 5.0);
        let current_center = vec2(
            200.0 * (0.5 + hit.x / (4.0 * hit.z)),
            100.0 * (0.5 + hit.y / (2.0 * hit.z)),
        );
        assert_delta(camera_motion(hit, current_center, &current, &previous), previous_center - current_center);
    }

    #[test]
    fn absent_history_is_invalid() {
        let previous = camera();
        let mut current = previous;
        current.viewport.w = 0.0;
        let motion = camera_motion(vec3(0.0, 0.0, 5.0), vec2(100.5, 50.5), &current, &previous);
        assert_invalid(motion);
        assert_eq!(motion.previous_pixel(UVec2::new(100, 50), UVec2::new(200, 100)), None);
    }

    #[test]
    fn behind_camera_and_offscreen_are_invalid() {
        let camera = camera();
        let center = vec2(100.5, 50.5);
        for hit in [
            vec3(0.0, 0.0, -1.0), vec3(0.0, 0.0, 0.0),
            vec3(-2.1, 0.0, 1.0), vec3(2.0, 0.0, 1.0),
            vec3(0.0, -1.1, 1.0), vec3(0.0, 1.0, 1.0),
        ] {
            assert_invalid(camera_motion(hit, center, &camera, &camera));
        }
    }

    #[test]
    fn fractional_motion_selects_pixel_containing_previous_center() {
        let pixel = UVec2::new(10, 20);
        let extent = UVec2::new(200, 100);
        for (delta, expected) in [
            (vec2(-0.25, 0.25), UVec2::new(10, 20)),
            (vec2(0.5, -0.5), UVec2::new(11, 20)),
            (vec2(-0.75, 0.75), UVec2::new(9, 21)),
        ] {
            let motion = MotionVector { delta, valid: true };
            assert_eq!(motion.previous_pixel(pixel, extent), Some(expected));
        }
    }

    #[test]
    fn previous_pixel_rejects_invalid_coordinates_before_conversion() {
        let pixel = UVec2::new(0, 0);
        let extent = UVec2::new(200, 100);
        for delta in [
            vec2(-0.75, 0.0), vec2(0.0, -0.75),
            vec2(199.5, 0.0), vec2(0.0, 99.5),
            vec2(f32::NAN, 0.0), vec2(0.0, f32::NAN),
            vec2(f32::INFINITY, 0.0), vec2(0.0, f32::NEG_INFINITY),
        ] {
            let motion = MotionVector { delta, valid: true };
            assert_eq!(motion.previous_pixel(pixel, extent), None);
        }
        let motion = MotionVector { delta: Vec2::ZERO, valid: true };
        assert_eq!(motion.previous_pixel(pixel, UVec2::ZERO), None);
    }
}
