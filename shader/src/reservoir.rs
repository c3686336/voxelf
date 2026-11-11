use spirv_std::glam::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightSample {
    Environment(Vec3),
    None,
}

/// Unoccluded target evaluation at a shading point in the solid-angle measure.
///
/// `contribution` is `max(N · L, 0) * incoming * BRDF`, and `p_hat` is the
/// scalar sum of its RGB channels (`contribution.element_sum()`).
#[derive(Clone, Copy)]
pub struct TargetEvaluation {
    pub contribution: Vec3,
}

impl TargetEvaluation {
    pub const ZERO: Self = Self {
        contribution: Vec3::ZERO,
    };

    pub fn p_hat(self) -> f32 {
        self.contribution.element_sum()
    }

    pub fn candidate_weight(self, proposal_pdf: f32) -> f32 {
        let target = self.p_hat();
        if proposal_pdf > 0.0 && target > 0.0 {
            target / proposal_pdf
        } else {
            0.0
        }
    }
}

/// Pure shading-point evaluation; resource-backed incident radiance is supplied
/// separately so opaque texture/sampler handles never enter shader structs.
pub trait TargetEvaluator {
    fn evaluate(&self, sample: LightSample, incoming: Vec3) -> TargetEvaluation;
}

#[derive(Clone, Copy)]
pub struct ReservoirBuilder {
    pub sample: LightSample,
    pub w_total: f32,
    pub m: u32,
}

impl ReservoirBuilder {
    pub fn new() -> Self {
        Self {
            sample: LightSample::None,
            w_total: 0.0,
            m: 0,
        }
    }

    pub fn update(&mut self, sample: LightSample, w: f32, thres: f32) {
        self.merge(ShiftedReservoir { sample, w, m: 1 }, thres);
    }

    pub fn merge(&mut self, shifted: ShiftedReservoir, thres: f32) {
        if shifted.m > 0 && shifted.w > 0.0 {
            if thres * (self.w_total + shifted.w) < shifted.w {
                self.sample = shifted.sample;
            }
            self.w_total += shifted.w;
        }
        self.m += shifted.m;
    }

    pub fn finalize<T: TargetEvaluator>(
        &self,
        target: &T,
        incoming: Vec3,
    ) -> (Reservoir, TargetEvaluation) {
        let selected = match self.sample {
            LightSample::Environment(_) => target.evaluate(self.sample, incoming),
            LightSample::None => TargetEvaluation::ZERO,
        };
        let p_hat = selected.p_hat();
        let w = if self.m > 0 && p_hat > 0.0 {
            self.w_total / (self.m as f32 * p_hat)
        } else {
            0.0
        };
        (Reservoir::from_sample(self.sample, w, self.m), selected)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Reservoir {
    pub direction: [f32; 3],
    pub w: f32,
    pub m: u32,
    pub sample_kind: u32,
    pub proposal_normal: u32,
    pub padding: u32,
}

const _: [(); 32] = [(); core::mem::size_of::<Reservoir>()];

impl Reservoir {
    pub const EMPTY: Self = Self {
        direction: [0.0; 3],
        w: 0.0,
        m: 0,
        sample_kind: 0,
        proposal_normal: 0,
        padding: 0,
    };

    fn from_sample(sample: LightSample, w: f32, m: u32) -> Self {
        let (direction, sample_kind) = match sample {
            LightSample::Environment(direction) => (direction.to_array(), 1),
            LightSample::None => ([0.0; 3], 0),
        };
        Self {
            direction,
            w,
            m,
            sample_kind,
            proposal_normal: 0,
            padding: 0,
        }
    }

    /// Records the axis-aligned hemisphere used to generate candidates.
    pub fn set_proposal_normal(&mut self, normal: Vec3) {
        self.proposal_normal = encode_proposal_normal(normal);
    }

    /// Checks proposal support independently of the selected sample or weight.
    pub fn has_matching_proposal(&self, normal: Vec3) -> bool {
        let code = encode_proposal_normal(normal);
        code != 0 && self.proposal_normal == code
    }

    pub fn sample(&self) -> LightSample {
        match self.sample_kind {
            1 => LightSample::Environment(Vec3::from_array(self.direction)),
            _ => LightSample::None,
        }
    }

    /// Shifts a distant-environment reservoir to a `destination` target while
    /// preserving light direction (solid-angle Jacobian `J = 1`).
    ///
    /// Re-evaluates `p_hat` at `destination` (yielding zero outside the
    /// destination target support) and returns the resampling weight
    /// `destination_p_hat * self.w * self.m` alongside the source sample count.
    /// This helper only computes the directional shift weight; it does not
    /// implement a full unbiased spatiotemporal merge policy (source/destination
    /// proposal-support policy, MIS normalization, disocclusion rejection, and
    /// reprojection are not handled here).
    pub fn shift_environment<T: TargetEvaluator>(
        &self,
        destination: &T,
        incoming: Vec3,
    ) -> ShiftedReservoir {
        let sample = self.sample();
        if let LightSample::Environment(_) = sample {
            if self.m > 0 && self.w > 0.0 {
                let p_hat = destination.evaluate(sample, incoming).p_hat();
                let w = if p_hat > 0.0 {
                    p_hat * self.w * self.m as f32
                } else {
                    0.0
                };
                return ShiftedReservoir {
                    sample,
                    w,
                    m: self.m,
                };
            }
        }
        ShiftedReservoir {
            sample: LightSample::None,
            w: 0.0,
            m: self.m,
        }
    }
}

fn encode_proposal_normal(normal: Vec3) -> u32 {
    if normal == Vec3::X {
        1
    } else if normal == -Vec3::X {
        2
    } else if normal == Vec3::Y {
        3
    } else if normal == -Vec3::Y {
        4
    } else if normal == Vec3::Z {
        5
    } else if normal == -Vec3::Z {
        6
    } else {
        0
    }
}

#[derive(Clone, Copy)]
pub struct ShiftedReservoir {
    pub sample: LightSample,
    pub w: f32,
    pub m: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DirectionalTarget {
        x: Vec3,
        y: Vec3,
    }

    impl TargetEvaluator for DirectionalTarget {
        fn evaluate(&self, sample: LightSample, _incoming: Vec3) -> TargetEvaluation {
            let contribution = match sample {
                LightSample::Environment(direction) if direction == Vec3::X => self.x,
                LightSample::Environment(direction) if direction == Vec3::Y => self.y,
                _ => Vec3::ZERO,
            };
            TargetEvaluation { contribution }
        }
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1.0e-5, "{actual} != {expected}");
    }

    fn assert_rgb_close(actual: Vec3, expected: Vec3) {
        for (actual, expected) in actual.to_array().into_iter().zip(expected.to_array()) {
            assert_close(actual, expected);
        }
    }

    fn two_candidates(target: &DirectionalTarget, coin: f32) -> ReservoirBuilder {
        let mut builder = ReservoirBuilder::new();
        let x = LightSample::Environment(Vec3::X);
        let y = LightSample::Environment(Vec3::Y);
        builder.update(x, target.evaluate(x, Vec3::ONE).candidate_weight(0.25), 0.0);
        builder.update(y, target.evaluate(y, Vec3::ONE).candidate_weight(0.5), coin);
        builder
    }

    #[test]
    fn proposal_support_matches_only_the_same_axis_normal() {
        let normals = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
        for normal in normals {
            let mut reservoir = Reservoir::from_sample(LightSample::Environment(Vec3::Y), 1.0, 2);
            reservoir.set_proposal_normal(normal);
            for other in normals {
                assert_eq!(reservoir.has_matching_proposal(other), normal == other);
            }
        }
    }

    #[test]
    fn untagged_and_invalid_proposals_do_not_match() {
        let untagged = Reservoir::from_sample(LightSample::Environment(Vec3::X), 1.0, 2);
        for normal in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            assert!(!untagged.has_matching_proposal(normal));
            assert!(!Reservoir::EMPTY.has_matching_proposal(normal));
        }
        let mut reservoir = untagged;
        for invalid in [Vec3::ZERO, Vec3::ONE, Vec3::X * 2.0, Vec3::new(1.0, 0.001, 0.0)] {
            reservoir.set_proposal_normal(Vec3::X);
            assert!(!reservoir.has_matching_proposal(invalid));
            reservoir.set_proposal_normal(invalid);
            assert!(!reservoir.has_matching_proposal(invalid));
            assert!(!reservoir.has_matching_proposal(Vec3::X));
        }
    }

    #[test]
    fn tagged_zero_weight_history_preserves_normalization_count() {
        let black = DirectionalTarget { x: Vec3::ZERO, y: Vec3::ZERO };
        let (mut history, _) = two_candidates(&black, 0.0).finalize(&black, Vec3::ONE);
        history.set_proposal_normal(Vec3::X);
        assert_eq!(history.w, 0.0);
        assert_eq!(history.m, 2);
        assert_eq!(history.sample(), LightSample::None);
        assert!(history.has_matching_proposal(Vec3::X));

        let target = DirectionalTarget { x: Vec3::ONE, y: Vec3::ONE };
        let mut builder = ReservoirBuilder::new();
        if history.has_matching_proposal(Vec3::X) {
            builder.merge(history.shift_environment(&target, Vec3::ONE), 0.0);
        }
        let sample = LightSample::Environment(Vec3::X);
        builder.update(sample, target.evaluate(sample, Vec3::ONE).candidate_weight(0.5), 0.0);
        let (result, selected) = builder.finalize(&target, Vec3::ONE);
        assert_eq!(result.m, 3);
        assert_close(result.w, 2.0 / 3.0);
        assert_rgb_close(selected.contribution * result.w, Vec3::splat(2.0 / 3.0));
    }

    #[test]
    fn normalization_uses_selected_target_and_candidate_count() {
        let target = DirectionalTarget {
            x: Vec3::new(1.0, 2.0, 0.0),
            y: Vec3::new(0.0, 4.0, 0.0),
        };
        let builder = two_candidates(&target, 0.9);
        let (reservoir, selected) = builder.finalize(&target, Vec3::ONE);
        assert_eq!(reservoir.sample(), LightSample::Environment(Vec3::X));
        assert_eq!(reservoir.m, 2);
        assert_close(builder.w_total, 20.0);
        assert_close(reservoir.w, 20.0 / 6.0);
        assert_rgb_close(selected.contribution * reservoir.w, Vec3::new(10.0 / 3.0, 20.0 / 3.0, 0.0));
    }

    #[test]
    fn zero_weight_candidates_preserve_normalization_count() {
        let target = DirectionalTarget { x: Vec3::ZERO, y: Vec3::ONE };
        let mut builder = ReservoirBuilder::new();
        let x = LightSample::Environment(Vec3::X);
        let y = LightSample::Environment(Vec3::Y);
        builder.update(x, target.evaluate(x, Vec3::ONE).candidate_weight(0.5), 0.0);
        builder.update(x, target.evaluate(x, Vec3::ONE).candidate_weight(0.0), 0.0);
        builder.update(y, target.evaluate(y, Vec3::ONE).candidate_weight(0.0), 0.0);
        builder.update(y, target.evaluate(y, Vec3::ONE).candidate_weight(0.5), 0.0);
        let (reservoir, selected) = builder.finalize(&target, Vec3::ONE);
        assert_eq!(reservoir.m, 4);
        assert_close(reservoir.w, 0.5);
        assert_rgb_close(selected.contribution * reservoir.w, Vec3::splat(0.5));
    }

    #[test]
    fn empty_and_zero_target_reservoirs_remain_finite() {
        let black = DirectionalTarget { x: Vec3::ZERO, y: Vec3::ZERO };
        let (empty, selected) = ReservoirBuilder::new().finalize(&black, Vec3::ONE);
        assert_eq!(empty.sample(), LightSample::None);
        assert_eq!(empty.m, 0);
        assert_eq!(empty.w, 0.0);
        assert_eq!(selected.contribution, Vec3::ZERO);
        let builder = two_candidates(&black, 0.0);
        let (reservoir, selected) = builder.finalize(&black, Vec3::ONE);
        assert_eq!(reservoir.m, 2);
        assert_eq!(reservoir.w, 0.0);
        assert_eq!(reservoir.sample(), LightSample::None);
        assert_eq!(selected.contribution * reservoir.w, Vec3::ZERO);
        let shifted = Reservoir::EMPTY.shift_environment(&black, Vec3::ONE);
        assert_eq!(shifted.w, 0.0);
        assert_eq!(shifted.m, 0);
    }

    #[test]
    fn environment_identity_shift_uses_destination_target() {
        let source_target = DirectionalTarget { x: Vec3::ONE, y: Vec3::ONE };
        let (source, _) = two_candidates(&source_target, 0.9).finalize(&source_target, Vec3::ONE);
        let destination = DirectionalTarget { x: Vec3::new(2.0, 3.0, 4.0), y: Vec3::ONE };
        let shifted = source.shift_environment(&destination, Vec3::ONE);
        assert_eq!(shifted.sample, source.sample());
        assert_eq!(shifted.m, source.m);
        assert_close(shifted.w, 9.0 * source.w * source.m as f32);
        let mut builder = ReservoirBuilder::new();
        builder.merge(shifted, 0.0);
        let (result, selected) = builder.finalize(&destination, Vec3::ONE);
        assert_close(result.w, source.w);
        assert_rgb_close(selected.contribution * result.w, destination.x * source.w);
    }

    #[test]
    fn destination_without_support_preserves_count_with_zero_mass() {
        let source_target = DirectionalTarget { x: Vec3::ONE, y: Vec3::ONE };
        let (source, _) = two_candidates(&source_target, 0.9).finalize(&source_target, Vec3::ONE);
        let destination = DirectionalTarget { x: Vec3::ZERO, y: Vec3::ONE };
        let shifted = source.shift_environment(&destination, Vec3::ONE);
        assert_eq!(shifted.w, 0.0);
        assert_eq!(shifted.m, 2);
        let mut builder = ReservoirBuilder::new();
        builder.merge(shifted, 0.0);
        let (result, selected) = builder.finalize(&destination, Vec3::ONE);
        assert_eq!(result.m, 2);
        assert_eq!(result.w, 0.0);
        assert_eq!(selected.contribution * result.w, Vec3::ZERO);
        let y = LightSample::Environment(Vec3::Y);
        builder.update(y, destination.evaluate(y, Vec3::ONE).candidate_weight(0.5), 0.0);
        let (result, selected) = builder.finalize(&destination, Vec3::ONE);
        assert_eq!(result.m, 3);
        assert_close(result.w, 2.0 / 3.0);
        assert_rgb_close(selected.contribution * result.w, Vec3::splat(2.0 / 3.0));
    }

    #[test]
    fn merge_uses_shifted_mass_and_represented_count() {
        let target = DirectionalTarget { x: Vec3::ONE, y: Vec3::splat(2.0) };
        let (source, _) = two_candidates(&target, 0.9).finalize(&target, Vec3::ONE);
        let shifted = source.shift_environment(&target, Vec3::ONE);
        let mut builder = ReservoirBuilder::new();
        builder.merge(shifted, 0.0);
        let y = LightSample::Environment(Vec3::Y);
        builder.update(y, target.evaluate(y, Vec3::ONE).candidate_weight(0.5), 0.0);
        assert_eq!(builder.sample, y);
        assert_eq!(builder.m, 3);
        assert_close(builder.w_total, 36.0);
        let (result, selected) = builder.finalize(&target, Vec3::ONE);
        assert_close(result.w, 2.0);
        assert_rgb_close(selected.contribution * result.w, Vec3::splat(4.0));
    }

    #[test]
    fn conditional_weighted_selection_matches_candidate_mc() {
        let target = DirectionalTarget {
            x: Vec3::new(1.0, 2.0, 0.0),
            y: Vec3::new(0.0, 4.0, 1.0),
        };
        let mut expectation = Vec3::ZERO;
        let mut visible_expectation = Vec3::ZERO;
        for interval in 0..22 {
            let coin = (interval as f32 + 0.5) / 22.0;
            let (reservoir, selected) = two_candidates(&target, coin).finalize(&target, Vec3::ONE);
            let radiance = selected.contribution * reservoir.w;
            expectation += radiance / 22.0;
            if reservoir.sample() == LightSample::Environment(Vec3::Y) {
                visible_expectation += radiance / 22.0;
            }
        }
        let candidate_mc = (target.x / 0.25 + target.y / 0.5) / 2.0;
        assert_rgb_close(expectation, candidate_mc);
        assert_rgb_close(visible_expectation, target.y / 0.5 / 2.0);
    }
}
