use spirv_std::glam::Vec3;

const MAX_CANDIDATES: u32 = 20;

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

    /// Finalizes initial RIS using the selected sample's target evaluation.
    pub fn finalize(&self, selected: TargetEvaluation) -> Reservoir {
        self.finalize_with_normalization(selected, self.m as f32)
    }

    /// Finalizes MIS mass without a second division by candidate count.
    pub fn finalize_mis(&self, selected: TargetEvaluation) -> Reservoir {
        self.finalize_with_normalization(selected, 1.0)
    }

    fn finalize_with_normalization(&self, selected: TargetEvaluation, normalization: f32) -> Reservoir {
        let p_hat = selected.p_hat();
        let w = if self.m > 0 && p_hat > 0.0 {
            self.w_total / (normalization * p_hat)
        } else {
            0.0
        };
        let mut reservoir = Reservoir::from_sample(self.sample, w, self.m);
        reservoir.p_hat = p_hat;
        reservoir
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
    /// Selected target density. Refresh at the destination before pairwise reuse.
    pub p_hat: f32,
}

const _: [(); 32] = [(); core::mem::size_of::<Reservoir>()];

impl Reservoir {
    pub const EMPTY: Self = Self {
        direction: [0.0; 3],
        w: 0.0,
        m: 0,
        sample_kind: 0,
        proposal_normal: 0,
        p_hat: 0.0,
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
            p_hat: 0.0,
        }
    }

    /// Records the axis-aligned hemisphere used to generate candidates.
    pub fn set_proposal_normal(&mut self, normal: Vec3) {
        self.proposal_normal = encode_proposal_normal(normal);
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

    pub fn cap_m(&mut self) {
        self.m = u32::min(MAX_CANDIDATES, self.m);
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

/// Cosine PDF without its common 1/pi factor, which cancels in the balance ratio.
fn proposal_cosine(normal: u32, sample: LightSample) -> f32 {
    if let LightSample::Environment(direction) = sample {
        let cosine = match normal {
            1 => direction.x,
            2 => -direction.x,
            3 => direction.y,
            4 => -direction.y,
            5 => direction.z,
            6 => -direction.z,
            _ => 0.0,
        };
        cosine.max(0.0)
    } else {
        0.0
    }
}

fn pairwise_balance(normal: u32, other_normal: u32, sample: LightSample, m: u32, other_m: u32) -> f32 {
    let own = m as f32 * proposal_cosine(normal, sample);
    let total = own + other_m as f32 * proposal_cosine(other_normal, sample);
    if total > 0.0 { own / total } else { 0.0 }
}

#[derive(Clone, Copy)]
pub struct ShiftedReservoir {
    pub sample: LightSample,
    pub w: f32,
    pub m: u32,
}

/// Canonical MIS mass, or the original estimate when neighbor support is unknown.
/// Both reservoirs' cached p_hat values must describe the same destination.
pub fn pairwise_canonical(canonical: Reservoir, neighbor: Reservoir) -> ShiftedReservoir {
    let balance = if pairwise_available(&canonical, &neighbor) {
        pairwise_balance(
            canonical.proposal_normal, neighbor.proposal_normal,
            canonical.sample(), canonical.m, neighbor.m,
        )
    } else {
        1.0
    };
    ShiftedReservoir {
        sample: canonical.sample(),
        w: balance * canonical.w * canonical.p_hat,
        m: canonical.m,
    }
}

/// Neighbor MIS mass. Missing support contributes neither mass nor count.
/// The neighbor's cached p_hat must be refreshed at the canonical destination.
pub fn pairwise_neighbor(neighbor: Reservoir, canonical: Reservoir) -> ShiftedReservoir {
    if !pairwise_available(&canonical, &neighbor) {
        return ShiftedReservoir { sample: LightSample::None, w: 0.0, m: 0 };
    }
    let balance = pairwise_balance(
        neighbor.proposal_normal, canonical.proposal_normal,
        neighbor.sample(), neighbor.m, canonical.m,
    );
    ShiftedReservoir {
        sample: neighbor.sample(),
        w: balance * neighbor.w * neighbor.p_hat,
        m: neighbor.m,
    }
}

fn pairwise_available(canonical: &Reservoir, neighbor: &Reservoir) -> bool {
    canonical.m > 0 && neighbor.m > 0
        && canonical.proposal_normal != 0 && neighbor.proposal_normal != 0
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

    struct CosineTarget(Vec3);

    impl TargetEvaluator for CosineTarget {
        fn evaluate(&self, sample: LightSample, incoming: Vec3) -> TargetEvaluation {
            let contribution = match sample {
                LightSample::Environment(direction) => incoming * self.0.dot(direction).max(0.0),
                LightSample::None => Vec3::ZERO,
            };
            TargetEvaluation { contribution }
        }
    }

    fn tagged(sample: LightSample, w: f32, m: u32, normal: Vec3) -> Reservoir {
        let mut reservoir = Reservoir::from_sample(sample, w, m);
        reservoir.set_proposal_normal(normal);
        reservoir
    }

    fn resample_pairwise(
        fresh: &Reservoir,
        history: &Reservoir,
        target: &impl TargetEvaluator,
        incoming: Vec3,
        history_incoming: Vec3,
        coin: f32,
    ) -> Reservoir {
        let mut canonical = *fresh;
        canonical.p_hat = target.evaluate(canonical.sample(), incoming).p_hat();
        let mut previous = *history;
        previous.p_hat = target.evaluate(previous.sample(), history_incoming).p_hat();
        let mut builder = ReservoirBuilder::new();
        builder.merge(pairwise_canonical(canonical, previous), 0.5);
        builder.merge(pairwise_neighbor(previous, canonical), coin);
        let selected_incoming = if builder.sample == fresh.sample() { incoming } else { history_incoming };
        let mut result = builder.finalize_mis(target.evaluate(builder.sample, selected_incoming));
        result.proposal_normal = canonical.proposal_normal;
        result
    }

    #[test]
    fn pairwise_identical_support_uses_counts_without_double_normalization() {
        let sample = LightSample::Environment(Vec3::X);
        let target = CosineTarget(Vec3::X);
        let selected = target.evaluate(sample, Vec3::ONE);
        let mut initial = ReservoirBuilder::new();
        initial.update(sample, selected.candidate_weight(0.5), 0.0);
        let mut canonical = initial.finalize(selected);
        canonical.set_proposal_normal(Vec3::X);

        let old_selected = target.evaluate(sample, Vec3::splat(10.0));
        let mut old = ReservoirBuilder::new();
        for _ in 0..3 {
            old.update(sample, old_selected.candidate_weight(0.25), 0.0);
        }
        let mut previous = old.finalize(old_selected);
        previous.set_proposal_normal(Vec3::X);
        previous.p_hat = selected.p_hat();

        let mut builder = ReservoirBuilder::new();
        builder.merge(pairwise_canonical(canonical, previous), 0.5);
        builder.merge(pairwise_neighbor(previous, canonical), 0.5);
        let result = builder.finalize_mis(target.evaluate(builder.sample, Vec3::ONE));
        assert_close(result.w, 3.5);
        assert_eq!(result.m, 4);
    }

    #[test]
    fn pairwise_disjoint_hemispheres_do_not_dilute_fresh_estimate() {
        for normal in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let fresh = tagged(LightSample::Environment(normal), 2.0, 1, normal);
            let history = tagged(LightSample::Environment(-normal), 10.0, 99, -normal);
            let result = resample_pairwise(
                &fresh, &history, &CosineTarget(normal), Vec3::ONE, Vec3::splat(100.0), 0.0,
            );
            assert_eq!(result.sample(), fresh.sample());
            assert_close(result.w, 2.0);
            assert_eq!(result.m, 100);
        }
    }

    #[test]
    fn pairwise_overlap_and_exclusive_support_preserve_expected_rgb() {
        // Discrete quadrature: X and the diagonal are equally likely at the
        // current source; Y and the diagonal are equally likely at history.
        // Source targets are constant on their two nodes, so RIS has W=2 for
        // any M. Current M=1 and history M=3 make overlap balances 1/4 and 3/4.
        let diagonal = (Vec3::X + Vec3::Y).normalize();
        let current_samples = [
            (LightSample::Environment(Vec3::X), Vec3::new(3.0, 0.0, 0.0)),
            (LightSample::Environment(diagonal), Vec3::new(0.0, 3.0 / diagonal.x, 0.0)),
        ];
        let history_samples = [
            (LightSample::Environment(Vec3::Y), Vec3::new(0.0, 0.0, 3.0)),
            current_samples[1],
        ];
        let target = CosineTarget(Vec3::X);
        let mut expectation = Vec3::ZERO;
        for (sample, incoming) in current_samples {
            let fresh = tagged(sample, 2.0, 1, Vec3::X);
            for (history_sample, history_incoming) in history_samples {
                let history = tagged(history_sample, 2.0, 3, Vec3::Y);
                // All selection probabilities here are multiples of 1/28.
                for i in 0..28 {
                    let result = resample_pairwise(
                        &fresh, &history, &target, incoming, history_incoming, (i as f32 + 0.5) / 28.0,
                    );
                    let selected_incoming = if result.sample() == sample {
                        incoming
                    } else {
                        history_incoming
                    };
                    expectation += target.evaluate(result.sample(), selected_incoming).contribution
                        * result.w / 112.0;
                }
            }
        }
        assert_rgb_close(expectation, Vec3::new(3.0, 3.0, 0.0));
    }

    #[test]
    fn pairwise_black_fresh_sample_can_select_illuminated_history() {
        let fresh = tagged(LightSample::None, 0.0, 1, Vec3::X);
        let history = tagged(LightSample::Environment(Vec3::X), 2.0, 3, Vec3::X);
        let result = resample_pairwise(
            &fresh, &history, &CosineTarget(Vec3::X), Vec3::ZERO, Vec3::new(10.0, 2.0, 1.0), 0.75,
        );
        assert_eq!(result.sample(), history.sample());
        assert_close(result.w, 1.5);
        assert_eq!(result.m, 4);
    }

    #[test]
    fn pairwise_zero_weight_history_still_participates_in_balance() {
        let fresh = tagged(LightSample::Environment(Vec3::X), 2.0, 1, Vec3::X);
        let history = tagged(LightSample::None, 0.0, 3, Vec3::X);
        let result = resample_pairwise(
            &fresh, &history, &CosineTarget(Vec3::X), Vec3::ONE, Vec3::ZERO, 0.0,
        );
        assert_eq!(result.sample(), fresh.sample());
        assert_close(result.w, 0.5);
        assert_eq!(result.m, 4);
    }

    #[test]
    fn pairwise_missing_history_support_preserves_fresh_estimate() {
        let fresh = tagged(LightSample::Environment(Vec3::X), 2.0, 1, Vec3::X);
        for history in [
            Reservoir::EMPTY,
            Reservoir::from_sample(LightSample::Environment(Vec3::Y), 10.0, 99),
        ] {
            let result = resample_pairwise(
                &fresh, &history, &CosineTarget(Vec3::X), Vec3::ONE, Vec3::ONE, 0.0,
            );
            assert_eq!(result.sample(), fresh.sample());
            assert_close(result.w, 2.0);
            assert_eq!(result.m, fresh.m);
        }
    }


    #[test]
    fn normalization_uses_selected_target_and_candidate_count() {
        let target = DirectionalTarget {
            x: Vec3::new(1.0, 2.0, 0.0),
            y: Vec3::new(0.0, 4.0, 0.0),
        };
        let builder = two_candidates(&target, 0.9);
        let selected = target.evaluate(builder.sample, Vec3::ONE);
        let reservoir = builder.finalize(selected);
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
        let selected = target.evaluate(builder.sample, Vec3::ONE);
        let reservoir = builder.finalize(selected);
        assert_eq!(reservoir.m, 4);
        assert_close(reservoir.w, 0.5);
        assert_rgb_close(selected.contribution * reservoir.w, Vec3::splat(0.5));
    }

    #[test]
    fn empty_and_zero_target_reservoirs_remain_finite() {
        let black = DirectionalTarget { x: Vec3::ZERO, y: Vec3::ZERO };
        let selected = TargetEvaluation::ZERO;
        let empty = ReservoirBuilder::new().finalize(selected);
        assert_eq!(empty.sample(), LightSample::None);
        assert_eq!(empty.m, 0);
        assert_eq!(empty.w, 0.0);
        let builder = two_candidates(&black, 0.0);
        let selected = black.evaluate(builder.sample, Vec3::ONE);
        let reservoir = builder.finalize(selected);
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
        let source_builder = two_candidates(&source_target, 0.9);
        let source = source_builder.finalize(source_target.evaluate(source_builder.sample, Vec3::ONE));
        let destination = DirectionalTarget { x: Vec3::new(2.0, 3.0, 4.0), y: Vec3::ONE };
        let shifted = source.shift_environment(&destination, Vec3::ONE);
        assert_eq!(shifted.sample, source.sample());
        assert_eq!(shifted.m, source.m);
        assert_close(shifted.w, 9.0 * source.w * source.m as f32);
        let mut builder = ReservoirBuilder::new();
        builder.merge(shifted, 0.0);
        let selected = destination.evaluate(builder.sample, Vec3::ONE);
        let result = builder.finalize(selected);
        assert_close(result.w, source.w);
        assert_rgb_close(selected.contribution * result.w, destination.x * source.w);
    }

    #[test]
    fn destination_without_support_preserves_count_with_zero_mass() {
        let source_target = DirectionalTarget { x: Vec3::ONE, y: Vec3::ONE };
        let source_builder = two_candidates(&source_target, 0.9);
        let source = source_builder.finalize(source_target.evaluate(source_builder.sample, Vec3::ONE));
        let destination = DirectionalTarget { x: Vec3::ZERO, y: Vec3::ONE };
        let shifted = source.shift_environment(&destination, Vec3::ONE);
        assert_eq!(shifted.w, 0.0);
        assert_eq!(shifted.m, 2);
        let mut builder = ReservoirBuilder::new();
        builder.merge(shifted, 0.0);
        let selected = destination.evaluate(builder.sample, Vec3::ONE);
        let result = builder.finalize(selected);
        assert_eq!(result.m, 2);
        assert_eq!(result.w, 0.0);
        assert_eq!(selected.contribution * result.w, Vec3::ZERO);
        let y = LightSample::Environment(Vec3::Y);
        builder.update(y, destination.evaluate(y, Vec3::ONE).candidate_weight(0.5), 0.0);
        let selected = destination.evaluate(builder.sample, Vec3::ONE);
        let result = builder.finalize(selected);
        assert_eq!(result.m, 3);
        assert_close(result.w, 2.0 / 3.0);
        assert_rgb_close(selected.contribution * result.w, Vec3::splat(2.0 / 3.0));
    }

    #[test]
    fn merge_uses_shifted_mass_and_represented_count() {
        let target = DirectionalTarget { x: Vec3::ONE, y: Vec3::splat(2.0) };
        let source_builder = two_candidates(&target, 0.9);
        let source = source_builder.finalize(target.evaluate(source_builder.sample, Vec3::ONE));
        let shifted = source.shift_environment(&target, Vec3::ONE);
        let mut builder = ReservoirBuilder::new();
        builder.merge(shifted, 0.0);
        let y = LightSample::Environment(Vec3::Y);
        builder.update(y, target.evaluate(y, Vec3::ONE).candidate_weight(0.5), 0.0);
        assert_eq!(builder.sample, y);
        assert_eq!(builder.m, 3);
        assert_close(builder.w_total, 36.0);
        let selected = target.evaluate(builder.sample, Vec3::ONE);
        let result = builder.finalize(selected);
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
            let builder = two_candidates(&target, coin);
            let selected = target.evaluate(builder.sample, Vec3::ONE);
            let reservoir = builder.finalize(selected);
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
