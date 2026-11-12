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

    /// Returns whether this incoming candidate was selected, even for an unchanged sample.
    pub fn update(&mut self, sample: LightSample, w: f32, thres: f32) -> bool {
        self.merge(ShiftedReservoir { sample, w, m: 1 }, thres)
    }

    /// Returns whether the incoming positive mass replaced the selected candidate.
    pub fn merge(&mut self, shifted: ShiftedReservoir, thres: f32) -> bool {
        let mut selected = false;
        if shifted.m > 0 && shifted.w > 0.0 {
            if thres * (self.w_total + shifted.w) < shifted.w {
                self.sample = shifted.sample;
                selected = true;
            }
            self.w_total += shifted.w;
        }
        self.m += shifted.m;
        selected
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
    /// Selected target density at this reservoir's source shading point.
    pub p_hat: f32,
}

const _: [(); 28] = [(); core::mem::size_of::<Reservoir>()];

impl Reservoir {
    pub const EMPTY: Self = Self {
        direction: [0.0; 3],
        w: 0.0,
        m: 0,
        sample_kind: 0,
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
            p_hat: 0.0,
        }
    }

    pub fn sample(&self) -> LightSample {
        match self.sample_kind {
            1 => LightSample::Environment(Vec3::from_array(self.direction)),
            _ => LightSample::None,
        }
    }

    pub fn cap_m(&mut self) {
        self.m = u32::min(MAX_CANDIDATES, self.m);
    }
}

#[derive(Clone, Copy)]
pub struct ShiftedReservoir {
    pub sample: LightSample,
    pub w: f32,
    pub m: u32,
}

/// Defensive pairwise MIS mass for the canonical sample, merged exactly once.
pub fn pairwise_canonical(
    canonical: Reservoir,
    total_neighbor_m: u32,
    correction_sum: f32,
) -> ShiftedReservoir {
    let canonical_m = canonical.m as f32;
    let total_m = canonical_m + total_neighbor_m as f32;
    let defensive_weight = if total_m > 0.0 {
        canonical_m / total_m
    } else {
        0.0
    };
    ShiftedReservoir {
        sample: canonical.sample(),
        w: (defensive_weight + correction_sum) * canonical.w * canonical.p_hat,
        m: canonical.m,
    }
}

/// Neighbor mass and its canonical correction, evaluated at both source surfaces.
///
/// Cached `p_hat` values remain source-local. Cross targets evaluate the neighbor
/// sample at the canonical surface and the canonical sample at the neighbor
/// surface, respectively. Zero-mass and empty-selected sources still retain M.
pub fn pairwise_neighbor(
    neighbor: Reservoir,
    canonical: Reservoir,
    canonical_target_at_neighbor: f32,
    neighbor_target_at_canonical: f32,
    total_neighbor_m: u32,
) -> (ShiftedReservoir, f32) {
    let canonical_m = canonical.m as f32;
    let neighbor_m = neighbor.m as f32;
    let all_neighbor_m = total_neighbor_m as f32;
    let total_m = canonical_m + all_neighbor_m;
    let neighbor_denominator =
        all_neighbor_m * neighbor.p_hat + canonical_m * canonical_target_at_neighbor;
    let canonical_denominator =
        all_neighbor_m * neighbor_target_at_canonical + canonical_m * canonical.p_hat;
    let alpha = if total_m > 0.0 && neighbor_denominator > 0.0 {
        (all_neighbor_m / total_m) * (neighbor_m * neighbor.p_hat / neighbor_denominator)
    } else {
        0.0
    };
    let correction = if total_m > 0.0 && canonical_denominator > 0.0 {
        (neighbor_m / total_m) * (canonical_m * canonical.p_hat / canonical_denominator)
    } else {
        0.0
    };
    (
        ShiftedReservoir {
            sample: neighbor.sample(),
            w: alpha * neighbor.w * canonical_target_at_neighbor,
            m: neighbor.m,
        },
        correction,
    )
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

    fn source(sample: LightSample, w: f32, m: u32, p_hat: f32) -> Reservoir {
        let mut reservoir = Reservoir::from_sample(sample, w, m);
        reservoir.p_hat = p_hat;
        reservoir
    }

    #[test]
    fn cached_ris_target_tracks_retention_replacement_and_same_direction_selection() {
        let x = LightSample::Environment(Vec3::X);
        let y = LightSample::Environment(Vec3::Y);
        let red_green = Vec3::new(1.0, 2.0, 0.0);
        let green = Vec3::new(0.0, 4.0, 0.0);
        let blue = Vec3::new(0.0, 0.0, 8.0);
        let mut builder = ReservoirBuilder::new();
        let mut selected = TargetEvaluation::ZERO;
        // A rejected positive candidate must not change the cache, a zero-weight
        // candidate must still count, and selecting the same direction must
        // refresh its evaluation rather than comparing sample identities.
        for (index, (sample, contribution, pdf, coin, expected_sample, expected_rgb, total)) in [
            (x, red_green, 0.0, 0.0, LightSample::None, Vec3::ZERO, 0.0),
            (x, red_green, 0.25, 0.0, x, red_green, 12.0),
            (y, green, 0.5, 0.9, x, red_green, 20.0),
            (y, green, 0.0, 0.0, x, red_green, 20.0),
            (y, green, 0.5, 0.0, y, green, 28.0),
            (y, blue, 0.5, 0.0, y, blue, 44.0),
        ].into_iter().enumerate() {
            let evaluation = TargetEvaluation { contribution };
            if builder.update(sample, evaluation.candidate_weight(pdf), coin) {
                selected = evaluation;
            }
            let result = builder.finalize(selected);
            let m = (index + 1) as u32;
            let p_hat = expected_rgb.element_sum();
            let expected_w = if p_hat > 0.0 { total / (m as f32 * p_hat) } else { 0.0 };
            assert_eq!(result.sample(), expected_sample);
            assert_eq!(result.m, m);
            assert_close(builder.w_total, total);
            assert_close(result.p_hat, p_hat);
            assert_close(result.w, expected_w);
            assert_rgb_close(selected.contribution, expected_rgb);
            assert_rgb_close(selected.contribution * result.w, expected_rgb * expected_w);
        }
    }

    #[test]
    fn cached_pairwise_target_normalizes_both_selection_branches_after_zero_mass_merges() {
        let target = DirectionalTarget {
            x: Vec3::new(2.0, 1.0, 0.0),
            y: Vec3::new(0.0, 2.0, 5.0),
        };
        let neighbor_target = DirectionalTarget {
            x: Vec3::new(0.0, 0.0, 11.0),
            y: Vec3::new(1.0, 4.0, 0.0),
        };
        let canonical = source(LightSample::Environment(Vec3::X), 2.0, 2, 3.0);
        let neighbor = source(LightSample::Environment(Vec3::Y), 4.0, 3, 5.0);
        let neighbor_evaluation = target.evaluate(neighbor.sample(), Vec3::ONE);
        let (neighbor_mass, correction) = pairwise_neighbor(
            neighbor, canonical, neighbor_evaluation.p_hat(),
            neighbor_target.evaluate(canonical.sample(), Vec3::ONE).p_hat(), neighbor.m,
        );
        let canonical_mass = pairwise_canonical(canonical, neighbor.m, correction);
        let expected_total = 252.0 / 29.0 + 192.0 / 65.0;
        for (coin, expected_sample, expected_rgb) in [
            (0.0, canonical.sample(), target.x),
            (1.0, neighbor.sample(), target.y),
        ] {
            let mut builder = ReservoirBuilder::new();
            let mut selected = TargetEvaluation::ZERO;
            if builder.merge(neighbor_mass, 0.0) {
                selected = neighbor_evaluation;
            }
            if builder.merge(canonical_mass, coin) {
                selected = target.evaluate(canonical.sample(), Vec3::ONE);
            }
            // Neither zero mass with nonzero confidence nor positive weight
            // with zero confidence can replace the selected evaluation.
            for ignored in [
                ShiftedReservoir { sample: canonical.sample(), w: 0.0, m: 6 },
                ShiftedReservoir { sample: canonical.sample(), w: 999.0, m: 0 },
            ] {
                if builder.merge(ignored, 0.0) {
                    selected = TargetEvaluation { contribution: Vec3::splat(999.0) };
                }
            }
            let result = builder.finalize_mis(selected);
            let expected_w = expected_total / expected_rgb.element_sum();
            assert_eq!(result.sample(), expected_sample);
            assert_eq!(result.m, 11);
            assert_close(builder.w_total, expected_total);
            assert_close(result.p_hat, expected_rgb.element_sum());
            assert_close(result.w, expected_w);
            assert_rgb_close(selected.contribution, target.evaluate(result.sample(), Vec3::ONE).contribution);
            assert_rgb_close(selected.contribution * result.w, expected_rgb * expected_w);
            assert_close(result.w * result.p_hat, expected_total);
        }
    }

    #[test]
    fn pairwise_matches_target_based_equations() {
        let canonical = source(LightSample::Environment(Vec3::X), 4.0, 2, 3.0);
        let neighbor = source(LightSample::Environment(Vec3::Y), 5.0, 3, 7.0);
        let (shifted, correction) = pairwise_neighbor(neighbor, canonical, 11.0, 13.0, 8);
        assert_close(shifted.w, 154.0 / 13.0);
        assert_close(correction, 9.0 / 550.0);
        assert_eq!(shifted.m, 3);
        assert_eq!(shifted.sample, neighbor.sample());
        let canonical_mass = pairwise_canonical(canonical, 8, correction);
        assert_close(canonical_mass.w, 714.0 / 275.0);
        assert_eq!(canonical_mass.m, 2);
    }

    #[test]
    fn pairwise_coefficients_partition_unity_for_asymmetric_source_targets() {
        let sample = LightSample::Environment(Vec3::X);
        for canonical_target in [0.125, 3.0, 91.0] {
            for neighbor_targets in [[0.25, 17.0], [39.0, 0.0625], [3.0, 3.0]] {
                let canonical = source(sample, 2.0, 2, canonical_target);
                let mut correction_sum = 0.0;
                let mut neighbor_alpha_sum = 0.0;
                for (m, target) in [(3, neighbor_targets[0]), (5, neighbor_targets[1])] {
                    let neighbor = source(sample, 4.0, m, target);
                    let (mass, correction) =
                        pairwise_neighbor(neighbor, canonical, canonical_target, target, 8);
                    neighbor_alpha_sum += mass.w / (neighbor.w * canonical_target);
                    correction_sum += correction;
                }
                let mass = pairwise_canonical(canonical, 8, correction_sum);
                let canonical_alpha = mass.w / (canonical.w * canonical_target);
                assert_close(canonical_alpha + neighbor_alpha_sum, 1.0);
            }
        }
    }

    #[test]
    fn cross_target_zero_support_preserves_canonical_mass_and_neighbor_count() {
        let canonical = source(LightSample::Environment(Vec3::X), 2.0, 2, 3.0);
        let neighbor = source(LightSample::Environment(Vec3::Y), 4.0, 3, 5.0);
        let (mass, correction) = pairwise_neighbor(neighbor, canonical, 0.0, 0.0, 3);
        assert_eq!(mass.w, 0.0);
        assert_eq!(mass.m, 3);
        assert_close(correction, 3.0 / 5.0);
        let mut builder = ReservoirBuilder::new();
        builder.merge(mass, 0.0);
        builder.merge(pairwise_canonical(canonical, 3, correction), 0.0);
        let result = builder.finalize_mis(TargetEvaluation { contribution: Vec3::X * 3.0 });
        assert_eq!(result.sample(), canonical.sample());
        assert_eq!(result.m, 5);
        assert_close(result.w, canonical.w);

        // Both zero denominators contribute zero without discarding their M.
        let empty_selected = source(LightSample::None, 0.0, 4, 0.0);
        let (mass, correction) =
            pairwise_neighbor(empty_selected, Reservoir::EMPTY, 0.0, 0.0, 4);
        assert_eq!(mass.w, 0.0);
        assert_eq!(mass.m, 4);
        assert_eq!(correction, 0.0);
    }

    #[test]
    fn canonical_only_and_empty_inputs_remain_finite() {
        let canonical = source(LightSample::Environment(Vec3::X), 2.0, 7, 3.0);
        let (empty_mass, correction) =
            pairwise_neighbor(Reservoir::EMPTY, canonical, 0.0, 0.0, 0);
        let mut builder = ReservoirBuilder::new();
        builder.merge(empty_mass, 0.0);
        builder.merge(pairwise_canonical(canonical, 0, correction), 0.0);
        let result = builder.finalize_mis(TargetEvaluation { contribution: Vec3::ONE });
        assert_eq!(result.m, 7);
        assert_close(result.w, canonical.w);
        let (empty_mass, correction) =
            pairwise_neighbor(Reservoir::EMPTY, Reservoir::EMPTY, 0.0, 0.0, 0);
        assert_eq!(empty_mass.w, 0.0);
        assert_eq!(correction, 0.0);
        let canonical_mass = pairwise_canonical(Reservoir::EMPTY, 0, correction);
        assert_eq!(canonical_mass.w, 0.0);
        assert_eq!(canonical_mass.m, 0);
    }

    #[test]
    fn confidence_asymmetry_keeps_defensive_canonical_fraction() {
        let sample = LightSample::Environment(Vec3::X);
        for (canonical_m, neighbor_m, expected_w) in [(1, 3, 25.0 / 8.0), (3, 1, 17.0 / 8.0)] {
            let canonical = source(sample, 2.0, canonical_m, 3.0);
            let neighbor = source(sample, 4.0, neighbor_m, 3.0);
            let (mass, correction) =
                pairwise_neighbor(neighbor, canonical, 3.0, 3.0, neighbor_m);
            let mut builder = ReservoirBuilder::new();
            builder.merge(mass, 0.5);
            builder.merge(pairwise_canonical(canonical, neighbor_m, correction), 0.5);
            let result = builder.finalize_mis(TargetEvaluation { contribution: Vec3::ONE });
            assert_close(result.w, expected_w);
            assert_eq!(result.m, canonical_m + neighbor_m);
            assert_close(result.w * result.p_hat, builder.w_total);
        }
    }

    #[test]
    fn bright_neighbor_rescues_empty_selected_canonical() {
        let canonical = source(LightSample::None, 0.0, 1, 0.0);
        let neighbor = source(LightSample::Environment(Vec3::X), 2.0, 3, 13.0);
        let (mass, correction) = pairwise_neighbor(neighbor, canonical, 13.0, 0.0, 3);
        let mut builder = ReservoirBuilder::new();
        builder.merge(mass, 0.5);
        builder.merge(pairwise_canonical(canonical, 3, correction), 0.5);
        let selected = TargetEvaluation { contribution: Vec3::new(10.0, 2.0, 1.0) };
        let result = builder.finalize_mis(selected);
        assert_eq!(result.sample(), neighbor.sample());
        assert_eq!(result.m, 4);
        assert_close(result.w, 9.0 / 8.0);
    }

    #[test]
    fn zero_weight_neighbors_keep_counts_and_canonical_correction() {
        let canonical = source(LightSample::Environment(Vec3::X), 2.0, 1, 3.0);
        for neighbor in [
            source(LightSample::None, 0.0, 3, 0.0),
            source(LightSample::Environment(Vec3::Y), 0.0, 3, 5.0),
        ] {
            let cross_target = if neighbor.sample() == LightSample::None { 0.0 } else { 7.0 };
            let (mass, correction) =
                pairwise_neighbor(neighbor, canonical, cross_target, 3.0, 3);
            assert_eq!(mass.m, 3);
            assert_eq!(mass.w, 0.0);
            assert_eq!(mass.sample, neighbor.sample());
            assert_close(correction, 3.0 / 16.0);
            let mut builder = ReservoirBuilder::new();
            builder.merge(mass, 0.0);
            builder.merge(pairwise_canonical(canonical, 3, correction), 0.0);
            let result = builder.finalize_mis(TargetEvaluation { contribution: Vec3::ONE });
            assert_eq!(result.m, 4);
            assert_close(result.w, 7.0 / 8.0);
        }
    }

    #[test]
    fn multiple_neighbors_merge_canonical_once_without_exposure_scaling() {
        let sample = LightSample::Environment(Vec3::X);
        let canonical = source(sample, 2.0, 2, 3.0);
        for neighbor_counts in [&[3_u32][..], &[3, 5][..], &[1, 3, 5][..]] {
            let total_neighbor_m = neighbor_counts.iter().copied().sum();
            let mut correction_sum = 0.0;
            let mut builder = ReservoirBuilder::new();
            for &m in neighbor_counts {
                let neighbor = source(sample, 2.0, m, 3.0);
                let (mass, correction) =
                    pairwise_neighbor(neighbor, canonical, 3.0, 3.0, total_neighbor_m);
                builder.merge(mass, 0.5);
                correction_sum += correction;
            }
            builder.merge(pairwise_canonical(canonical, total_neighbor_m, correction_sum), 0.5);
            let result = builder.finalize_mis(TargetEvaluation { contribution: Vec3::ONE });
            assert_eq!(result.m, canonical.m + total_neighbor_m);
            assert_close(builder.w_total, 6.0);
            assert_close(result.w, 2.0);
        }
    }

    // Enumerate actual uniform proposal draws and each weighted reservoir
    // selection branch, rather than assuming ideal target-distributed samples.
    fn source_outcomes(target: &DirectionalTarget, m: u32) -> std::vec::Vec<(Reservoir, f32)> {
        let mut states = std::vec![(ReservoirBuilder::new(), 1.0)];
        for _ in 0..m {
            let mut next = std::vec::Vec::new();
            for (builder, probability) in states {
                for sample in [LightSample::Environment(Vec3::X), LightSample::Environment(Vec3::Y)] {
                    let weight = target.evaluate(sample, Vec3::ONE).candidate_weight(0.5);
                    let total = builder.w_total + weight;
                    let select_probability = if total > 0.0 { weight / total } else { 0.0 };
                    for (coin, branch_probability) in [(0.0, select_probability), (1.0, 1.0 - select_probability)] {
                        if branch_probability > 0.0 {
                            let mut branch = builder;
                            branch.update(sample, weight, coin);
                            next.push((branch, probability * 0.5 * branch_probability));
                        }
                    }
                }
            }
            states = next;
        }
        states.into_iter().map(|(builder, probability)| {
            (builder.finalize(target.evaluate(builder.sample, Vec3::ONE)), probability)
        }).collect()
    }

    #[test]
    fn finite_domain_source_ris_and_pairwise_selection_preserve_expected_rgb() {
        let canonical_target = DirectionalTarget {
            x: Vec3::new(2.0, 1.0, 0.0),
            y: Vec3::new(0.0, 0.0, 1.0),
        };
        let neighbor_target = DirectionalTarget {
            x: Vec3::new(0.0, 1.0, 0.0),
            y: Vec3::new(0.0, 2.0, 3.0),
        };
        let mut expectation = Vec3::ZERO;
        let mut visible_expectation = Vec3::ZERO;
        let mut probability_sum = 0.0;
        for (canonical, canonical_probability) in source_outcomes(&canonical_target, 2) {
            for (neighbor, neighbor_probability) in source_outcomes(&neighbor_target, 3) {
                let (neighbor_mass, correction) = pairwise_neighbor(
                    neighbor,
                    canonical,
                    canonical_target.evaluate(neighbor.sample(), Vec3::ONE).p_hat(),
                    neighbor_target.evaluate(canonical.sample(), Vec3::ONE).p_hat(),
                    neighbor.m,
                );
                let canonical_mass = pairwise_canonical(canonical, neighbor.m, correction);
                let canonical_probability_given_pair =
                    canonical_mass.w / (canonical_mass.w + neighbor_mass.w);
                for (coin, selection_probability) in [
                    (0.0, canonical_probability_given_pair),
                    (1.0, 1.0 - canonical_probability_given_pair),
                ] {
                    let mut builder = ReservoirBuilder::new();
                    builder.merge(neighbor_mass, 0.0);
                    builder.merge(canonical_mass, coin);
                    let selected = canonical_target.evaluate(builder.sample, Vec3::ONE);
                    let result = builder.finalize_mis(selected);
                    assert_eq!(result.m, 5);
                    assert_close(result.p_hat, selected.p_hat());
                    assert_close(result.w * result.p_hat, builder.w_total);
                    assert_close(canonical.p_hat, canonical_target.evaluate(canonical.sample(), Vec3::ONE).p_hat());
                    assert_close(neighbor.p_hat, neighbor_target.evaluate(neighbor.sample(), Vec3::ONE).p_hat());
                    let probability = canonical_probability * neighbor_probability * selection_probability;
                    let radiance = selected.contribution * result.w;
                    expectation += radiance * probability;
                    probability_sum += probability;
                    if result.sample() == LightSample::Environment(Vec3::Y) {
                        visible_expectation += radiance * probability;
                    }
                }
            }
        }
        assert_close(probability_sum, 1.0);
        assert_rgb_close(expectation, canonical_target.x + canonical_target.y);
        assert_rgb_close(visible_expectation, canonical_target.y);
    }

    #[test]
    fn history_cap_remains_absolute_twenty_without_rescaling_weight() {
        let mut reservoir = source(LightSample::Environment(Vec3::X), 7.0, 99, 3.0);
        reservoir.cap_m();
        assert_eq!(reservoir.m, 20);
        assert_eq!(reservoir.w, 7.0);
        assert_eq!(reservoir.p_hat, 3.0);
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
