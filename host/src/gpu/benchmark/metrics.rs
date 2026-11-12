use anyhow::{ensure, Result};

pub(super) fn percentile(values: &[f64], percentile: usize) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    percentile_sorted(&sorted, percentile)
}

pub(super) fn percentile_sorted(sorted: &[f64], percentile: usize) -> f64 {
    if percentile == 50 {
        let middle = sorted.len() / 2;
        return if sorted.len() % 2 == 0 {
            (sorted[middle - 1] + sorted[middle]) / 2.0
        } else {
            sorted[middle]
        };
    }
    sorted[(sorted.len() * percentile)
        .div_ceil(100)
        .saturating_sub(1)
        .min(sorted.len() - 1)]
}

pub(super) fn signal(reference: &[[f64; 3]], mask: &[bool]) -> Result<f64> {
    ensure!(
        reference.len() == mask.len(),
        "Reference and geometry mask dimensions differ"
    );
    let value = reference
        .iter()
        .zip(mask)
        .filter(|(_, hit)| **hit)
        .map(|(pixel, _)| pixel.iter().map(|value| value * value).sum::<f64>())
        .sum::<f64>();
    ensure!(
        value.is_finite() && value > 0.0,
        "Reference has no finite nonzero geometry signal; NRMSE is undefined"
    );
    Ok(value)
}

pub(super) fn reference_noise_floor(
    reference: &[[f64; 3]],
    split: &[[f64; 3]],
    mask: &[bool],
) -> Result<f64> {
    ensure!(
        reference.len() == split.len(),
        "Reference split dimensions differ"
    );
    let numerator = split
        .iter()
        .zip(mask)
        .filter(|(_, hit)| **hit)
        .map(|(pixel, _)| pixel.iter().map(|value| value * value).sum::<f64>())
        .sum::<f64>();
    Ok((numerator / signal(reference, mask)?).sqrt())
}

/// Tracks individual-frame error separately from the accumulated image, retaining
/// temporal correlation rather than assuming independent-frame 1/sqrt(N) convergence.
pub(super) struct ImageError<'a> {
    reference: &'a [[f64; 3]],
    mask: &'a [bool],
    width: usize,
    frames: usize,
    rows_seen: usize,
    signal: f64,
    squared_error: f64,
    mean: Vec<[f64; 3]>,
}

impl<'a> ImageError<'a> {
    pub fn new(
        reference: &'a [[f64; 3]],
        mask: &'a [bool],
        width: usize,
        frames: usize,
    ) -> Result<Self> {
        ensure!(
            width > 0 && frames > 0 && reference.len() % width == 0,
            "Invalid image-error dimensions or frame budget"
        );
        let signal = signal(reference, mask)?;
        Ok(Self {
            reference,
            mask,
            width,
            frames,
            rows_seen: 0,
            signal,
            squared_error: 0.0,
            mean: vec![[0.0; 3]; reference.len()],
        })
    }

    pub fn add_row(&mut self, y: usize, row: &[[f32; 4]]) -> Result<()> {
        ensure!(
            row.len() == self.width && y < self.reference.len() / self.width,
            "Readback row dimensions differ"
        );
        self.rows_seen += 1;
        for (x, pixel) in row.iter().enumerate() {
            let index = y * self.width + x;
            if !self.mask[index] {
                continue;
            }
            for channel in 0..3 {
                let value = f64::from(pixel[channel]);
                ensure!(
                    value.is_finite() && value >= 0.0,
                    "Nonfinite or negative geometry radiance at pixel {index}"
                );
                let delta = value - self.reference[index][channel];
                self.squared_error += delta * delta;
                self.mean[index][channel] += value / self.frames as f64;
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<(f64, f64)> {
        ensure!(
            self.rows_seen == self.frames * (self.reference.len() / self.width),
            "Incomplete quality-frame readback"
        );
        let mean_error = self
            .mean
            .iter()
            .zip(self.reference)
            .zip(self.mask)
            .filter(|(_, hit)| **hit)
            .map(|((actual, reference), _)| {
                (0..3)
                    .map(|c| (actual[c] - reference[c]).powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>();
        Ok((
            (self.squared_error / self.frames as f64 / self.signal).sqrt(),
            (mean_error / self.signal).sqrt(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_mask_excludes_sky_and_mean_error_tracks_actual_accumulation() {
        let reference = [[1.0, 0.0, 0.0], [1000.0; 3]];
        let mut metrics = ImageError::new(&reference, &[true, false], 2, 2).unwrap();
        metrics
            .add_row(0, &[[0.0, 0.0, 0.0, 1.0], [1e6; 4]])
            .unwrap();
        metrics
            .add_row(0, &[[2.0, 0.0, 0.0, 1.0], [0.0; 4]])
            .unwrap();
        let (frame_error, mean_error) = metrics.finish().unwrap();
        assert_eq!(frame_error, 1.0);
        assert_eq!(mean_error, 0.0);
    }

    #[test]
    fn correlated_frames_do_not_get_artificial_independent_frame_reduction() {
        let reference = [[1.0, 0.0, 0.0]];
        let mut metrics = ImageError::new(&reference, &[true], 1, 2).unwrap();
        for _ in 0..2 {
            metrics.add_row(0, &[[2.0, 0.0, 0.0, 1.0]]).unwrap();
        }
        let (frame_error, mean_error) = metrics.finish().unwrap();
        assert_eq!(frame_error, 1.0);
        assert_eq!(mean_error, 1.0);
    }

    #[test]
    fn undefined_signal_and_nonfinite_geometry_fail_instead_of_reporting_quality() {
        assert!(ImageError::new(&[[0.0; 3]], &[true], 1, 1).is_err());
        let reference = [[1.0; 3]];
        let mut metrics = ImageError::new(&reference, &[true], 1, 1).unwrap();
        assert!(metrics.add_row(0, &[[f32::NAN; 4]]).is_err());
    }

    #[test]
    fn partial_frame_data_cannot_produce_a_reported_error() {
        let reference = [[1.0; 3]; 2];
        let mut metrics = ImageError::new(&reference, &[true; 2], 1, 1).unwrap();
        metrics.add_row(0, &[[1.0; 4]]).unwrap();
        assert!(metrics.finish().is_err());
    }
}
