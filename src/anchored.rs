//! Pitch-preserving edits between two fixed sample boundaries.

/// Stretch one mono interval into exactly the supplied output span. Copies
/// run at native speed on either side of an interior equal-gain crossfade.
/// Keep the attack and release intact and choose a low-error splice so that
/// sustained signals do not click at the edit.
pub fn stretch_anchored(input: &[f32], output: &mut [f32], sample_rate: usize) {
    if input.len() == output.len() {
        output.copy_from_slice(input);
        return;
    }
    // A low-error splice can still replay a drum hit if the hit lies
    // between its two read positions. Make sharp onsets additional anchors
    // before choosing any splices, including those used by larger expansions.
    let window = (sample_rate / 1000).max(1);
    let mut envelope = 0.0_f32;
    let mut previous = 0.0;
    let mut source_start = 0;
    let mut target_start = 0;
    for (block, samples) in input.chunks(window).enumerate() {
        let threshold = (envelope * 1.8).max(1.0e-6);
        let mut onset = None;
        let mut peak = 0.0_f32;
        for (index, &sample) in samples.iter().enumerate() {
            let change = (sample - previous).abs();
            peak = peak.max(change);
            if change > threshold && onset.is_none() {
                onset = Some(block * window + index);
            }
            previous = sample;
        }
        envelope = peak.max(envelope * 0.9);
        if let Some(source_end) = onset.filter(|&i| i > 0) {
            let target_end =
                (source_end as f64 * output.len() as f64 / input.len() as f64).round() as usize;
            stretch_between_attacks(
                &input[source_start..source_end],
                &mut output[target_start..target_end],
                sample_rate,
            );
            source_start = source_end;
            target_start = target_end;
        }
    }
    if source_start == 0 {
        stretch_interior(input, output, sample_rate);
        return;
    }
    stretch_between_attacks(
        &input[source_start..],
        &mut output[target_start..],
        sample_rate,
    );
}

fn stretch_between_attacks(input: &[f32], output: &mut [f32], sample_rate: usize) {
    // Play the initial attack once at native speed. Leave room on both
    // sides of the edit even for closely spaced notes and tight compression.
    let attack = (sample_rate / 125)
        .min(input.len() / 3)
        .min(output.len() / 3);
    output[..attack].copy_from_slice(&input[..attack]);
    stretch_interior(&input[attack..], &mut output[attack..], sample_rate);
}

fn stretch_interior(input: &[f32], output: &mut [f32], sample_rate: usize) {
    if input.is_empty() {
        output.fill(0.0);
        return;
    }
    if input.len() == output.len() {
        output.copy_from_slice(input);
        return;
    }
    if input.len() == 1 || output.len() <= 1 {
        output.fill(input[0]);
        return;
    }
    // Large expansions need an intermediate edit so that both copies have
    // interior samples available at the overlap.
    let intermediate_len = input.len() + input.len().div_ceil(2);
    if output.len() > intermediate_len {
        let mut intermediate = vec![0.0; intermediate_len];
        stretch_interior(input, &mut intermediate, sample_rate);
        stretch_interior(&intermediate, output, sample_rate);
        return;
    }
    let low = output.len().saturating_sub(input.len());
    let high = output.len().min(input.len());
    let overlap = high - low;
    let margin = overlap / 4;
    let fade = (sample_rate / 500).clamp(1, (overlap - 2 * margin).max(1));
    let first = low + margin;
    let last = high - margin - fade;
    let tail_index = |i: usize| input.len() - (output.len() - i);
    let error = |i: usize| (input[i] - input[tail_index(i)]).powi(2) as f64;
    let mut cost: f64 = (first..first + fade).map(error).sum();
    // The two fade windows can match perfectly even when a snare lies
    // between them. Penalize sharp edges throughout the source span that
    // this edit will repeat or omit, including edges outside the fade.
    let edge = |i: usize| {
        let slope = f64::from(input[i] - input[i.saturating_sub(1)]);
        slope * slope
    };
    let span_start = first.min(tail_index(first));
    let span_end = (first + fade).max(tail_index(first + fade));
    let mut edges: f64 = (span_start..span_end).map(edge).sum();
    let mut best = cost + edges * 16.0;
    let mut splice = first;
    for i in first..last {
        cost += error(i + fade) - error(i);
        edges += edge(span_end + i - first) - edge(span_start + i - first);
        let score = cost + edges * 16.0;
        if score < best {
            splice = i + 1;
            best = score;
        }
    }
    let tail = tail_index(splice + fade);
    output[..splice].copy_from_slice(&input[..splice]);
    for (i, sample) in output[splice..splice + fade].iter_mut().enumerate() {
        let mix = (i + 1) as f32 / (fade + 1) as f32;
        let a = input[splice + i];
        *sample = a + mix * (input[tail - fade + i] - a);
    }
    output[splice + fade..].copy_from_slice(&input[tail..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_grid_attacks_play_once_at_each_stretch_ratio() {
        let mut input: Vec<f32> = (0..6000).map(|i| 0.07 * (i as f32 * 0.041).sin()).collect();
        let hits = [375, 1800, 2250, 3000, 4200, 5080];
        for &hit in &hits {
            for (i, sample) in input[hit..hit + 30].iter_mut().enumerate() {
                *sample += 0.8 * (-0.025 * i as f32).exp();
            }
        }
        for length in [5173, 6689, 8053, 12537] {
            let mut output = vec![0.0; length];
            stretch_anchored(&input, &mut output, 48_000);
            let attacks: Vec<_> = output
                .windows(2)
                .enumerate()
                .filter(|(_, pair)| pair[0] < 0.1 && pair[1] >= 0.1)
                .map(|(i, _)| i + 1)
                .collect();
            let expected: Vec<_> = hits.iter().map(|&i| (i * length + 3000) / 6000).collect();
            assert_eq!(attacks, expected, "output length {length}");
            for (attack, hit) in attacks.into_iter().zip(hits) {
                assert_eq!(&output[attack..attack + 30], &input[hit..hit + 30]);
            }
        }
    }

    #[test]
    fn preserves_tone_period_and_both_anchors() {
        let input: Vec<_> = (0..6000)
            .map(|i| (std::f32::consts::TAU * i as f32 / 100.0 + 0.3).sin())
            .collect();
        for length in [3807, 6000, 7311, 12537] {
            let mut output = vec![0.0; length];
            stretch_anchored(&input, &mut output, 48_000);
            assert_eq!(output[0], input[0]);
            assert_eq!(output[length - 1], input[input.len() - 1]);
            let crossings: Vec<_> = output
                .windows(2)
                .enumerate()
                .filter(|(_, pair)| pair[0] < 0.0 && pair[1] >= 0.0)
                .map(|(i, _)| i)
                .collect();
            assert!(crossings.len().abs_diff(length / 100) <= 2);
            let native = crossings.windows(2).filter(|p| p[1] - p[0] == 100).count();
            assert!(native >= crossings.len() - 5);
        }
    }
}
