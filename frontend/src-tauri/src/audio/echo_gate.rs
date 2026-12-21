//! Mutes the call audio that the microphone picked up, so the post-call pass does not transcribe
//! the other side a second time as "You".
//!
//! With headphones or speakers, the microphone track can carry a delayed copy of the system track.
//! The post-call pass would then find that copy as microphone speech and transcribe it twice. This
//! gate finds the delay between the two tracks, then mutes each stretch of the microphone track
//! that is mostly that copy. A stretch is muted only when what remains after removing the copy is
//! close to the microphone's background level, so the user's own speech, including speech over
//! the other side, stays.
//!
//! When the tracks share no clear copy, for example with a headset microphone or operating-system
//! echo cancellation, the microphone track is left as it is.

use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;

const SAMPLE_RATE: usize = 16_000;
/// Length of the stretches used to find the delay (30 s).
const DELAY_CHUNK: usize = 30 * SAMPLE_RATE;
/// The microphone may lag the system track by up to 1 s.
const MAX_DELAY: usize = SAMPLE_RATE;
/// A whitened cross-correlation peak this many standard deviations above the rest counts as a
/// copy. Noise alone stays near 5.
const COPY_PEAK_SD: f32 = 8.0;
/// Stretches that must show the copy before anything is muted.
const MIN_COPY_CHUNKS: usize = 3;
/// Each decision looks at 300 ms and applies to the middle 100 ms.
const FRAME: usize = 3 * HOP;
const HOP: usize = SAMPLE_RATE / 10;
/// Frames below this level (dBFS) count as silent.
const ACTIVE_DB: f64 = -50.0;
/// The delayed system track must explain at least this share of a frame's power.
const MIN_EXPLAINED: f64 = 0.10;
/// What remains after removing the copy must be within this many dB of the background level
/// (10th percentile of active frames). The user's speech sits 18 dB or more above it.
const MAX_LEFTOVER_DB: f64 = 9.0;
/// Fade at the edges of a muted stretch (10 ms), so muting adds no clicks.
const FADE: usize = SAMPLE_RATE / 100;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EchoGateReport {
    /// Delay of the copy in samples, or `None` when no copy was found and nothing was muted.
    pub delay_samples: Option<usize>,
    /// 30 s stretches checked for the copy, and how many showed it.
    pub checked_chunks: usize,
    pub copy_chunks: usize,
    pub muted_samples: usize,
}

/// Mutes the stretches of `mic` that are mostly a delayed copy of `system`. Both are 16 kHz mono,
/// starting at the same moment.
pub fn mute_system_echo(mic: &mut [f32], system: &[f32]) -> EchoGateReport {
    let length = mic.len().min(system.len());
    let (checked_chunks, copies) = find_copies(&mic[..length], &system[..length]);
    let mut report = EchoGateReport { checked_chunks, copy_chunks: copies.len(), ..Default::default() };
    if copies.len() < MIN_COPY_CHUNKS {
        return report;
    }
    let mut delays: Vec<usize> = copies.iter().map(|&(_, delay)| delay).collect();
    delays.sort_unstable();
    report.delay_samples = Some(delays[delays.len() / 2]);

    let muted = echo_hops(&mic[..length], &system[..length], &copies);
    report.muted_samples = mute(mic, &muted);
    report
}

fn power_db(power: f64) -> f64 {
    10.0 * power.max(1e-20).log10()
}

fn mean_power(samples: &[f32]) -> f64 {
    samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / samples.len().max(1) as f64
}

/// For each 30 s stretch where both tracks are active, the delay of the strongest copy of the
/// system track in the microphone track (whitened cross-correlation). Returns how many stretches
/// were checked and `(stretch start, delay)` for those with a clear copy.
fn find_copies(mic: &[f32], system: &[f32]) -> (usize, Vec<(usize, usize)>) {
    let size = (2 * DELAY_CHUNK).next_power_of_two();
    let mut planner = RealFftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(size);
    let inverse = planner.plan_fft_inverse(size);
    let mut buffer = forward.make_input_vec();
    let mut mic_spectrum = forward.make_output_vec();
    let mut system_spectrum = forward.make_output_vec();
    let mut correlation = inverse.make_output_vec();

    let mut checked = 0;
    let mut copies = Vec::new();
    for start in (0..mic.len().saturating_sub(DELAY_CHUNK - 1)).step_by(DELAY_CHUNK) {
        let (mic_chunk, system_chunk) = (&mic[start..start + DELAY_CHUNK], &system[start..start + DELAY_CHUNK]);
        if power_db(mean_power(mic_chunk)) < ACTIVE_DB || power_db(mean_power(system_chunk)) < ACTIVE_DB {
            continue;
        }
        checked += 1;
        for (chunk, spectrum) in [(mic_chunk, &mut mic_spectrum), (system_chunk, &mut system_spectrum)] {
            buffer.fill(0.0);
            buffer[..DELAY_CHUNK].copy_from_slice(chunk);
            forward.process(&mut buffer, spectrum).expect("FFT sizes match the plan");
        }
        // Mic spectrum times the conjugate system spectrum gives r[k] = sum(mic[t + k] * system[t]):
        // a peak at k means the microphone repeats the system track k samples later.
        let mut cross: Vec<Complex32> = mic_spectrum
            .iter()
            .zip(&system_spectrum)
            .map(|(m, s)| {
                let c = m * s.conj();
                c / (c.norm() + 1e-12)
            })
            .collect();
        // The inverse transform requires real first and last bins.
        cross[0].im = 0.0;
        let last = cross.len() - 1;
        cross[last].im = 0.0;
        inverse.process(&mut cross, &mut correlation).expect("FFT sizes match the plan");

        let window = &correlation[..MAX_DELAY];
        let (delay, &peak) = window
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("non-empty window");
        let mean = window.iter().sum::<f32>() / window.len() as f32;
        let sd = (window.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / window.len() as f32).sqrt();
        if sd > 0.0 && (peak - mean) / sd >= COPY_PEAK_SD {
            copies.push((start, delay));
        }
    }
    (checked, copies)
}

/// Which 100 ms hops of the microphone track are mostly the copy. Each hop is judged on the 300 ms
/// around it, at the delay found nearest in time.
fn echo_hops(mic: &[f32], system: &[f32], copies: &[(usize, usize)]) -> Vec<bool> {
    let hops = mic.len() / HOP;
    let mut levels: Vec<f64> = (0..hops)
        .map(|hop| power_db(mean_power(&mic[hop * HOP..(hop + 1) * HOP])))
        .filter(|&db| db >= ACTIVE_DB)
        .collect();
    if levels.is_empty() {
        return vec![false; hops];
    }
    levels.sort_by(f64::total_cmp);
    let background_db = levels[levels.len() / 10];

    let mut muted = vec![false; hops];
    for hop in 1..hops.saturating_sub(1) {
        let start = (hop - 1) * HOP;
        let middle = start + FRAME / 2;
        let &(_, delay) = copies
            .iter()
            .min_by_key(|&&(chunk, _)| (chunk + DELAY_CHUNK / 2).abs_diff(middle))
            .expect("copies is not empty");
        let Some(system_start) = start.checked_sub(delay) else { continue };
        let frame = &mic[start..start + FRAME];
        let source = &system[system_start..system_start + FRAME];

        let (mut mic_energy, mut system_energy, mut cross) = (0.0f64, 0.0f64, 0.0f64);
        for (&m, &s) in frame.iter().zip(source) {
            let (m, s) = (f64::from(m), f64::from(s));
            mic_energy += m * m;
            system_energy += s * s;
            cross += m * s;
        }
        let mic_power = mic_energy / FRAME as f64;
        if power_db(mic_power) < ACTIVE_DB || power_db(system_energy / FRAME as f64) < ACTIVE_DB {
            continue;
        }
        let explained = cross * cross / (mic_energy * system_energy);
        let leftover_db = power_db(mic_power * (1.0 - explained)) - background_db;
        muted[hop] = explained >= MIN_EXPLAINED && leftover_db < MAX_LEFTOVER_DB;
    }
    muted
}

/// Zeroes the muted hops, fading in and out at the edges of each muted run. Returns the number of
/// samples muted.
fn mute(mic: &mut [f32], muted: &[bool]) -> usize {
    let mut total = 0;
    let mut hop = 0;
    while hop < muted.len() {
        if !muted[hop] {
            hop += 1;
            continue;
        }
        let first = hop;
        while hop < muted.len() && muted[hop] {
            hop += 1;
        }
        let (start, end) = (first * HOP, hop * HOP);
        for (i, sample) in mic[start..end].iter_mut().enumerate() {
            let edge = i.min(end - start - 1 - i);
            *sample *= if edge < FADE { 1.0 - (edge + 1) as f32 / FADE as f32 } else { 0.0 };
        }
        total += end - start;
    }
    total
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic white noise in [-1, 1).
    fn noise(seed: u64, length: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Noise switched on for the seconds where `on(second)` is true, at `level`.
    fn bursts(seed: u64, seconds: usize, level: f32, on: impl Fn(usize) -> bool) -> Vec<f32> {
        noise(seed, seconds * SAMPLE_RATE)
            .into_iter()
            .enumerate()
            .map(|(i, s)| if on(i / SAMPLE_RATE) { s * level } else { 0.0 })
            .collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        mean_power(samples).sqrt() as f32
    }

    fn second(samples: &[f32], second: usize) -> &[f32] {
        &samples[second * SAMPLE_RATE..(second + 1) * SAMPLE_RATE]
    }

    const DELAY: usize = 3030;
    const SECONDS: usize = 120;

    /// The other side talks in even seconds. The user talks alone in seconds 3, 7, 11, ... and over
    /// the other side in seconds 40-49. A background about 24 dB below the user runs throughout
    /// (as in real recordings, where it sits near -36 dBFS).
    pub(crate) fn meeting() -> (Vec<f32>, Vec<f32>) {
        let system = bursts(1, SECONDS, 0.3, |s| s % 2 == 0);
        let own = bursts(2, SECONDS, 0.3, |s| s % 4 == 3 || (40..50).contains(&s));
        let background = noise(3, SECONDS * SAMPLE_RATE);
        let mic = (0..SECONDS * SAMPLE_RATE)
            .map(|i| {
                let copy = if i >= DELAY { 0.5 * system[i - DELAY] } else { 0.0 };
                copy + own[i] + 0.02 * background[i]
            })
            .collect();
        (mic, system)
    }

    #[test]
    fn the_copy_is_muted_and_the_users_speech_stays() {
        let (mut mic, system) = meeting();
        let original = mic.clone();
        let report = mute_system_echo(&mut mic, &system);

        assert_eq!(report.delay_samples, Some(DELAY));
        assert_eq!(report.copy_chunks, report.checked_chunks);
        // Copy only (even seconds outside 40-49; the copy spills 0.19 s into the next second). The
        // last 100 ms may stay (a hop next to the user's speech is judged with that speech in view),
        // and the muted stretch fades out over the 10 ms before it.
        for s in (60..SECONDS - 1).step_by(2) {
            let body = &second(&mic, s)[DELAY + HOP..SAMPLE_RATE - HOP - FADE];
            assert!(rms(body) < 0.002, "second {s} still holds the copy: {}", rms(body));
        }
        // The user alone, and the user over the other side, are untouched.
        for s in (3..SECONDS).step_by(4).chain(40..50) {
            assert_eq!(second(&mic, s), second(&original, s), "second {s} changed");
        }
        assert!(report.muted_samples > 40 * SAMPLE_RATE);
    }

    #[test]
    fn without_a_copy_nothing_is_muted() {
        let system = bursts(1, SECONDS, 0.3, |s| s % 2 == 0);
        let mut mic = bursts(2, SECONDS, 0.3, |s| s % 3 == 0);
        let original = mic.clone();
        let report = mute_system_echo(&mut mic, &system);

        assert_eq!(report.delay_samples, None);
        assert_eq!(report.copy_chunks, 0);
        assert_eq!(mic, original);
    }

    #[test]
    fn a_system_track_that_repeats_the_microphone_is_not_a_copy() {
        // The other side's microphone sending the user's voice back: the system track lags.
        let mut mic = bursts(2, SECONDS, 0.3, |s| s % 2 == 1);
        let system: Vec<f32> = (0..mic.len()).map(|i| if i >= DELAY { 0.5 * mic[i - DELAY] } else { 0.0 }).collect();
        let original = mic.clone();
        let report = mute_system_echo(&mut mic, &system);

        assert_eq!(report.delay_samples, None);
        assert_eq!(mic, original);
    }

    #[test]
    fn short_or_silent_tracks_are_left_alone() {
        let (mut mic, system) = meeting();
        mic.truncate(20 * SAMPLE_RATE);
        let original = mic.clone();
        assert_eq!(mute_system_echo(&mut mic, &system).checked_chunks, 0);
        assert_eq!(mic, original);

        let mut silent = vec![0.0; SECONDS * SAMPLE_RATE];
        assert_eq!(mute_system_echo(&mut silent, &system), EchoGateReport::default());
    }

    #[test]
    fn muting_fades_at_the_edges() {
        let mut samples = vec![1.0; 5 * HOP];
        let muted = mute(&mut samples, &[false, true, true, false, false]);

        assert_eq!(muted, 2 * HOP);
        assert_eq!(samples[HOP - 1], 1.0);
        assert!(samples[HOP] > 0.8 && samples[HOP + FADE] == 0.0);
        assert!(samples[3 * HOP - 1] > 0.8 && samples[3 * HOP - 1 - FADE] == 0.0);
        assert_eq!(samples[3 * HOP], 1.0);
    }
}
