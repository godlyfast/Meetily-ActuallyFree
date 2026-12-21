//! Ignored timing checks that run the real engines over recorded speech segments.
//!
//! They exist to compare engine settings on one machine, not to assert anything in CI.
//! Input: a directory (`MEETILY_PERF_AUDIO_DIR`) holding `mic.f32` and `system.f32`
//! (raw 16 kHz mono f32le) and `segments.json` (`[{"start": s, "end": s, "track": "mic"|"system"}]`).
//!
//! Optional: `MEETILY_PERF_LIMIT` (first N segments), `MEETILY_PERF_PACE_MS` (idle time after
//! each call, to mimic a live meeting; idle CPU from spinning threads then shows up in `cpu_s`),
//! `MEETILY_PERF_NEMOTRON_SECONDS` (length of the live speaker-detection run, default 60),
//! `MEETILY_PERF_DUMP` (file to write the speaker segments or transcribed texts to, as JSON, for
//! comparing runs), `MEETILY_PERF_ECHO_GATE=0` (post-call checks: keep the call audio the
//! microphone picked up, as before `audio::echo_gate`).
//! GPU memory held by the test process is reported when `nvidia-smi` is available.
//!
//! ```text
//! cargo test --release --lib perf_checks::parakeet_segments -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The other checks: `whisper_segments`, `vad_tracks`, `post_call_duplicates`,
//! `echo_gate_removed_words`, `vad_live`, `nemotron_live`, `nemotron_offline`, `live_replay`. Run
//! one at a time (`--test-threads=1`): CPU time is measured for the whole process, so checks
//! running side by side would count each other's work.

use std::path::PathBuf;
use std::time::{Duration, Instant};

const SAMPLE_RATE: f64 = 16_000.0;

#[derive(serde::Deserialize)]
struct Segment {
    start: f64,
    end: f64,
    track: String,
}

struct Input {
    mic: Vec<f32>,
    system: Vec<f32>,
    segments: Vec<Segment>,
    pace: Duration,
}

impl Input {
    fn load() -> Self {
        let dir = env_path("MEETILY_PERF_AUDIO_DIR");
        let mut segments: Vec<Segment> = serde_json::from_str(
            &std::fs::read_to_string(dir.join("segments.json")).expect("read segments.json"),
        )
        .expect("parse segments.json");
        if let Some(limit) = env_number("MEETILY_PERF_LIMIT") {
            segments.truncate(limit as usize);
        }
        Self {
            mic: read_f32(dir.join("mic.f32")),
            system: read_f32(dir.join("system.f32")),
            segments,
            pace: Duration::from_millis(env_number("MEETILY_PERF_PACE_MS").unwrap_or(0)),
        }
    }

    fn samples(&self, segment: &Segment) -> Vec<f32> {
        let track = if segment.track == "mic" { &self.mic } else { &self.system };
        let start = ((segment.start * SAMPLE_RATE) as usize).min(track.len());
        let end = ((segment.end * SAMPLE_RATE) as usize).min(track.len());
        track[start..end].to_vec()
    }
}

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

fn env_number(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|value| value.parse().ok())
}

fn read_f32(path: PathBuf) -> Vec<f32> {
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect()
}

/// User plus system CPU time of this process in seconds (Linux, USER_HZ = 100).
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").expect("read /proc/self/stat");
    // Fields after the closing parenthesis of the command name start at field 3 (state);
    // utime and stime are fields 14 and 15.
    let fields: Vec<&str> = stat.rsplit_once(')').expect("stat format").1.split_whitespace().collect();
    (fields[11].parse::<f64>().unwrap() + fields[12].parse::<f64>().unwrap()) / 100.0
}

/// GPU memory held by this process, in MiB, as `nvidia-smi` reports it.
fn gpu_memory_mib() -> Option<u64> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let pid = std::process::id().to_string();
    String::from_utf8_lossy(&output.stdout).lines().find_map(|line| {
        let (process, mib) = line.split_once(',')?;
        if process.trim() == pid { mib.trim().parse().ok() } else { None }
    })
}

fn report_gpu_memory(label: &str) {
    match gpu_memory_mib() {
        Some(mib) => println!("PERF {label} vram_mib={mib}"),
        None => println!("PERF {label} vram_mib=none"),
    }
}

/// Segments as `[start_s, end_s, speaker]` per track (for speech segments the third value is the
/// sample count), written to `MEETILY_PERF_DUMP`.
fn dump_segments(tracks: &[(&str, Vec<[f64; 3]>)]) {
    let Ok(path) = std::env::var("MEETILY_PERF_DUMP") else { return };
    let value: serde_json::Map<String, serde_json::Value> =
        tracks.iter().map(|(track, segments)| (track.to_string(), serde_json::json!(segments))).collect();
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap_or_else(|error| panic!("write {path}: {error}"));
}

struct Run {
    started: Instant,
    cpu_at_start: f64,
    call_ms: Vec<f64>,
    audio_s: f64,
    words: usize,
}

impl Run {
    fn start() -> Self {
        Self { started: Instant::now(), cpu_at_start: cpu_seconds(), call_ms: Vec::new(), audio_s: 0.0, words: 0 }
    }

    fn record(&mut self, audio_s: f64, call: Duration, text: &str) {
        self.call_ms.push(call.as_secs_f64() * 1000.0);
        self.audio_s += audio_s;
        self.words += text.split_whitespace().count();
    }

    fn report(mut self, label: &str) {
        let wall_s = self.started.elapsed().as_secs_f64();
        let cpu_s = cpu_seconds() - self.cpu_at_start;
        let calls = self.call_ms.len();
        let in_calls_s = self.call_ms.iter().sum::<f64>() / 1000.0;
        self.call_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let percentile = |p: usize| self.call_ms[(calls * p / 100).min(calls - 1)];
        println!(
            "PERF {label} calls={calls} audio_s={:.1} in_calls_s={in_calls_s:.2} wall_s={wall_s:.2} cpu_s={cpu_s:.2} \
             cpu_per_call_s={:.2} p50_ms={:.0} p90_ms={:.0} max_ms={:.0} words={}",
            self.audio_s,
            cpu_s / calls as f64,
            percentile(50),
            percentile(90),
            self.call_ms[calls - 1],
            self.words,
        );
    }
}

#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR and MEETILY_PARAKEET_TEST_MODEL"]
fn parakeet_segments() {
    let input = Input::load();
    let mut model = crate::parakeet_engine::ParakeetModel::new(env_path("MEETILY_PARAKEET_TEST_MODEL"), true)
        .expect("load Parakeet model");
    // Warm-up call so session initialisation is not counted.
    model.transcribe_samples(vec![0.0; 16_000], None).expect("warm-up");

    let mut run = Run::start();
    let mut texts = Vec::new();
    for segment in &input.segments {
        let samples = input.samples(segment);
        let call = Instant::now();
        let result = model.transcribe_samples(samples, None).expect("transcribe");
        run.record(segment.end - segment.start, call.elapsed(), &result.text);
        texts.push(result.text);
        std::thread::sleep(input.pace);
    }
    run.report("parakeet");
    report_gpu_memory("parakeet");
    if let Ok(path) = std::env::var("MEETILY_PERF_DUMP") {
        std::fs::write(&path, serde_json::to_vec(&texts).unwrap()).unwrap_or_else(|error| panic!("write {path}: {error}"));
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR, MEETILY_WHISPER_TEST_MODELS and MEETILY_WHISPER_TEST_MODEL"]
async fn whisper_segments() {
    use crate::whisper_engine::{whisper_context_acceleration_for, WhisperCompiledBackend, WhisperEngine};

    let input = Input::load();
    let model_name = std::env::var("MEETILY_WHISPER_TEST_MODEL").expect("set MEETILY_WHISPER_TEST_MODEL");

    let profile = crate::audio::HardwareProfile::detect();
    let acceleration =
        whisper_context_acceleration_for(WhisperCompiledBackend::current(), profile.gpu_type, profile.performance_tier);
    println!(
        "PERF whisper backend={} use_gpu={} flash_attn={} tier={:?}",
        acceleration.compiled_backend.as_str(),
        acceleration.use_gpu,
        acceleration.flash_attn,
        profile.performance_tier,
    );

    let engine = WhisperEngine::new_with_models_dir(Some(env_path("MEETILY_WHISPER_TEST_MODELS"))).expect("engine");
    engine.discover_models().await.expect("discover models");
    engine.load_model(&model_name).await.expect("load Whisper model");

    let mut run = Run::start();
    for segment in &input.segments {
        let samples = input.samples(segment);
        let call = Instant::now();
        let (text, _confidence, _partial) = engine
            .transcribe_audio_with_confidence(samples, Some("en".to_string()), None)
            .await
            .expect("transcribe");
        run.record(segment.end - segment.start, call.elapsed(), &text);
        tokio::time::sleep(input.pace).await;
    }
    run.report(&format!("whisper model={model_name}"));
}

/// The microphone track as the post-call pass sees it: the call audio it picked up is muted
/// (`audio::echo_gate`), unless `MEETILY_PERF_ECHO_GATE=0`.
fn post_call_mic(input: &Input) -> Vec<f32> {
    let mut mic = input.mic.clone();
    if std::env::var("MEETILY_PERF_ECHO_GATE").as_deref() == Ok("0") {
        println!("PERF echo_gate off");
        return mic;
    }
    let started = Instant::now();
    let report = crate::audio::echo_gate::mute_system_echo(&mut mic, &input.system);
    println!(
        "PERF echo_gate s={:.2} delay_samples={} copy_chunks={}/{} muted_s={:.1}",
        started.elapsed().as_secs_f64(),
        report.delay_samples.map_or_else(|| "none".to_string(), |delay| delay.to_string()),
        report.copy_chunks,
        report.checked_chunks,
        report.muted_samples as f64 / SAMPLE_RATE,
    );
    mic
}

/// Post-call speech detection over one whole track: 2000 ms redemption, thresholds 0.20/0.10 for
/// the microphone and 0.50/0.35 for system audio.
fn post_call_speech(samples: &[f32], track: &str) -> Vec<crate::audio::vad::SpeechSegment> {
    let (positive, negative) = if track == "mic" { (0.20, 0.10) } else { (0.50, 0.35) };
    crate::audio::vad::get_speech_chunks_with_thresholds_and_progress(samples, 2000, positive, negative, |_, _| true)
        .expect("VAD")
}

/// Speech detection (Silero VAD) over each whole track, as the post-call pass runs it, after
/// muting the call audio in the microphone track.
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR"]
fn vad_tracks() {
    let input = Input::load();
    let mic = post_call_mic(&input);
    let mut run = Run::start();
    let mut tracks = Vec::new();
    for (track, samples) in [("mic", &mic), ("system", &input.system)] {
        let call = Instant::now();
        let segments = post_call_speech(samples, track);
        let elapsed = call.elapsed();
        let audio_s = samples.len() as f64 / SAMPLE_RATE;
        println!("PERF vad track={track} audio_s={audio_s:.1} s={:.2} segments={}", elapsed.as_secs_f64(), segments.len());
        run.record(audio_s, elapsed, "");
        tracks.push((track, speech_rows(&segments)));
    }
    run.report("vad");
    dump_segments(&tracks);
}

/// One transcribed speech segment: times in seconds from the start of the recording, words
/// lower-cased with punctuation removed, each with the time it starts.
struct Transcript {
    start: f64,
    end: f64,
    words: Vec<(f64, String)>,
}

impl Transcript {
    fn texts(&self) -> Vec<&str> {
        self.words.iter().map(|(_, word)| word.as_str()).collect()
    }
}

/// The post-call transcript of one track: speech detection as in `vad_tracks`, segments over 25 s
/// split and short or silent ones skipped as the app does, then Parakeet.
fn transcribe_post_call(
    model: &mut crate::parakeet_engine::ParakeetModel,
    run: &mut Run,
    samples: &[f32],
    track: &str,
) -> Vec<Transcript> {
    let mut transcripts = Vec::new();
    for found in post_call_speech(samples, track) {
        let pieces = if found.samples.len() > 25 * 16_000 {
            crate::audio::common::split_segment_at_silence(&found, 25 * 16_000, || Ok(())).expect("split")
        } else {
            vec![found]
        };
        for segment in pieces {
            let length = segment.samples.len();
            let rms = (segment.samples.iter().map(|s| s * s).sum::<f32>() / length.max(1) as f32).sqrt();
            let peak = segment.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            if length < 1600 || (rms < 0.005 && peak < 0.01) {
                continue;
            }
            let (start, end) = (segment.start_timestamp_ms / 1000.0, segment.end_timestamp_ms / 1000.0);
            let call = Instant::now();
            let result = model.transcribe_samples(segment.samples, None).expect("transcribe");
            run.record(end - start, call.elapsed(), &result.text);
            // A token starting with a space starts a word (Parakeet's vocabulary marks word starts).
            let mut words: Vec<(f64, String)> = Vec::new();
            for (token, &time) in result.tokens.iter().zip(&result.timestamps) {
                if words.is_empty() || token.starts_with(' ') {
                    words.push((start + f64::from(time), String::new()));
                }
                let word = &mut words.last_mut().expect("a word was started").1;
                word.extend(token.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase));
            }
            words.retain(|(_, word)| !word.is_empty());
            transcripts.push(Transcript { start, end, words });
        }
    }
    transcripts
}

fn load_parakeet() -> crate::parakeet_engine::ParakeetModel {
    crate::parakeet_engine::ParakeetModel::new(env_path("MEETILY_PARAKEET_TEST_MODEL"), true).expect("load Parakeet model")
}

/// The post-call transcript of both tracks, then how much of the microphone transcript repeats the
/// system track. A microphone word counts as repeated when it is part of a run of three words that
/// also occurs in a system segment within 2 s of it. Prints counts only, never text.
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR and MEETILY_PARAKEET_TEST_MODEL"]
fn post_call_duplicates() {
    use std::collections::HashSet;

    let input = Input::load();
    let mic = post_call_mic(&input);
    let mut model = load_parakeet();
    let mut run = Run::start();
    let mics = transcribe_post_call(&mut model, &mut run, &mic, "mic");
    let systems = transcribe_post_call(&mut model, &mut run, &input.system, "system");
    run.report("post_call");

    let system_texts: Vec<Vec<&str>> = systems.iter().map(Transcript::texts).collect();
    let (mut mic_words, mut repeated, mut mostly_repeated) = (0, 0, 0);
    for transcript in &mics {
        let words = transcript.texts();
        let nearby: HashSet<&[&str]> = systems
            .iter()
            .zip(&system_texts)
            .filter(|(system, _)| system.start < transcript.end + 2.0 && system.end > transcript.start - 2.0)
            .flat_map(|(_, texts)| texts.windows(3))
            .collect();
        let mut marked = vec![false; words.len()];
        for (i, trigram) in words.windows(3).enumerate() {
            if nearby.contains(trigram) {
                marked[i..i + 3].fill(true);
            }
        }
        let count = marked.iter().filter(|&&m| m).count();
        mic_words += words.len();
        repeated += count;
        if words.len() >= 3 && 2 * count >= words.len() {
            mostly_repeated += 1;
        }
    }
    println!(
        "PERF duplicates mic_segments={} mic_words={mic_words} repeated_words={repeated} other_words={} \
         mostly_repeated_segments={mostly_repeated} system_segments={} system_words={}",
        mics.len(),
        mic_words - repeated,
        systems.len(),
        system_texts.iter().map(Vec::len).sum::<usize>(),
    );
}

/// What the echo gate takes out of the microphone transcript. Transcribes the microphone track
/// without the gate and splits its words by whether they start in audio the gate mutes. For each
/// group, the share of words that also occur on the system track within 3 s: near 100 % for the
/// copy, and for the words kept it shows how often a word matches by chance. Removed words without
/// an exact match are split again by whether a system word within 3 s is spelled almost the same
/// (the copy heard less clearly), and the rest by whether an exactly matched removed word lies
/// within 1.5 s (inside a stretch of the copy) or not (possibly the user's own speech). For
/// matching only, system speech is detected with the microphone's lower thresholds, so quiet
/// speech of the other side is transcribed on both tracks. Counts only.
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR and MEETILY_PARAKEET_TEST_MODEL"]
fn echo_gate_removed_words() {
    let input = Input::load();
    let mut gated = input.mic.clone();
    crate::audio::echo_gate::mute_system_echo(&mut gated, &input.system);
    // Muted: the gated sample is silenced where the original was not.
    let muted_at = |time: f64| {
        let i = (time * SAMPLE_RATE) as usize;
        i < gated.len() && gated[i] == 0.0 && input.mic[i] != 0.0
    };

    let mut model = load_parakeet();
    let mut run = Run::start();
    let mics = transcribe_post_call(&mut model, &mut run, &input.mic, "mic");
    let systems = transcribe_post_call(&mut model, &mut run, &input.system, "mic");
    run.report("post_call");

    let system_words: Vec<&(f64, String)> = systems.iter().flat_map(|t| &t.words).collect();
    let said_on_system = |(time, word): &(f64, String), close: fn(&str, &str) -> bool| {
        system_words.iter().any(|(t, w)| (t - time).abs() <= 3.0 && close(w, word))
    };
    let (mut removed, mut removed_matched, mut removed_near, mut kept, mut kept_matched) = (0, 0, 0, 0, 0);
    let mut unmatched_times = Vec::new();
    let mut matched_times = Vec::new();
    for word in mics.iter().flat_map(|t| &t.words) {
        let matched = usize::from(said_on_system(word, |a, b| a == b));
        if muted_at(word.0) {
            removed += 1;
            removed_matched += matched;
            if matched == 1 {
                matched_times.push(word.0);
            } else if said_on_system(word, nearly_same_word) {
                removed_near += 1;
            } else {
                unmatched_times.push(word.0);
            }
        } else {
            kept += 1;
            kept_matched += matched;
        }
    }
    let inside_copy = unmatched_times
        .iter()
        .filter(|&&time| matched_times.iter().any(|&t| (t - time).abs() <= 1.5))
        .count();
    let share = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
    println!(
        "PERF removed_words={removed} said_on_system={removed_matched} ({:.0}%) nearly_on_system={removed_near} \
         not_on_system={} of_which_inside_copy={inside_copy} alone={} kept_words={kept} \
         kept_said_on_system={kept_matched} ({:.0}%)",
        share(removed_matched, removed),
        unmatched_times.len(),
        unmatched_times.len() - inside_copy,
        share(kept_matched, kept),
    );
}

/// Two words that differ by at most one edit per three letters (at least one edit).
fn nearly_same_word(a: &str, b: &str) -> bool {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let next = (row[j + 1] + 1).min(row[j] + 1).min(diagonal + usize::from(ca != cb));
            diagonal = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()] <= (a.len().max(b.len()) / 3).max(1)
}

fn speech_rows(segments: &[crate::audio::vad::SpeechSegment]) -> Vec<[f64; 3]> {
    segments
        .iter()
        .map(|s| [s.start_timestamp_ms / 1000.0, s.end_timestamp_ms / 1000.0, s.samples.len() as f64])
        .collect()
}

/// Live speech detection as the recording pipeline runs it: one VAD per track (thresholds
/// 0.20/0.10, 800 ms redemption, 6 s cap), both fed 50 ms windows in real time. Idle CPU between
/// calls (spinning threads) is part of what is measured. The window starts at
/// `MEETILY_PERF_VAD_START` seconds (default 960, a stretch where both tracks carry speech).
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR"]
fn vad_live() {
    use crate::audio::vad::ContinuousVadProcessor;
    const WINDOW: usize = 800;

    let input = Input::load();
    let seconds = env_number("MEETILY_PERF_VAD_SECONDS").unwrap_or(60) as usize;
    let first = env_number("MEETILY_PERF_VAD_START").unwrap_or(960) as usize;
    let length = input.mic.len().min(input.system.len());
    let start = (first * SAMPLE_RATE as usize).min(length);
    let end = (start + seconds * SAMPLE_RATE as usize).min(length);
    assert!(end > start, "MEETILY_PERF_VAD_START is past the end of the recording");
    let make = || {
        let mut vad = ContinuousVadProcessor::new_with_thresholds(SAMPLE_RATE as u32, 800, 0.20, 0.10).expect("VAD");
        vad.set_max_speech_duration_ms(6000);
        vad
    };
    let (mut mic_vad, mut system_vad) = (make(), make());

    let mut run = Run::start();
    let (mut mic_segments, mut system_segments) = (Vec::new(), Vec::new());
    let began = Instant::now();
    for (index, (mic, system)) in
        input.mic[start..end].chunks(WINDOW).zip(input.system[start..end].chunks(WINDOW)).enumerate()
    {
        let due = Duration::from_secs_f64((index * WINDOW) as f64 / SAMPLE_RATE);
        std::thread::sleep(due.saturating_sub(began.elapsed()));
        let call = Instant::now();
        mic_segments.extend(mic_vad.process_audio(mic).expect("mic VAD"));
        system_segments.extend(system_vad.process_audio(system).expect("system VAD"));
        run.record(0.0, call.elapsed(), "");
    }
    run.audio_s = (end - start) as f64 / SAMPLE_RATE;
    run.report("vad-live");
    mic_segments.extend(mic_vad.flush().expect("mic VAD"));
    system_segments.extend(system_vad.flush().expect("system VAD"));
    println!("PERF vad-live segments={}", mic_segments.len() + system_segments.len());
    dump_segments(&[("mic", speech_rows(&mic_segments)), ("system", speech_rows(&system_segments))]);
}

/// The live engines together, in real time, as a recording runs them: both VAD sessions fed 50 ms
/// windows, finished speech transcribed by Parakeet on one worker thread, and the system track
/// fed to live Nemotron on another. Reports process CPU and how long each speech segment waited
/// for its transcript. `MEETILY_PERF_REPLAY_START` / `_SECONDS` pick the stretch (default 0 / 180).
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR, MEETILY_PARAKEET_TEST_MODEL and MEETILY_NEMOTRON_MODEL"]
fn live_replay() {
    use crate::audio::vad::ContinuousVadProcessor;
    use crate::diarization::nemotron::NemotronDiarizationModel;
    use std::sync::mpsc;
    const WINDOW: usize = 800;

    let input = Input::load();
    let length = input.mic.len().min(input.system.len());
    let start = (env_number("MEETILY_PERF_REPLAY_START").unwrap_or(0) as usize * SAMPLE_RATE as usize).min(length);
    let end = (start + env_number("MEETILY_PERF_REPLAY_SECONDS").unwrap_or(180) as usize * SAMPLE_RATE as usize).min(length);
    assert!(end > start, "MEETILY_PERF_REPLAY_START is past the end of the recording");

    let mut parakeet = crate::parakeet_engine::ParakeetModel::new(env_path("MEETILY_PARAKEET_TEST_MODEL"), true)
        .expect("load Parakeet model");
    parakeet.transcribe_samples(vec![0.0; 16_000], None).expect("warm-up");
    let mut nemotron =
        NemotronDiarizationModel::new(env_path("MEETILY_NEMOTRON_MODEL"), 8, 0.5).expect("load Nemotron model");
    nemotron.enable_live_streaming().expect("live profile");
    nemotron.feed(&vec![0.0; 2 * SAMPLE_RATE as usize]).expect("warm-up");
    nemotron.reset_streaming_state();
    let make = || {
        let mut vad = ContinuousVadProcessor::new_with_thresholds(SAMPLE_RATE as u32, 800, 0.20, 0.10).expect("VAD");
        vad.set_max_speech_duration_ms(6000);
        vad
    };
    let (mut mic_vad, mut system_vad) = (make(), make());

    let (speech, speech_queue) = mpsc::channel::<(Instant, Vec<f32>)>();
    let transcriber = std::thread::spawn(move || {
        let mut waits = Vec::new();
        for (ready, samples) in speech_queue {
            parakeet.transcribe_samples(samples, None).expect("transcribe");
            waits.push(ready.elapsed().as_secs_f64() * 1000.0);
        }
        waits
    });
    let (system_audio, system_queue) = mpsc::channel::<Vec<f32>>();
    let speaker = std::thread::spawn(move || {
        let mut segments = 0;
        for window in system_queue {
            segments += nemotron.feed(&window).expect("feed").len();
        }
        segments + nemotron.flush().expect("flush").len()
    });

    let mut run = Run::start();
    let began = Instant::now();
    for (index, (mic, system)) in
        input.mic[start..end].chunks(WINDOW).zip(input.system[start..end].chunks(WINDOW)).enumerate()
    {
        let due = Duration::from_secs_f64((index * WINDOW) as f64 / SAMPLE_RATE);
        std::thread::sleep(due.saturating_sub(began.elapsed()));
        let call = Instant::now();
        let finished = mic_vad.process_audio(mic).expect("mic VAD").into_iter().chain(system_vad.process_audio(system).expect("system VAD"));
        for segment in finished {
            speech.send((Instant::now(), segment.samples)).expect("transcriber");
        }
        system_audio.send(system.to_vec()).expect("speaker worker");
        run.record(0.0, call.elapsed(), "");
    }
    for segment in mic_vad.flush().expect("mic VAD").into_iter().chain(system_vad.flush().expect("system VAD")) {
        speech.send((Instant::now(), segment.samples)).expect("transcriber");
    }
    drop((speech, system_audio));
    let mut waits = transcriber.join().expect("transcriber");
    let speakers = speaker.join().expect("speaker worker");
    run.audio_s = (end - start) as f64 / SAMPLE_RATE;
    run.report("live-replay");
    waits.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let at = |q: f64| waits.get(((waits.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
    println!(
        "PERF live-replay speech_segments={} transcript_wait_p50_ms={:.0} p90_ms={:.0} max_ms={:.0} speaker_segments={speakers}",
        waits.len(), at(0.5), at(0.9), at(1.0),
    );
    report_gpu_memory("live-replay");
}

/// Live speaker detection, fed the way the live worker feeds it: 50 ms windows in real time.
/// Idle CPU between inference steps is part of what is measured.
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR and MEETILY_NEMOTRON_MODEL"]
fn nemotron_live() {
    use crate::diarization::nemotron::NemotronDiarizationModel;
    const WINDOW: usize = 800;

    let input = Input::load();
    let seconds = env_number("MEETILY_PERF_NEMOTRON_SECONDS").unwrap_or(60) as usize;
    let first = input.segments.iter().find(|segment| segment.track != "mic").map_or(0.0, |segment| segment.start);
    let start = ((first * SAMPLE_RATE) as usize).min(input.system.len());
    let end = (start + seconds * SAMPLE_RATE as usize).min(input.system.len());

    let mut model =
        NemotronDiarizationModel::new(env_path("MEETILY_NEMOTRON_MODEL"), 8, 0.5).expect("load Nemotron model");
    model.enable_live_streaming().expect("live profile");
    model.feed(&vec![0.0; 2 * SAMPLE_RATE as usize]).expect("warm-up");
    model.reset_streaming_state();

    let mut run = Run::start();
    let mut segments = Vec::new();
    let began = Instant::now();
    for (index, window) in input.system[start..end].chunks(WINDOW).enumerate() {
        let due = Duration::from_secs_f64((index * WINDOW) as f64 / SAMPLE_RATE);
        std::thread::sleep(due.saturating_sub(began.elapsed()));
        let call = Instant::now();
        segments.extend(model.feed(window).expect("feed"));
        let elapsed = call.elapsed();
        // Most windows are only buffered (microseconds); count the ones that ran the model.
        if elapsed > Duration::from_millis(1) {
            run.record(0.0, elapsed, "");
        }
    }
    run.audio_s = (end - start) as f64 / SAMPLE_RATE;
    run.report("nemotron-live");
    report_gpu_memory("nemotron-live");
    // The live worker flushes when recording stops; do the same (untimed) so the dump is complete.
    segments.extend(model.flush().expect("flush"));
    dump_segments(&[(
        "system",
        segments
            .iter()
            .map(|s| [s.start as f64 / SAMPLE_RATE, s.end as f64 / SAMPLE_RATE, s.speaker_id as f64])
            .collect(),
    )]);
}

/// Post-call speaker detection as `diarize_meeting` runs it with Nemotron: one model for the
/// whole microphone track, a state reset, then the whole system track. Loading the model
/// (which includes checking its SHA-256) is timed separately.
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR and MEETILY_NEMOTRON_MODEL"]
fn nemotron_offline() {
    use crate::diarization::nemotron::NemotronDiarizationModel;

    let input = Input::load();
    let loading = Instant::now();
    let mut model =
        NemotronDiarizationModel::new(env_path("MEETILY_NEMOTRON_MODEL"), 8, 0.5).expect("load Nemotron model");
    println!("PERF nemotron-load s={:.2}", loading.elapsed().as_secs_f64());

    let mut run = Run::start();
    let mut tracks = Vec::new();
    for (track, samples) in [("mic", &input.mic), ("system", &input.system)] {
        model.reset_streaming_state();
        let call = Instant::now();
        let result = model.diarize(samples, SAMPLE_RATE as u32).expect("diarize");
        let elapsed = call.elapsed();
        let audio_s = samples.len() as f64 / SAMPLE_RATE;
        println!(
            "PERF nemotron-offline track={track} audio_s={audio_s:.1} s={:.2} segments={} speakers={}",
            elapsed.as_secs_f64(),
            result.segments.len(),
            result.num_speakers,
        );
        run.record(audio_s, elapsed, "");
        tracks.push((track, result.segments.iter().map(|s| [s.start as f64, s.end as f64, s.speaker as f64]).collect()));
    }
    run.report("nemotron-offline");
    report_gpu_memory("nemotron-offline");
    dump_segments(&tracks);
}
