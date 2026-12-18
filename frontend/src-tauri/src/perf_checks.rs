//! Ignored timing checks that run the real engines over recorded speech segments.
//!
//! They exist to compare engine settings on one machine, not to assert anything in CI.
//! Input: a directory (`MEETILY_PERF_AUDIO_DIR`) holding `mic.f32` and `system.f32`
//! (raw 16 kHz mono f32le) and `segments.json` (`[{"start": s, "end": s, "track": "mic"|"system"}]`).
//!
//! Optional: `MEETILY_PERF_LIMIT` (first N segments), `MEETILY_PERF_PACE_MS` (idle time after
//! each call, to mimic a live meeting; idle CPU from spinning threads then shows up in `cpu_s`),
//! `MEETILY_PERF_NEMOTRON_SECONDS` (length of the live speaker-detection run, default 60).
//!
//! ```text
//! cargo test --release --lib perf_checks::parakeet -- --ignored --nocapture
//! cargo test --release --lib perf_checks::whisper  -- --ignored --nocapture
//! cargo test --release --lib perf_checks::nemotron -- --ignored --nocapture
//! ```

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
    for segment in &input.segments {
        let samples = input.samples(segment);
        let call = Instant::now();
        let result = model.transcribe_samples(samples, None).expect("transcribe");
        run.record(segment.end - segment.start, call.elapsed(), &result.text);
        std::thread::sleep(input.pace);
    }
    run.report("parakeet");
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
    let began = Instant::now();
    for (index, window) in input.system[start..end].chunks(WINDOW).enumerate() {
        let due = Duration::from_secs_f64((index * WINDOW) as f64 / SAMPLE_RATE);
        std::thread::sleep(due.saturating_sub(began.elapsed()));
        let call = Instant::now();
        model.feed(window).expect("feed");
        let elapsed = call.elapsed();
        // Most windows are only buffered; count the ones that ran the model.
        if elapsed > Duration::from_millis(5) {
            run.record(0.0, elapsed, "");
        }
    }
    run.audio_s = (end - start) as f64 / SAMPLE_RATE;
    run.report("nemotron-live");
}
