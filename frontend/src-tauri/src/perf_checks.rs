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
//! comparing runs).
//! GPU memory held by the test process is reported when `nvidia-smi` is available.
//!
//! ```text
//! cargo test --release --lib perf_checks::parakeet_segments -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The other checks: `whisper_segments`, `vad_tracks`, `vad_live`, `nemotron_live`,
//! `nemotron_offline`, `live_replay`. Run one at a time (`--test-threads=1`): CPU time is measured
//! for the whole process, so checks running side by side would count each other's work.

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

/// Speech detection (Silero VAD) over each whole track, as the post-call pass runs it: 2000 ms
/// redemption, thresholds 0.20/0.10 for the microphone and 0.50/0.35 for system audio.
#[test]
#[ignore = "Timing check: needs MEETILY_PERF_AUDIO_DIR"]
fn vad_tracks() {
    let input = Input::load();
    let mut run = Run::start();
    let mut tracks = Vec::new();
    for (track, samples, positive, negative) in [("mic", &input.mic, 0.20, 0.10), ("system", &input.system, 0.50, 0.35)] {
        let call = Instant::now();
        let segments =
            crate::audio::vad::get_speech_chunks_with_thresholds_and_progress(samples, 2000, positive, negative, |_, _| true)
                .expect("VAD");
        let elapsed = call.elapsed();
        let audio_s = samples.len() as f64 / SAMPLE_RATE;
        println!("PERF vad track={track} audio_s={audio_s:.1} s={:.2} segments={}", elapsed.as_secs_f64(), segments.len());
        run.record(audio_s, elapsed, "");
        tracks.push((track, speech_rows(&segments)));
    }
    run.report("vad");
    dump_segments(&tracks);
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
