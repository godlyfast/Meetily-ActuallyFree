# Silero VAD: one thread per session

This directory vendors `silero` from https://github.com/emotechlab/silero-rs at commit
`26a646003cd8532ae2dde424ccdab1b6cdf5d7b0` (the `rev = "26a6460"` that
`frontend/src-tauri/Cargo.toml` names). The workspace `Cargo.toml` patches that git source to this
path.

Kept from upstream unchanged: `src/`, `models/silero_vad.onnx` (SHA-256
`a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28`), `LICENSE`, `README.md`.
Left out: `benches/`, `tests/`, `example/`, `scripts/`, and `[dev-dependencies]`/`[[bench]]` in
`Cargo.toml`, so this crate's own tests do not build here.

## The change

`VadSession::new_from_bytes` built every session with 4 intra-op threads and ONNX Runtime's
default spinning. It now uses 1 thread with spinning off (`src/lib.rs`, marked "Meetily").

A Silero step takes about 1 ms, but the live pipeline runs one session per track and feeds each
every 30 ms, so the idle pool threads spun between steps without pause. Measured with
`perf_checks::vad_live` (both live sessions, 50 ms windows in real time, 30 s of a real meeting):

| Session | CPU-seconds per 30 s | call p50 / max | segments |
|---|---|---|---|
| 4 threads, spinning (upstream) | 180 | 1 / 17 ms | 12 |
| 1 thread | 0.45 | 1 / 14 ms | 12, identical |

Post-call (`perf_checks::vad_tracks`, 24 minutes, both tracks): 37 → 9.4 CPU-seconds, wall time
9.2 → 9.4 s, byte-identical segments.
