//! One ONNX Runtime per process for the speech, VAD and speaker models.
//!
//! Windows: one packaged runtime for CPU speech models and DirectML diarization.
//! Do not search PATH or accept an environment-selected DLL for the desktop app.
//!
//! Linux with the `onnx-cuda` feature: the runtime is loaded at run time, from `ORT_DYLIB_PATH`
//! if set, otherwise `libonnxruntime.so.1` next to the executable (where `build-linux-cuda.sh
//! install` puts the pinned runtime) or from the system, so that the speaker model can use its CUDA
//! provider. Sessions fall back to
//! the CPU provider when CUDA is unavailable. Without a runtime, recording cannot start. Other
//! builds link ONNX Runtime statically and need no set-up.

pub const START_ERROR_CODE: &str = "TRANSCRIPTION_RUNTIME_INITIALIZATION_FAILED";

#[derive(Debug, thiserror::Error)]
#[error("Speech recognition could not initialize: {0}")]
pub struct InitializationError(#[source] pub anyhow::Error);

#[cfg(windows)]
static RUNTIME_PATH: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
#[cfg(windows)]
static INITIALIZED: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
#[cfg(windows)]
static DIRECTML: std::sync::OnceLock<libloading::Library> = std::sync::OnceLock::new();

#[cfg(windows)]
pub fn initialize<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    use tauri::Manager;
    if let Ok(path) = app.path().resolve("binaries/onnxruntime/onnxruntime.dll", tauri::path::BaseDirectory::Resource) {
        let _ = RUNTIME_PATH.set(path);
    }
    if let Err(error) = ensure_available() {
        log::error!("Bundled ONNX Runtime unavailable: {error}");
    }
}

pub fn ensure_available() -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        let initialized = INITIALIZED.get_or_init(|| {
            let path = RUNTIME_PATH.get_or_init(|| {
                #[cfg(test)]
                { std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("binaries/onnxruntime/onnxruntime.dll") }
                #[cfg(not(test))]
                { std::env::current_exe().unwrap_or_default().with_file_name("binaries").join("onnxruntime/onnxruntime.dll") }
            });
            initialize_library(path)
        });
        initialized.as_ref().map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    #[cfg(all(target_os = "linux", feature = "onnx-cuda"))]
    {
        static INITIALIZED: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
        INITIALIZED.get_or_init(linux::initialize).as_ref().map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "onnx-cuda"))]
mod linux {
    /// Soname of a system-wide ONNX Runtime, as installed by distribution packages.
    const SYSTEM_LIBRARY: &str = "libonnxruntime.so.1";

    /// Keeps the checked library loaded for the life of the process; ort opens it again by path.
    static LIBRARY: std::sync::OnceLock<libloading::Library> = std::sync::OnceLock::new();

    pub(super) fn initialize() -> Result<(), String> {
        let path = resolve(
            &std::env::var("ORT_DYLIB_PATH").ok().filter(|path| !path.is_empty()).unwrap_or_else(|| SYSTEM_LIBRARY.to_owned()),
        );
        let (library, version) = check_library(&path)?;
        let _ = LIBRARY.set(library);
        // ort panics instead of returning an error when its loader fails; the check above makes
        // that unlikely, and catching it keeps a broken runtime a recoverable start error.
        let committed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ort::init_from(path.clone()).with_telemetry(false).commit()
        }))
        .map_err(|_| format!("ONNX Runtime {version} ({path}) failed to initialize"))?
        .map_err(|error| error.to_string())?;
        if !committed {
            return Err("An ONNX environment was initialized before the runtime was loaded. Restart Meetily.".into());
        }
        log::info!("Loaded ONNX Runtime {version} from {path}");
        Ok(())
    }

    /// The file ort will open for `path`: like ort, prefer a relative path next to the executable,
    /// otherwise leave it to the dynamic loader. Checking and loading then use the same file.
    fn resolve(path: &str) -> String {
        if std::path::Path::new(path).is_absolute() {
            return path.to_owned();
        }
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.join(path)))
            .filter(|candidate| candidate.exists())
            .map_or_else(|| path.to_owned(), |candidate| candidate.to_string_lossy().into_owned())
    }

    /// Load the library and read its version without going through ort's loader.
    pub(super) fn check_library(path: &str) -> Result<(libloading::Library, String), String> {
        // SAFETY: this is the library ort is about to load; loading runs its initializers. The
        // symbol and the version string are used only while `library` is alive.
        let library = unsafe { libloading::Library::new(path) }.map_err(|error| {
            format!("Cannot load ONNX Runtime ({path}): {error}. Reinstall Meetily with its ONNX Runtime or set ORT_DYLIB_PATH, then restart Meetily.")
        })?;
        let version = unsafe {
            let get_api_base = library
                .get::<unsafe extern "system" fn() -> *const ort::sys::OrtApiBase>(b"OrtGetApiBase\0")
                .map_err(|error| format!("{path} is not an ONNX Runtime library: {error}"))?;
            let base = get_api_base();
            if base.is_null() {
                return Err(format!("{path} returned no ONNX Runtime API"));
            }
            let version = ((*base).GetVersionString)();
            if version.is_null() {
                return Err(format!("{path} reports no ONNX Runtime version"));
            }
            std::ffi::CStr::from_ptr(version).to_string_lossy().into_owned()
        };
        if !supported(&version) {
            return Err(format!("ONNX Runtime {version} ({path}) is not supported; 1.{} or a newer 1.x is needed", ort::MINOR_VERSION));
        }
        Ok((library, version))
    }

    /// ort 2.0.0-rc.10 needs ONNX Runtime 1.x from `ort::MINOR_VERSION` (22) on.
    fn supported(version: &str) -> bool {
        let mut numbers = version.split('.').map(|number| number.parse::<u32>().unwrap_or(0));
        let (major, minor) = (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0));
        major == 1 && minor >= ort::MINOR_VERSION
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn a_runtime_next_to_the_executable_is_preferred() {
            let name = format!("libonnxruntime-resolve-test-{}.so", std::process::id());
            let beside = std::env::current_exe().unwrap().with_file_name(&name);
            std::fs::write(&beside, b"").unwrap();
            let resolved = super::resolve(&name);
            std::fs::remove_file(&beside).unwrap();
            assert_eq!(resolved, beside.to_string_lossy());
            assert_eq!(super::resolve("libonnxruntime-absent.so.1"), "libonnxruntime-absent.so.1");
            assert_eq!(super::resolve("/opt/x/libonnxruntime.so.1"), "/opt/x/libonnxruntime.so.1");
        }

        #[test]
        fn only_supported_runtime_versions_are_accepted() {
            assert!(super::supported("1.22.0") && super::supported("1.32.0"));
            assert!(!super::supported("1.21.1") && !super::supported("2.0.0") && !super::supported("garbage"));
        }


        #[test]
        fn missing_library_is_a_recoverable_error() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("libonnxruntime.so");
            let error = super::check_library(path.to_str().unwrap()).err().unwrap();
            assert!(error.contains("Cannot load ONNX Runtime"), "{error}");
        }

        #[test]
        fn a_library_without_the_runtime_api_is_rejected() {
            let error = super::check_library("libc.so.6").err().unwrap();
            assert!(error.contains("is not an ONNX Runtime library"), "{error}");
        }
    }
}

#[cfg(windows)]
fn initialize_library(path: &std::path::Path) -> Result<(), String> {
    if !path.is_absolute() || !path.is_file() {
        return Err("The bundled ONNX Runtime is missing. Repair or reinstall Meetily, then restart it.".into());
    }
    // Preflight OS loading and the expected export as a Result, so a missing
    // dependency does not trigger ort's panic-based dynamic-loader failure.
    // SAFETY: the build/package validator pins this app-owned native library;
    // no function or pointer is used after the handle is dropped. ort retains
    // its own handle when init_from succeeds.
    // Keep the app-owned DirectML dependency loaded by absolute path for the
    // lifetime of ORT. Never resolve a different DirectML.dll from PATH.
    let directml_path = path.with_file_name("DirectML.dll");
    if directml_path.is_file() && DIRECTML.get().is_none() {
        match unsafe { libloading::Library::new(&directml_path) } {
            Ok(library) => { let _ = DIRECTML.set(library); }
            Err(error) => log::warn!("DirectML unavailable; speech models can use CPU: {error}"),
        }
    }
    let library = unsafe { libloading::Library::new(path) }
        .map_err(|error| format!("Cannot load bundled ONNX Runtime: {error}. Repair/reinstall and restart Meetily."))?;
    unsafe { library.get::<unsafe extern "system" fn() -> *const std::ffi::c_void>(b"OrtGetApiBase\0") }
        .map_err(|error| format!("Invalid bundled ONNX Runtime: {error}"))?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ort::init_from(path.to_string_lossy().into_owned()).with_telemetry(false).commit()
    })).map_err(|_| "ONNX Runtime initialization failed. Repair/reinstall and restart Meetily.".to_string())?
        .map_err(|error| error.to_string())?;
    if !result {
        return Err("An ONNX environment was initialized before the bundled runtime. Restart Meetily.".into());
    }
    log::info!("Initialized verified bundled Windows ONNX Runtime");
    Ok(())
}

#[tauri::command]
pub async fn check_transcription_runtime() -> Result<(), String> {
    let diagnostic = crate::diagnostics::Span::start(crate::diagnostics::Stage::RuntimeCheck);
    let result = ensure_available().map_err(|error| format!("{START_ERROR_CODE}: {error}"));
    diagnostic.result(&result);
    result
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Requires MEETILY_PARAKEET_TEST_MODEL and MEETILY_NEMOTRON_WAV"]
    fn directml_runtime_preserves_cpu_vad_and_parakeet() {
        ensure_available().unwrap();
        let path = std::env::var("MEETILY_PARAKEET_TEST_MODEL").expect("Set Parakeet model directory");
        let wav = std::env::var("MEETILY_NEMOTRON_WAV").expect("Set speech WAV");
        let (mut audio, rate) = crate::diarization::dsp::read_wav(std::path::Path::new(&wav)).unwrap();
        assert_eq!(rate, 16000);
        audio.truncate(16000 * 16);
        let mut vad = crate::audio::vad::ContinuousVadProcessor::new(16000, 800).unwrap();
        let mut segments = vad.process_audio(&audio).unwrap();
        segments.extend(vad.flush().unwrap());
        assert!(!segments.is_empty(), "VAD lost speech under DirectML-enabled runtime");
        let mut model = crate::parakeet_engine::model::ParakeetModel::new(path, true).unwrap();
        let result = model.transcribe_samples(audio, None).unwrap();
        assert!(result.text.to_lowercase().contains("meeting"), "Unexpected Parakeet output: {}", result.text);
        println!("CPU VAD and Parakeet passed: {}", result.text);
    }
    #[test]
    fn missing_runtime_is_a_recoverable_error() {
        let dir = tempfile::tempdir().unwrap();
        assert!(initialize_library(&dir.path().join("onnxruntime.dll")).unwrap_err().contains("missing"));
    }
    #[test]
    fn bundled_runtime_initialization_is_shared_and_idempotent() {
        ensure_available().unwrap();
        ensure_available().unwrap();
        assert!(ort::session::Session::builder().is_ok());
    }

    #[test]
    fn bundled_diarization_models_run_with_shared_runtime() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/diarization");
        let mut models = crate::diarization::models::DiarizationModels::load(&path).unwrap();
        let waveform: Vec<f32> = (0..160_000).map(|sample| (sample as f32 * 0.07).sin() * 0.01).collect();
        assert!(!models.segment_window(&waveform).unwrap().is_empty());
        let embedding = models.embed(&waveform[..48_000]).unwrap();
        assert_eq!(embedding.len(), 128);
        assert!(embedding.iter().all(|value| value.is_finite()));
    }

    #[tokio::test]
    async fn failed_runtime_does_not_create_recording_storage() {
        const SCENARIO: &str = "MEETILY_TEST_MISSING_ONNX";
        if std::env::var_os(SCENARIO).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "onnx_runtime::tests::failed_runtime_does_not_create_recording_storage", "--nocapture"])
                .env(SCENARIO, "1").status().unwrap();
            assert!(result.success());
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        RUNTIME_PATH.set(dir.path().join("missing/onnxruntime.dll")).unwrap();
        let recordings = dir.path().join("recordings");
        let mut manager = crate::audio::recording_manager::RecordingManager::new();
        manager.set_recordings_folder(recordings.clone());
        manager.set_meeting_name(Some("Startup failure test".into()));
        let result = manager.start_recording(None, None, true, None).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().downcast_ref::<InitializationError>().is_some());
        assert!(!recordings.exists());
        assert!(!manager.get_state().is_recording());
    }
}
