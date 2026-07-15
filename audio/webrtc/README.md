# Audio WebRTC Native Extension

`audio/webrtc/` contains the optional SWIG/C++ Python extension used by `audio.echo_cancellation.WebRTCEchoCanceller`.

## Configuration

The extension has no config file of its own. Selection of WebRTC AEC is controlled by `audio.aec` in the root `config.json` or the audio service's `--aec` CLI override. Native build paths and ABI flags remain build-time settings.

## Files

| File | Purpose |
| --- | --- |
| `Makefile` | Builds `_webrtc_audio_processing.so` from the SWIG wrapper and C++ adapter. |
| `webrtc_audio_processing.i` | SWIG interface file. |
| `audio_processing_module.h` / `.cpp` | C++ adapter around WebRTC audio processing. |
| `webrtc_audio_processing.py` | Generated Python wrapper. |
| `_webrtc_audio_processing.so` | Built native extension. |
| `test.py` | Minimal import and 10 ms frame smoke test. |

## Build Command

```bash
cd audio/webrtc
make
```

## Build Inputs

| Variable/tool | Expected value |
| --- | --- |
| `SWIG` | `swig` |
| `CXX` | `g++` |
| `python3-config` | Must match the Python ABI that will import the extension. |
| `WEBRTCLIBFILE` | `../webrtc-audio-processing/webrtc/modules/audio_processing/.libs/libwebrtc_audio_processing.a` |

The Makefile compiles with `-fPIC`, `-std=c++11`, WebRTC Linux/POSIX/audio-processing-only defines, Python C flags, and links a shared object with pthread.

Clean generated files with:

```bash
make clean
```

## Runtime Behavior

When `audio_service.py` is run with:

```bash
--aec webrtc
```

`WebRTCEchoCanceller` imports:

```python
from .webrtc.webrtc_audio_processing import AudioProcessingModule
```

It configures audio processing for 16 kHz mono, feeds reverse playback-reference frames, processes microphone frames, and returns cleaned float32 audio.

If import or construction fails, `WebRTCEchoCanceller` raises a runtime error instructing the caller to install/build bindings or use `--aec none`.

## Command-Line Arguments

This directory has no argparse CLI.

`audio_service.py` controls use of this extension with:

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--aec` | `none`, `webrtc`; default `none` | Selects no-op or WebRTC echo cancellation. |
| `--aec-enable-ns` | flag, default off | Enables WebRTC noise suppression. |
| `--aec-enable-agc` | flag, default off | Enables WebRTC automatic gain control. |

## Endpoints

None.

## Emitted Events

None directly. When used by `audio_service.py`, echo-cancelled frames can affect `audio.barge_in_detected` and utterance segmentation decisions.

## Subscribed Events

None.
