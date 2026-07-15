# Services Submodule

`services/` contains systemd units for the Linux/Jetson deployment. Native llama.cpp and whisper.cpp servers remain independent units; Zero's Python runtime is managed as one process group by `zero.launcher`.

## Lifecycle Layout

| Unit | Responsibility |
| --- | --- |
| `zero.service` | Runs `python -m zero.launcher`, which creates one child process each for core, audio, TTS, vision capture, and vision inference. |
| `zero-vlm.service` | Runs the llama.cpp chat/VLM server on port `8081`. |
| `zero-embedding.service` | Runs the llama.cpp embedding server on port `8082`. |
| `zero-asr.service` | Runs the whisper.cpp ASR server on port `8083`. |
| `zero-episode-builder.service` | Runs the file-based episode builder separately. |

`zero.service` starts after and requires all three native model-server units. `KillMode=control-group` gives systemd a final guarantee that launcher children are removed when the unit stops.

## Launcher

The launcher starts these modules using the same Python interpreter that runs it:

| Child name | Python module |
| --- | --- |
| `zero-core` | `zero.main` |
| `zero-audio` | `zero.audio.audio_service` |
| `zero-tts` | `zero.audio.tts_service` |
| `zero-vision-service` | `zero.vision.vision_service` |
| `zero-vision-worker` | `zero.vision.vision_worker` |

The ordered child list, shutdown timeout, and log level are configured under `launcher` in `config.json`. All child services read the same file through `ZERO_CONFIG`.

If any child exits unexpectedly, the launcher terminates the rest and exits nonzero. Systemd then restarts the complete Python runtime group. On `SIGTERM` or `SIGINT`, children are terminated in reverse startup order; processes that exceed `launcher.shutdown_timeout_s` are killed.

For targeted diagnosis, select one or more children without changing config:

```bash
python -m zero.launcher --service zero-core
python -m zero.launcher --service zero-vision-service --service zero-vision-worker
```

`--shutdown-timeout-s` overrides the configured shutdown grace period.

## Installation

```bash
cd /home/gabo/zero/services
sudo ./install.sh
sudo systemctl enable --now zero.service
```

The installer disables and removes the five legacy per-process units before copying the current units and reloading systemd. This prevents duplicate gateway, audio, or camera processes after upgrading.

## Runtime Commands

| Unit | Working directory | Command | Restart |
| --- | --- | --- | --- |
| `zero.service` | `/home/gabo` | `/usr/bin/python3 -m zero.launcher` | `on-failure`, 5 seconds |
| `zero-vlm.service` | `/home/gabo/zero` | `llama-server` with the MiniCPM-V model/mmproj | `on-failure`, 5 seconds |
| `zero-embedding.service` | `/home/gabo/zero` | `llama-server --embedding` | `on-failure`, 5 seconds |
| `zero-asr.service` | `/home/gabo/zero` | `whisper-server` | `on-failure`, 2 seconds |
| `zero-episode-builder.service` | `/home/gabo` | `/usr/bin/python3 -m zero.memory.episode_builder --daemon` | `on-failure`, 5 seconds |

The native unit files still contain their executable, model, and port arguments explicitly. Migrating those native server commands to generated units or environment files is separate from the Python launcher lifecycle.

## Logs and Operations

All launcher and child stdout/stderr is captured by `zero.service`:

```bash
journalctl -u zero.service -f
systemctl status zero.service
systemctl restart zero.service
```

The memory HTTP service is not currently part of the launcher or represented by a unit. Run it manually with `python -m zero.memory.memory_service`.
