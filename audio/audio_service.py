#!/usr/bin/env python3
"""Full-duplex audio service wiring and CLI entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import traceback
from pathlib import Path


from ..core.event_types import (
    AUDIO_BARGE_IN_DETECTED,
    AUDIO_PLAY_REQUEST,
    AUDIO_PLAYBACK_CANCELLED,
    AUDIO_PLAYBACK_FINISHED,
    AUDIO_PLAYBACK_STARTED,
    AUDIO_SERVICE_ERROR,
    AUDIO_USER_STARTED_SPEAKING,
    AUDIO_USER_STOPPED_SPEAKING,
    AUDIO_USER_UTTERANCE_FINAL,
    DIALOGUE_ZERO_FINISHED_SPEAKING,
    DIALOGUE_ZERO_STARTED_SPEAKING,
)
from .asr_client import (
    WhisperCppClient,
    extract_text_from_asr_response,
    sanitize_asr_metadata,
)
from .audio_io import (
    AudioFrame,
    FullDuplexAudioIO,
    _resample_1d,
    concatenate_audio,
    convert_to_16k_mono,
    ensure_channels,
    resample_audio,
    simple_lowpass_3tap,
)
from .barge_in import BargeInConfig, BargeInDetector, BargeInEvent
from .echo_cancellation import (
    EchoCanceller,
    NoOpEchoCanceller,
    TenMsFrameAdapter,
    WebRTCEchoCanceller,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
)
from .playback import (
    GatewayEmitter,
    GatewayListener,
    PlaybackJob,
    PlaybackManager,
    playback_event_listener,
    playback_job_from_payload,
    wav_bytes_to_float32,
    wav_file_to_float32,
)
from .vad_segmenter import (
    AudioSegmenter,
    EnergyVAD,
    SileroVAD,
    Utterance,
    pcm16_wav_bytes,
)
from ..memory.sense_store import AudioSenseStore
from .metrics import StageMetrics, metrics_log_loop

PROJECT_ROOT = Path(__file__).resolve().parents[1]
from ..config import get, path


async def sense_cleanup_loop(
    sense_store: AudioSenseStore,
    *,
    interval_s: float,
) -> None:
    interval_s = max(0.01, interval_s)
    while True:
        await asyncio.sleep(interval_s)
        cleanup_task = asyncio.create_task(
            asyncio.to_thread(sense_store.cleanup_expired)
        )
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            await cleanup_task
            raise
        except Exception as exc:
            print(f"[audio_service] sense cleanup failed: {exc!r}")


async def audio_loop(args) -> None:
    metrics = StageMetrics("audio_pipeline")
    queue: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=args.queue_size)
    emitter = GatewayEmitter(
        args.gateway,
        source="audio_service",
        queue_size=getattr(args, "gateway_queue_size", 16),
    )
    listener = GatewayListener(
        args.gateway, pattern=AUDIO_PLAY_REQUEST, source="audio_service"
    )
    asr = WhisperCppClient(args.asr_url, timeout_s=args.asr_timeout)

    sense_store = None
    if args.enable_sense_store:
        try:
            sense_store = AudioSenseStore(
                args.sense_store_root,
                default_ttl_s=args.sense_store_ttl_s,
            )
        except Exception as exc:
            print(f"[audio_service] failed to initialize sense store: {exc!r}")

    if args.vad == "energy":
        vad = EnergyVAD(threshold=args.energy_threshold)
    else:
        vad = SileroVAD(
            model_repo=args.silero_repo, force_reload=args.silero_force_reload
        )

    if args.aec == "webrtc":
        echo_canceller: EchoCanceller = WebRTCEchoCanceller(
            sample_rate=args.model_sample_rate,
            channels=1,
            enable_ns=args.aec_enable_ns,
            enable_agc=args.aec_enable_agc,
            metrics=metrics,
        )
    else:
        echo_canceller = NoOpEchoCanceller()

    barge_in = BargeInDetector(
        vad,
        config=BargeInConfig(
            enabled=args.enable_barge_in,
            speech_threshold=args.barge_in_threshold,
            trigger_ms=args.barge_in_trigger_ms,
            cooldown_ms=args.barge_in_cooldown_ms,
            frame_ms=args.frame_ms,
            pre_roll_ms=args.barge_in_pre_roll_ms,
            min_rms=args.barge_in_min_rms,
        ),
        echo_canceller=echo_canceller,
    )
    segmenter = AudioSegmenter(
        emitter=emitter,
        asr=asr,
        vad=vad,
        input_sample_rate=args.input_sample_rate,
        model_sample_rate=args.model_sample_rate,
        frame_ms=args.frame_ms,
        pre_roll_ms=args.pre_roll_ms,
        start_threshold=args.start_threshold,
        end_threshold=args.end_threshold,
        start_trigger_ms=args.start_trigger_ms,
        end_silence_ms=args.end_silence_ms,
        min_speech_ms=args.min_speech_ms,
        max_utterance_ms=args.max_utterance_ms,
        language=args.language,
        asr_prompt=args.asr_prompt,
        emit_dialogue=False,
        asr_queue_size=getattr(args, "asr_queue_size", 4),
        sense_store=sense_store,
        save_utterance_audio=args.save_utterance_audio,
        save_transcripts=args.save_transcripts,
        metrics=metrics,
    )
    segmenter.start()
#    sense_cleanup_task = (
#        asyncio.create_task(
#            sense_cleanup_loop(
#                sense_store,
#                interval_s=getattr(
#                    args,
#                    "sense_store_cleanup_interval_s",
#                    60.0,
#                ),
#            ),
#            name="audio-sense-cleanup",
#        )
#        if sense_store is not None
#        else None
#    )
    metrics_interval_s = getattr(args, "metrics_log_interval_s", 0.0)
    metrics_task = (
        asyncio.create_task(
            metrics_log_loop(metrics, interval_s=metrics_interval_s),
            name="audio-metrics-log",
        )
        if metrics_interval_s > 0
        else None
    )

    loop = asyncio.get_running_loop()
    audio_io = FullDuplexAudioIO(
        input_queue=queue,
        loop=loop,
        device=args.device,
        sample_rate=args.input_sample_rate,
        input_channels=args.channels,
        output_channels=args.output_channels,
        block_ms=args.frame_ms,
        playback_gain=args.playback_gain,
        capture_playback_reference=(
            args.enable_barge_in and barge_in.requires_reference
        ),
        metrics=metrics,
    )
    playback = PlaybackManager(
        audio_io=audio_io,
        emitter=emitter,
        max_queue_jobs=getattr(args, "playback_queue_jobs", 16),
        max_queue_bytes=getattr(
            args,
            "playback_queue_bytes",
            32 * 1024 * 1024,
        ),
        max_queue_duration_s=getattr(
            args,
            "playback_queue_duration_s",
            30.0,
        ),
        metrics=metrics,
    )

    async def supervised_playback_run(playback):
        try:
            await playback.run()
        except Exception as exc:
            print("[audio_service] playback task crashed:", repr(exc))
            raise

    playback_task = None
    listener_task = None
    try:
        audio_io.start()
        playback_task = asyncio.create_task(supervised_playback_run(playback))
        listener_task = asyncio.create_task(
            playback_event_listener(
                listener=listener,
                playback=playback,
                output_sample_rate=args.input_sample_rate,
                output_channels=args.output_channels,
            )
        )

        print(
            "[audio_service] started full-duplex "
            f"device={args.device!r} "
            f"input={args.input_sample_rate}Hz/{args.channels}ch "
            f"output={args.output_channels}ch "
            f"model={args.model_sample_rate}Hz "
            f"frame_ms={args.frame_ms} vad={args.vad} "
            f"barge_in={args.enable_barge_in} aec={args.aec}"
        )

        while True:
            frame = await queue.get()
            if audio_io.is_playing and args.enable_barge_in:
                ref_audio = (
                    audio_io.get_recent_playback_reference(frame.captured_at)
                    if barge_in.requires_reference
                    else None
                )
                barge_event = barge_in.process_frame(
                    frame.audio,
                    input_sample_rate=frame.sample_rate,
                    model_sample_rate=args.model_sample_rate,
                    ref_audio=ref_audio,
                    ref_sample_rate=args.input_sample_rate,
                )
                if barge_event is not None:
                    await emitter.emit(
                        AUDIO_BARGE_IN_DETECTED,
                        {
                            "timestamp": barge_event.timestamp,
                            "vad_probability": barge_event.vad_probability,
                            "active_ms": barge_event.active_ms,
                            "rms": barge_event.rms,
                            "metadata": barge_event.metadata,
                        },
                        priority=0.85,
                        ttl_ms=5000,
                    )
                    if args.barge_in_cancel_playback:
                        await playback.cancel_current(reason="barge_in")
                    segmenter._reset()
                continue

            barge_in.reset(clear_pre_roll=False)
            await segmenter.process_frame(frame)
    except Exception:
        print(traceback.format_exc())
    finally:
        try:
            audio_io.stop()
        except Exception as exc:
            print(f"[audio_service] failed to stop audio stream: {exc!r}")
        service_tasks = [
            task
            for task in (playback_task, listener_task)
            if task is not None
        ]
        for task in service_tasks:
            task.cancel()
        if service_tasks:
            await asyncio.gather(*service_tasks, return_exceptions=True)
        await segmenter.close()
        if sense_cleanup_task is not None:
            sense_cleanup_task.cancel()
            await asyncio.gather(
                sense_cleanup_task,
                return_exceptions=True,
            )
        if metrics_task is not None:
            metrics_task.cancel()
            await asyncio.gather(metrics_task, return_exceptions=True)
        await asr.close()
        await emitter.close()
        await listener.close()
        if sense_store is not None:
            await asyncio.to_thread(sense_store.close)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", default=get("services.gateway.ws_url"))
    parser.add_argument("--gateway-queue-size", type=int, default=16)
    parser.add_argument("--metrics-log-interval-s", type=float, default=0.0)
    parser.add_argument("--asr-url", default=get("services.asr.base_url"))
    parser.add_argument("--asr-timeout", type=float, default=get("services.asr.timeout_s"))
    parser.add_argument("--asr-queue-size", type=int, default=get("audio.asr_queue_size"))
    parser.add_argument("--device", default=get("hardware.audio_device"))
    parser.add_argument("--input-sample-rate", type=int, default=get("audio.input_sample_rate"))
    parser.add_argument("--model-sample-rate", type=int, default=get("audio.model_sample_rate"))
    parser.add_argument("--channels", type=int, default=get("audio.channels"))
    parser.add_argument("--output-channels", type=int, default=get("audio.output_channels"))
    parser.add_argument("--frame-ms", type=int, default=get("audio.frame_ms"))
    parser.add_argument("--queue-size", type=int, default=get("audio.queue_size"))
    parser.add_argument("--playback-gain", type=float, default=get("audio.playback_gain"))
    parser.add_argument("--playback-queue-jobs", type=int, default=get("audio.playback_queue_jobs"))
    parser.add_argument(
        "--playback-queue-bytes",
        type=int,
        default=32 * 1024 * 1024,
    )
    parser.add_argument(
        "--playback-queue-duration-s",
        type=float,
        default=30.0,
    )
    parser.add_argument("--enable-barge-in", action="store_true", default=get("audio.barge_in.enabled"))
    parser.add_argument(
        "--barge-in-cancel-playback", action="store_true", default=False
    )
    parser.add_argument("--barge-in-threshold", type=float, default=get("audio.barge_in.threshold"))
    parser.add_argument("--barge-in-trigger-ms", type=int, default=get("audio.barge_in.trigger_ms"))
    parser.add_argument("--barge-in-cooldown-ms", type=int, default=get("audio.barge_in.cooldown_ms"))
    parser.add_argument("--barge-in-pre-roll-ms", type=int, default=get("audio.barge_in.pre_roll_ms"))
    parser.add_argument("--barge-in-min-rms", type=float, default=get("audio.barge_in.min_rms"))
    parser.add_argument("--aec", choices=["none", "webrtc"], default=get("audio.aec"))
    parser.add_argument("--aec-enable-ns", action="store_true", default=False)
    parser.add_argument("--aec-enable-agc", action="store_true", default=False)
    parser.add_argument("--vad", choices=["silero", "energy"], default=get("audio.vad"))
    parser.add_argument("--silero-repo", default=get("models.vad.repository"))
    parser.add_argument("--silero-force-reload", action="store_true")
    parser.add_argument("--energy-threshold", type=float, default=get("audio.energy_threshold"))
    parser.add_argument("--start-threshold", type=float, default=get("audio.start_threshold"))
    parser.add_argument("--end-threshold", type=float, default=get("audio.end_threshold"))
    parser.add_argument("--start-trigger-ms", type=int, default=get("audio.start_trigger_ms"))
    parser.add_argument("--end-silence-ms", type=int, default=get("audio.end_silence_ms"))
    parser.add_argument("--min-speech-ms", type=int, default=get("audio.min_speech_ms"))
    parser.add_argument("--max-utterance-ms", type=int, default=get("audio.max_utterance_ms"))
    parser.add_argument("--pre-roll-ms", type=int, default=get("audio.pre_roll_ms"))
    parser.add_argument("--language", default=get("audio.language"))
    parser.add_argument("--asr-prompt", default=get("audio.prompt"))
    parser.add_argument("--no-dialogue-emit", action="store_true", default=False)
    parser.add_argument("--sense-store-root", default=path("paths.sense_root"))
    parser.add_argument("--enable-sense-store", action="store_true", default=get("audio.enable_sense_store"))
    parser.add_argument("--sense-store-ttl-s", type=float, default=get("audio.sense_store_ttl_s"))
    parser.add_argument(
        "--sense-store-cleanup-interval-s",
        type=float,
        default=60.0,
    )
    parser.add_argument("--save-utterance-audio", action="store_true", default=get("audio.save_utterance_audio"))
    parser.add_argument("--save-transcripts", action="store_true", default=get("audio.save_transcripts"))
    return parser.parse_args()


def main():
    asyncio.run(audio_loop(parse_args()))


if __name__ == "__main__":
    main()
