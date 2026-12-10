import base64
import binascii
import hashlib
import wave
from io import BytesIO
from typing import List, Union

import numpy as np
from PIL import Image


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


def _decode_wav(source) -> tuple[np.ndarray, int]:
    """Decode PCM WAV into a mono float32 waveform and its sample rate."""
    with wave.open(source, "rb") as reader:
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        sample_rate = reader.getframerate()
        frame_count = reader.getnframes()
        raw = reader.readframes(frame_count)
    if sample_width == 1:
        samples = (
            np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        extended = np.zeros((packed.shape[0], 4), dtype=np.uint8)
        extended[:, :3] = packed
        extended[:, 3] = np.where((packed[:, 2] & 0x80) != 0, 0xFF, 0x00)
        samples = extended.view("<i4").reshape(-1).astype(np.float32) / 8388608.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate)


def _to_mono(samples, channel_axis: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=channel_axis)
    elif samples.ndim != 1:
        raise ValueError(f"Unsupported decoded audio shape: {samples.shape}")
    return np.ascontiguousarray(samples, dtype=np.float32)


def _decode_with_soundfile(audio_data: bytes):
    import soundfile as sf

    samples, sample_rate = sf.read(BytesIO(audio_data), dtype="float32")
    # soundfile returns (frames, channels).
    return _to_mono(samples, channel_axis=1), int(sample_rate)


def _decode_with_torchaudio(audio_data: bytes):
    import torchaudio

    samples, sample_rate = torchaudio.load(BytesIO(audio_data))
    # torchaudio returns (channels, frames).
    return _to_mono(samples.numpy(), channel_axis=0), int(sample_rate)


def _decode_with_av(audio_data: bytes):
    import av

    chunks = []
    sample_rate = None
    with av.open(BytesIO(audio_data)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp")
        for frame in container.decode(stream):
            sample_rate = frame.sample_rate
            for converted in resampler.resample(frame):
                # Planar float frames are shaped (channels, samples).
                chunks.append(converted.to_ndarray())
    if not chunks or sample_rate is None:
        raise ValueError("PyAV decoded no audio frames")
    return _to_mono(np.concatenate(chunks, axis=1), channel_axis=0), int(sample_rate)


def _decode_with_librosa(audio_data: bytes):
    import librosa

    samples, sample_rate = librosa.load(BytesIO(audio_data), sr=None, mono=False)
    # librosa returns (channels, frames) for multichannel input.
    return _to_mono(samples, channel_axis=0), int(sample_rate)


def _ffprobe_stream_layout(audio_data: bytes):
    import json
    import shutil
    import subprocess

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None, None
    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-of",
            "json",
            "pipe:0",
        ],
        input=audio_data,
        capture_output=True,
        check=True,
    )
    streams = json.loads(probe.stdout or b"{}").get("streams") or []
    if not streams:
        return None, None
    return int(streams[0]["sample_rate"]), int(streams[0]["channels"])


def _decode_with_ffmpeg(audio_data: bytes):
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg executable not found")
    sample_rate, channels = _ffprobe_stream_layout(audio_data)
    command = [ffmpeg, "-nostdin", "-v", "error", "-i", "pipe:0", "-vn"]
    if sample_rate is None or channels is None:
        # Without ffprobe, ask ffmpeg for a known layout instead of guessing.
        sample_rate, channels = 16000, 1
        command += ["-ac", "1", "-ar", str(sample_rate)]
    command += ["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    decoded = subprocess.run(command, input=audio_data, capture_output=True, check=True)
    samples = np.frombuffer(decoded.stdout, dtype="<f4")
    if samples.size == 0:
        raise ValueError("ffmpeg decoded no audio samples")
    samples = samples[: samples.size - samples.size % channels]
    return _to_mono(samples.reshape(-1, channels), channel_axis=1), int(sample_rate)


# Host-side decoders tried in order for non-WAV audio (for example MP3).
_AUDIO_DECODERS = (
    ("soundfile", _decode_with_soundfile),
    ("torchaudio", _decode_with_torchaudio),
    ("av", _decode_with_av),
    ("librosa", _decode_with_librosa),
    ("ffmpeg", _decode_with_ffmpeg),
)


def _decode_audio_bytes(audio_data: bytes) -> tuple[np.ndarray, int]:
    """Decode audio bytes into a mono float32 waveform and its sample rate."""
    try:
        return _decode_wav(BytesIO(audio_data))
    except (wave.Error, EOFError):
        pass

    failures = []
    for name, decoder in _AUDIO_DECODERS:
        try:
            samples, sample_rate = decoder(audio_data)
        except Exception as exc:  # noqa: BLE001 - try the next decoder
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if samples.size == 0 or sample_rate <= 0:
            failures.append(f"{name}: decoded an empty waveform")
            continue
        return samples, sample_rate
    raise ValueError(
        "Unsupported audio format: no decoder succeeded. Install soundfile "
        "(libsndfile >= 1.1 for MP3), torchaudio, av, librosa, or ffmpeg. "
        "Attempts: " + "; ".join(failures)
    )


def resample_audio(waveform: np.ndarray, orig_sr, target_sr: int) -> np.ndarray:
    """Resample a mono waveform from ``orig_sr`` to ``target_sr`` on the host.

    The input is returned unchanged when the rate is unknown or already
    matches. Otherwise the output has ``round(len * target_sr / orig_sr)``
    samples.
    """
    if orig_sr is None or int(orig_sr) == int(target_sr):
        return waveform
    orig_sr, target_sr = int(orig_sr), int(target_sr)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Audio sampling rates must be positive")
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError("resample_audio expects a mono waveform")
    if waveform.size == 0:
        return np.ascontiguousarray(waveform, dtype=np.float32)
    expected = int(round(waveform.shape[0] * target_sr / orig_sr))

    import math

    divisor = math.gcd(orig_sr, target_sr)
    up, down = target_sr // divisor, orig_sr // divisor
    try:
        from scipy.signal import resample_poly

        resampled = resample_poly(waveform, up, down)
    except ImportError:
        try:
            import torch
            import torchaudio.functional as audio_functional

            resampled = audio_functional.resample(
                torch.from_numpy(np.ascontiguousarray(waveform)), orig_sr, target_sr
            ).numpy()
        except ImportError:
            # Band-limited FFT resampling as the dependency-free fallback.
            spectrum = np.fft.rfft(waveform.astype(np.float64))
            keep = expected // 2 + 1
            if keep <= spectrum.shape[0]:
                spectrum = spectrum[:keep]
            else:
                spectrum = np.pad(spectrum, (0, keep - spectrum.shape[0]))
            resampled = np.fft.irfft(spectrum, n=expected) * (
                expected / waveform.shape[0]
            )
    resampled = np.asarray(resampled, dtype=np.float32)
    if resampled.shape[0] > expected:
        resampled = resampled[:expected]
    elif resampled.shape[0] < expected:
        resampled = np.pad(resampled, (0, expected - resampled.shape[0]))
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _load_audio(audio_source, audio_index: int):
    """Return ``(waveform, audio_id, sample_rate)`` for one audio input.

    Predecoded arrays carry no rate, so their sample rate is ``None``.
    """
    if isinstance(audio_source, np.ndarray):
        waveform = np.ascontiguousarray(audio_source, dtype=np.float32)
        return waveform, f"predecoded_audio:{audio_index}:{waveform.shape[0]}", None
    if isinstance(audio_source, str) and audio_source.startswith("data:audio/"):
        try:
            _, encoded = audio_source.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc
        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc
        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        waveform, sample_rate = _decode_audio_bytes(audio_data)
        return waveform, audio_id, sample_rate
    if isinstance(audio_source, str):
        try:
            waveform, sample_rate = _decode_wav(audio_source)
        except (wave.Error, EOFError):
            with open(audio_source, "rb") as file:
                waveform, sample_rate = _decode_audio_bytes(file.read())
        return waveform, audio_source, sample_rate
    raise ValueError("Unsupported audio input type.")


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in [
                "image_url",
                "video_url",
                "audio_url",
                "input_audio",
            ]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []
    audio_sampling_rates = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item.get("type") == "audio_url":
                audio, audio_id, sample_rate = _load_audio(
                    item["audio_url"]["url"], len(audio_urls)
                )
                audios.append(audio)
                audio_urls.append(audio_id)
                audio_sampling_rates.append(sample_rate)
            elif item.get("type") == "input_audio":
                encoded = item["input_audio"]["data"]
                try:
                    audio_data = base64.b64decode(encoded, validate=True)
                except binascii.Error as exc:
                    raise ValueError("Invalid base64 audio data.") from exc
                audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
                audio, sample_rate = _decode_audio_bytes(audio_data)
                audios.append(audio)
                audio_urls.append(audio_id)
                audio_sampling_rates.append(sample_rate)
            else:
                raise NotImplementedError(
                    f"Unsupported multimodal input type: {item.get('type')}"
                )

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
        # Native rate of each entry in "audios"; None when it is unknown.
        "audio_sampling_rates": audio_sampling_rates,
    }
