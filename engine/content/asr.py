"""
Chép lời (mặc định tiếng Việt, CONTENT_ASR_LANGUAGE) bằng faster-whisper (CTranslate2, không cần torch).
Model mặc định Systran/faster-whisper-small, int8, beam 1, VAD; tải về volume /models lần đầu, pin revision.
"""
from __future__ import annotations

import logging
import time
import wave
from pathlib import Path

import numpy as np

from engine.content.check import Segment

log = logging.getLogger("koc_content.asr")

# Tên ngắn → repo HF. Tên khác: truyền thẳng repo id (vd "org/faster-whisper-xxx"). Revision pin qua env.
MODEL_REPOS = {"small": "Systran/faster-whisper-small",
               "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo"}


class Transcriber:

    def __init__(self, model: str, revision: str | None, cache_dir: str, threads: int, language: str | None = "vi"):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        repo = MODEL_REPOS.get(model, model)
        path = snapshot_download(repo, revision=revision, cache_dir=cache_dir,
                                 allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*",
                                                 "preprocessor_config.json"])
        self.version = f"{repo}@{Path(path).name}"   # snapshots/<commit>
        self.language = language                       # None = Whisper tự nhận ngôn ngữ
        self.model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=threads)
        log.info("ASR sẵn sàng: %s", self.version)

    def transcribe(self, audio: Path, deadline: float) -> list[Segment]:
        # Truyền mảng float32 16 kHz (ffmpeg đã tách sẵn) thay vì đường dẫn: không phụ thuộc PyAV giải mã
        segments, _info = self.model.transcribe(read_wav(audio), language=self.language, beam_size=1, vad_filter=True,
                                                condition_on_previous_text=False)
        out: list[Segment] = []
        for s in segments:  # generator: giải mã dần, kiểm deadline giữa các đoạn
            out.append(Segment(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip()))
            if time.monotonic() > deadline:
                raise TimeoutError("timeout")
        return out


def read_wav(path: Path) -> np.ndarray:
    """WAV PCM 16-bit mono 16 kHz (do media.extract_audio tạo) → float32 [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != 16000:
            raise ValueError("audio phải là PCM 16-bit mono 16 kHz")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0
