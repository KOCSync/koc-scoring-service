"""
Benchmark duyệt content trên VPS AI (chạy TRONG container worker để đúng cpus/mem):

  docker compose run --rm --entrypoint python koc-content-worker -m scripts.benchmark_content \\
      /bench/v1.mp4 /bench/v2.mp4 --ref /bench/v1.txt --ref /bench/v2.txt

(mount thư mục video vào /bench bằng `-v /opt/koc-ai/bench:/bench:ro`). In mỗi video: độ dài, thời gian ffmpeg / ASR,
tỉ lệ xử lý / thời lượng (mục tiêu <= 2.0), RAM đỉnh, WER (nếu có transcript gõ tay cùng thứ tự).
So sánh model: --asr Systran/faster-whisper-small hoặc repo PhoWhisper-small đã convert CTranslate2.
"""
from __future__ import annotations

import argparse
import resource
import tempfile
import time
from pathlib import Path

from app.content_config import load_content_settings
from engine.content import media
from engine.content.asr import Transcriber
from engine.content.normalize import norm, strip_accents


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref).split(), norm(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--ref", action="append", default=[], help="transcript gõ tay, cùng thứ tự với videos")
    ap.add_argument("--asr", default=None, help="model / repo ASR (mặc định CONTENT_ASR_MODEL)")
    ap.add_argument("--revision", default=None)
    args = ap.parse_args()

    cfg = load_content_settings()
    t = time.monotonic()
    asr = Transcriber(args.asr or cfg.asr_model, args.revision if args.asr else cfg.asr_revision, cfg.model_dir,
                      cfg.threads)
    print(f"model {asr.version} load {time.monotonic() - t:.1f}s, threads={cfg.threads}")
    print(f"{'video':30} {'dur(s)':>7} {'ffmpeg':>7} {'asr':>7} {'ratio':>6} {'WER':>6} {'WER-bỏ dấu':>10}")
    for i, v in enumerate(args.videos):
        src = Path(v)
        with tempfile.TemporaryDirectory() as tmp:
            dur = media.probe_duration(src)
            t = time.monotonic()
            audio = Path(tmp) / "a.wav"
            media.extract_audio(src, audio)
            t_ff = time.monotonic() - t
            t = time.monotonic()
            segs = asr.transcribe(audio, deadline=time.monotonic() + 3600)
            t_asr = time.monotonic() - t
        hyp = " ".join(s.text for s in segs)
        w = wb = float("nan")
        if i < len(args.ref):
            ref = Path(args.ref[i]).read_text(encoding="utf-8")
            w = wer(ref, hyp)
            wb = wer(strip_accents(norm(ref)), strip_accents(norm(hyp)))
        print(f"{src.name[:30]:30} {dur:7.1f} {t_ff:7.1f} {t_asr:7.1f} {(t_ff + t_asr) / max(dur, 0.1):6.2f} "
              f"{w:6.2f} {wb:10.2f}")
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"RAM đỉnh tiến trình: {peak_mb:.0f} MB (mục tiêu <= 3500)")


if __name__ == "__main__":
    main()
