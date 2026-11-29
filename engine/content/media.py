"""
Tải video an toàn + ffprobe / ffmpeg.

Chống SSRF: chỉ http/https; resolve DNS và từ chối IP private / loopback / link-local / multicast / reserved
(kể cả 169.254.169.254); tự follow redirect tối đa 3 lần, kiểm lại IP mỗi lần; giới hạn dung lượng + timeout.
(Còn rủi ro DNS rebinding giữa lúc kiểm và lúc kết nối — chấp nhận ở giai đoạn 1, worker không có quyền gì
trong mạng nội bộ ngoài postgres.)
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

MAX_REDIRECTS = 3


class InputError(Exception):
    """Lỗi do đầu vào (404, quá lớn, không phải video, URL bị chặn) → job failed ngay, không retry."""


class TransientError(Exception):
    """Lỗi tạm thời (mạng, timeout, 5xx, ffmpeg lỗi bất thường) → retry."""


def url_fingerprint(url: str) -> str:
    """Để log: host + hash, không log URL đầy đủ (có thể chứa token ký)."""
    host = urlsplit(url).hostname or "?"
    return f"{host}#{hashlib.sha256(url.encode()).hexdigest()[:12]}"


def check_url(url: str, resolver=socket.getaddrinfo) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise InputError("chỉ hỗ trợ http/https")
    host = parts.hostname
    if not host:
        raise InputError("URL thiếu host")
    try:
        infos = resolver(host, parts.port or (443 if parts.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise InputError(f"không resolve được host: {e}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved
                or ip.is_unspecified or (ip.version == 6 and ip.ipv4_mapped and not ip.ipv4_mapped.is_global)):
            raise InputError("URL trỏ tới địa chỉ nội bộ — bị chặn")


def download(url: str, dest: Path, max_bytes: int, timeout_sec: float, client: httpx.Client | None = None,
             resolver=socket.getaddrinfo) -> int:
    """Tải về dest, trả số byte. Không tự follow redirect: tự xử lý để kiểm IP mỗi bước."""
    own = client is None
    client = client or httpx.Client(follow_redirects=False, timeout=httpx.Timeout(timeout_sec, connect=10))
    try:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current, resolver)
            try:
                with client.stream("GET", current, headers={"User-Agent": "koc-content-check/1"}) as resp:
                    if resp.is_redirect:
                        loc = resp.headers.get("location")
                        if not loc:
                            raise InputError("redirect thiếu Location")
                        current = urljoin(current, loc)
                        continue
                    if resp.status_code in (404, 410, 401, 403):
                        raise InputError(f"tải video lỗi HTTP {resp.status_code}")
                    if resp.status_code >= 500 or resp.status_code == 429:
                        raise TransientError(f"tải video lỗi HTTP {resp.status_code}")
                    if resp.status_code != 200:
                        raise InputError(f"tải video lỗi HTTP {resp.status_code}")
                    declared = resp.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > max_bytes:
                        raise InputError(f"video lớn hơn {max_bytes // (1024 * 1024)}MB")
                    size = 0
                    with open(dest, "wb") as f:
                        for chunk in resp.iter_bytes(1024 * 256):
                            size += len(chunk)
                            if size > max_bytes:
                                raise InputError(f"video lớn hơn {max_bytes // (1024 * 1024)}MB")
                            f.write(chunk)
                    if size == 0:
                        raise InputError("video rỗng")
                    return size
            except (httpx.TimeoutException, httpx.TransportError) as e:
                raise TransientError(f"tải video lỗi mạng: {type(e).__name__}") from e
        raise InputError("quá nhiều redirect")
    finally:
        if own:
            client.close()


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as e:
        raise TransientError(f"{cmd[0]} quá thời gian") from e
    except FileNotFoundError as e:
        raise TransientError(f"không có {cmd[0]} trong image") from e


def probe_duration(path: Path, timeout: float = 60) -> float:
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], timeout)
    if r.returncode != 0:
        raise InputError("không đọc được file video (ffprobe)")
    return parse_probe(r.stdout)


@dataclass(frozen=True)
class MediaInfo:
    kind: str                 # "video" | "image"
    duration: float | None    # None với ảnh
    mime: str                 # mime gửi Gemini (file tải về không có đuôi)


# Ảnh: ffprobe đọc file không đuôi bằng demuxer *_pipe (không có duration); có đuôi thì image2
_IMAGE_FORMATS = {"image2", "png_pipe", "jpeg_pipe", "webp_pipe", "bmp_pipe"}
_IMAGE_MIME_BY_CODEC = {"png": "image/png", "mjpeg": "image/jpeg", "webp": "image/webp"}


def probe(path: Path, timeout: float = 60) -> MediaInfo:
    """1 lần ffprobe → ảnh hay video, độ dài (video), mime type theo nội dung thật."""
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], timeout)
    if r.returncode != 0:
        raise InputError("không đọc được file (ffprobe)")
    return parse_media(r.stdout)


def parse_media(stdout: bytes | str) -> MediaInfo:
    data = json.loads(stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    names = {n.strip().lower() for n in (fmt.get("format_name") or "").split(",") if n.strip()}
    if names & _IMAGE_FORMATS:
        codec = next((s.get("codec_name") for s in streams if s.get("codec_type") == "video"), None)
        mime = _IMAGE_MIME_BY_CODEC.get(codec or "")
        if mime is None:
            raise InputError(f"định dạng ảnh không hỗ trợ ({codec or 'không rõ'}) — chỉ nhận JPG, PNG, WebP")
        return MediaInfo(kind="image", duration=None, mime=mime)
    return MediaInfo(kind="video", duration=parse_probe(stdout), mime=mime_from_format(fmt.get("format_name")))


def parse_probe(stdout: bytes | str) -> float:
    data = json.loads(stdout or "{}")
    streams = data.get("streams") or []
    if not any(s.get("codec_type") in ("video", "audio") for s in streams):
        raise InputError("file không có luồng video/âm thanh")
    raw = (data.get("format") or {}).get("duration")
    if raw is None:
        raw = next((s.get("duration") for s in streams if s.get("duration")), None)
    try:
        return float(raw)
    except (TypeError, ValueError) as e:
        raise InputError("không đọc được độ dài video") from e


# ffprobe format_name → mime type Gemini nhận. mov và mp4 cùng format_name "mov,mp4,m4a,3gp,3g2,mj2".
_MIME_BY_FORMAT = (("mp4", "video/mp4"), ("mov", "video/mp4"), ("webm", "video/webm"), ("matroska", "video/webm"),
                   ("avi", "video/avi"), ("flv", "video/x-flv"), ("mpeg", "video/mpeg"), ("asf", "video/wmv"))
DEFAULT_MIME = "video/mp4"


def mime_from_format(format_name: str | None) -> str:
    names = {n.strip().lower() for n in (format_name or "").split(",") if n.strip()}
    for key, mime in _MIME_BY_FORMAT:
        if key in names:
            return mime
    return DEFAULT_MIME


def probe_mime(path: Path, timeout: float = 60) -> str:
    """Mime type theo nội dung thật (file tải về không có đuôi). Không đọc được → video/mp4."""
    try:
        r = _run(["ffprobe", "-v", "error", "-show_entries", "format=format_name", "-of", "json", str(path)], timeout)
        if r.returncode != 0:
            return DEFAULT_MIME
        return mime_from_format((json.loads(r.stdout or "{}").get("format") or {}).get("format_name"))
    except (OSError, ValueError, TransientError):
        return DEFAULT_MIME


def has_audio(path: Path, timeout: float = 60) -> bool:
    r = _run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
              "-of", "csv=p=0", str(path)], timeout)
    return r.returncode == 0 and bool(r.stdout.strip())


def extract_audio(src: Path, dst: Path, timeout: float = 300) -> None:
    r = _run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
              "-f", "wav", str(dst)], timeout)
    if r.returncode != 0 or not dst.exists():
        raise TransientError("ffmpeg tách audio lỗi")


def extract_keyframes(src: Path, out_dir: Path, every_sec: float = 3, max_frames: int = 40, long_edge: int = 960,
                      timeout: float = 300) -> list[tuple[float, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = f"scale='if(gt(iw,ih),min({long_edge},iw),-2)':'if(gt(iw,ih),-2,min({long_edge},ih))'"
    r = _run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-vf", f"fps=1/{every_sec},{scale}",
              "-frames:v", str(max_frames), str(out_dir / "f_%03d.jpg")], timeout)
    if r.returncode != 0:
        raise TransientError("ffmpeg tách khung hình lỗi")
    frames = sorted(out_dir.glob("f_*.jpg"))
    return [(i * every_sec, p) for i, p in enumerate(frames)]
