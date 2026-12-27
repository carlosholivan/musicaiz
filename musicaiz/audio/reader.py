"""Reads the samples of a recording and changes how many there are per second."""

from __future__ import annotations

import ipaddress
import re
import socket
import tempfile
import urllib.error
import urllib.request
import wave
from math import gcd
from pathlib import Path
from typing import Tuple, Union
from urllib.parse import unquote, urlsplit

import numpy as np

from musicaiz._optional import LazyModule

soundfile = LazyModule("soundfile", "audio")

EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".aif", ".aiff")
TYPES = {
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/vnd.wave": ".wav", "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3", "audio/flac": ".flac", "audio/x-flac": ".flac", "audio/ogg": ".ogg", "application/ogg": ".ogg",
    "audio/opus": ".opus", "audio/aiff": ".aif", "audio/x-aiff": ".aif",
}
MAX_DOWNLOAD = 300 * 2 ** 20  # bytes
ZEROS = 32  # zero crossings of the filter at each side. More is more precise, and slower


def _read_wav(file: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(file), "rb") as f:
        width, channels, sample_rate = f.getsampwidth(), f.getnchannels(), f.getframerate()
        contents = f.readframes(f.getnframes())
    contents = contents[:len(contents) // (width * channels) * width * channels]  # a file can be cut
    if width == 1:
        x = np.frombuffer(contents, np.uint8).astype(np.float32) / 128 - 1
    elif width == 3:
        parts = np.frombuffer(contents, np.uint8).reshape(-1, 3)
        x = np.zeros((len(parts), 4), np.uint8)
        x[:, 1:] = parts
        x = x.view("<i4")[:, 0].astype(np.float32) / 2 ** 31
    else:
        x = np.frombuffer(contents, f"<i{width}").astype(np.float32) / 2 ** (8 * width - 1)
    return x.reshape(-1, channels), sample_rate


def is_link(file: Union[str, Path]) -> bool:
    return isinstance(file, str) and file.lower().startswith(("http://", "https://"))


def _check_address(url: str) -> None:
    """Only the internet: not this computer, nor the others of its network."""
    if not is_link(url):
        raise ValueError(f"'{url}' is not an http or https link.")
    host = urlsplit(url).hostname or ""
    try:
        found = [entry[4][0] for entry in socket.getaddrinfo(host, None)]
    except OSError:  # behind a proxy, which is the one that looks for the name
        found = []
    if host.lower() == "localhost" or not all(ipaddress.ip_address(a.partition("%")[0]).is_global for a in found):
        raise ValueError(f"'{host}' is not an address of the internet.")


class _OnlyPublic(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_address(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_audio(url: str, folder: Union[str, Path], only_public: bool = False) -> Path:
    """
    Saves the recording of a link in a folder. The link has to be the one of the file, and not of a page that plays it.

    With ``only_public``, the links to this computer and to its network are not opened.
    """
    if only_public:
        _check_address(url)
    opener = urllib.request.build_opener(*([_OnlyPublic] if only_public else []))
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "musicaiz"}), timeout=60) as response:
            kind = response.headers.get_content_type()
            name = Path(unquote(urlsplit(url).path)).name
            suffix = Path(name).suffix.lower()
            if kind.startswith("text/") or (suffix not in EXTENSIONS and kind not in TYPES):
                raise ValueError(
                    f"'{url}' is not a recording, but {kind}. Use the direct link to a WAV, MP3, FLAC or OGG file, "
                    "and not the one of the page that plays it."
                )
            if suffix not in EXTENSIONS:
                name, suffix = Path(name).stem, TYPES[kind]
            stem = re.sub(r"[^\w.-]+", "_", name[:-len(suffix)] if name.lower().endswith(suffix) else name).strip("._")
            file = Path(folder) / f"{stem[:80] or 'recording'}{suffix}"
            size = 0
            with open(file, "wb") as f:
                while True:
                    part = response.read(1 << 20)
                    if not part:
                        break
                    size += len(part)
                    if size > MAX_DOWNLOAD:
                        raise ValueError(f"The recording has more than {MAX_DOWNLOAD >> 20} MB. Download it yourself and use the file.")
                    f.write(part)
    except urllib.error.URLError as error:
        reason = str(getattr(error, "reason", error)).rstrip(".")
        if getattr(error, "code", None) == 429:
            wait = error.headers.get("Retry-After", "")
            reason = "the site has too many requests" + (f". Try again in {wait} seconds" if wait.isdigit() else "")
        raise ValueError(f"'{url}' cannot be downloaded: {reason}.") from error
    return file


def read_audio(file: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """
    Reads a recording.

    A WAV file of integers needs nothing else. The rest of the formats (MP3, FLAC, OGG...) need the package soundfile,
    which is installed with ``pip install "musicaiz[audio]"``.

    It can also be the direct link to one of those files, which starts with ``https://``. Use only recordings that you
    are allowed to download.

    Returns
    -------

    audio: np.ndarray
        Between -1 and 1 [sample, channel].

    sample_rate: int
    """
    if is_link(file):
        with tempfile.TemporaryDirectory(prefix="musicaiz-") as folder:
            return read_audio(download_audio(str(file), folder))
    file = Path(file)
    if not file.exists():
        raise FileNotFoundError(f"There is no file '{file}'.")
    if file.suffix.lower() == ".wav":
        try:
            return _read_wav(file)
        except (wave.Error, EOFError):
            pass  # it has decimal numbers or it is compressed
    try:
        return soundfile.read(str(file), dtype="float32", always_2d=True)
    except RuntimeError as error:
        raise ValueError(f"'{file.name}' cannot be read. Convert it to WAV, MP3, FLAC or OGG.") from error


def resample(audio: np.ndarray, origin: int, target: int) -> np.ndarray:
    """Changes the samples per second of [sample, channel], with a windowed sinc filter."""
    if origin == target or not len(audio):
        return audio
    factor = gcd(origin, target)
    up, down = target // factor, origin // factor
    # the cut is a little below the highest frequency that both have
    cut = 0.95 * min(1.0, target / origin)
    side = int(np.ceil(ZEROS / cut))
    length = -(-len(audio) * up // down)
    result = np.empty((length, audio.shape[1]), np.float32)
    padded = np.pad(audio, ((side, side + down), (0, 0)))
    for phase in range(min(up, length)):
        # these results are at the same distance of their closest sample, so they share the filter
        first, rest = divmod(phase * down, up)
        distance = np.arange(-side + 1, side + 1) - rest / up
        window = np.i0(10 * np.sqrt(np.maximum(1 - (distance / side) ** 2, 0)))  # of Kaiser
        kernel = np.sinc(cut * distance) * window
        kernel = (kernel / kernel.sum()).astype(np.float32)
        count = len(range(phase, length, up))
        for channel in range(audio.shape[1]):
            seen = np.lib.stride_tricks.sliding_window_view(padded[first + 1:, channel], 2 * side)[::down][:count]
            for start in range(0, count, 1 << 16):
                result[phase + up * start:phase + up * (start + (1 << 16)):up, channel] = seen[start:start + (1 << 16)] @ kernel
    return result
