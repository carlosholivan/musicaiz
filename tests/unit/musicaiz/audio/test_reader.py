import http.server
import threading
import wave

import numpy as np
import pytest

from musicaiz.audio import read_audio, reader


@pytest.fixture
def site(monkeypatch):
    """A site with a recording, a page and links that go to other places."""
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.partition("?")[0]
            if path == "/moved":
                self.send_response(302)
                self.send_header("Location", "/a%20take.wav")
                self.end_headers()
                return
            if path == "/busy.wav":
                self.send_response(429)
                self.send_header("Retry-After", "600")
                self.end_headers()
                return
            found = path in ("/a%20take.wav", "/listen", "/download")
            self.send_response(200 if found else 404)
            self.send_header("Content-Type", "text/html" if path == "/listen" else "audio/wav")
            self.end_headers()
            if path in ("/a%20take.wav", "/download"):
                with wave.open(self.wfile, "wb") as f:
                    f.setparams((1, 2, 8000, 800, "NONE", None))
                    f.writeframes(np.full(800, 8192, np.int16).tobytes())

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("path", ["/a%20take.wav", "/a%20take.wav?key=1", "/download", "/moved"])
def test_reads_a_link(site, path):
    audio, sample_rate = read_audio(site + path)
    assert (audio.shape, sample_rate) == ((800, 1), 8000)
    assert np.allclose(audio, 0.25)


def test_the_file_has_a_safe_name(site, tmp_path):
    assert reader.download_audio(site + "/a%20take.wav", tmp_path) == tmp_path / "a_take.wav"
    assert reader.download_audio(site + "/download", tmp_path) == tmp_path / "download.wav"


def test_links_that_are_not_recordings(site):
    with pytest.raises(ValueError, match="not a recording"):
        read_audio(site + "/listen")
    with pytest.raises(ValueError, match="cannot be downloaded"):
        read_audio(site + "/nothing.wav")
    with pytest.raises(ValueError, match="Try again in 600 seconds"):
        read_audio(site + "/busy.wav")


def test_too_long(site, tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "MAX_DOWNLOAD", 1000)
    with pytest.raises(ValueError, match="more than"):
        reader.download_audio(site + "/download", tmp_path)


@pytest.mark.parametrize("url", ["http://127.0.0.1/a.wav", "http://localhost/a.wav", "http://192.168.1.1/a.wav", "http://[::1]/a.wav"])
def test_only_public(tmp_path, url):
    with pytest.raises(ValueError, match="not an address of the internet"):
        reader.download_audio(url, tmp_path, only_public=True)


def test_only_public_in_the_links_that_move(site, tmp_path, monkeypatch):
    check = reader._check_address
    monkeypatch.setattr(reader, "_check_address", lambda url: None if url.endswith("/moved") else check(url))
    with pytest.raises(ValueError, match="not an address of the internet"):
        reader.download_audio(site + "/moved", tmp_path, only_public=True)
