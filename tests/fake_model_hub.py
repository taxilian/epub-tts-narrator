"""A stand-in for Hugging Face, git and uv, for ``test_renderer_model_downloads``: small files, on this machine only.

Run as a program it is ``model_install`` with these stand-ins, which is what the tests' ``Downloads`` starts.
"""

from dataclasses import replace
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

from epub_tts_narrator.renderer import local_designers, model_install
from epub_tts_narrator.renderer.local_designers import CHANGERS, SPECS, Part

REVISION = "a" * 40
MODULE = "stand_in_model.py"


def content(repo, name, size=200_000):
    return (hashlib.sha256(f"{repo}/{name}".encode()).digest() * (size // 32 + 1))[:size]


FILES = {repo: {"config.json": b'{"model_type": "stand-in"}', "model.safetensors": content(repo, "model"),
                "notes/README.md": b"Read me."}
         for repo in ("example/qwen3", "example/fireredtts3", "example/moss", "example/zonos3")}
FILES["example/zonos3_mini"] = {"gguf/voice.gguf": content("mini", "voice"), "gguf/unneeded.gguf": b"never fetched"}


def specs():
    """``(SPECS, CHANGERS)`` with small models, each with an environment of its own."""
    designers = {}
    for name, spec in SPECS.items():
        parts = [Part("checkpoint", f"example/{name}", REVISION, f"models/{name}", ("config.json", "model.safetensors"),
                      f"{len(designers) + 1}.0 GB")]
        if name == "fireredtts3":
            parts.append(Part("source", "https://git.example/program", "b" * 40, "models/program", ("program.py",),
                              "2 MB", source=True))
        designers[name] = replace(spec, parts=tuple(parts), modules=(MODULE,), python=f"environments/{name}/bin/python",
                                  requirements="voice-designers-mlx.requirements.txt")
    voice = FILES["example/zonos3_mini"]["gguf/voice.gguf"]
    mini = Part("checkpoint", "example/zonos3_mini", REVISION, "models/mini/models", ("voice.gguf",), "0.5 GB",
                remote="gguf", checksums={"voice.gguf": hashlib.sha256(voice).hexdigest()})
    return designers, {"zonos3_mini": replace(CHANGERS["zonos3_mini"], parts=(mini,), modules=(MODULE,),
                                              python="models/mini/env/bin/python")}


def run(command, **options):
    """``model_install._run``: what git and uv would leave behind."""
    words = [str(word) for word in command]
    if words[:2] == ["git", "clone"]:
        (Path(words[-1]) / ".git").mkdir(parents=True)
    elif words[0] == "git" and "checkout" in words:
        (Path(words[2]) / "program.py").write_text("# a program\n")
    elif words[:2] == ["uv", "venv"]:
        python = Path(words[-1]) / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text("python")
    elif words[0] == "uv":
        environment = (Path(options["env"]["UV_PROJECT_ENVIRONMENT"]) if words[1] == "sync"
                       else Path(words[words.index("--python") + 1]).parent.parent)
        module = environment / "lib/python3.12/site-packages" / MODULE
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("# a module\n")
        if words[1] == "sync":
            (environment / "bin").mkdir(exist_ok=True)
            (environment / "bin/python").write_text("python")


class FakeHub:
    """Lists and serves ``FILES``. ``cut``: bytes after which an answer breaks off, once for each file."""

    def __init__(self):
        self.requests = []          # (path, start, authorization)
        self.cut = {}               # file name -> bytes
        self.broken = {}            # file name -> bytes sent instead
        self.refused = {}           # repo -> HTTP status
        self.slow = threading.Event()
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                hub.answer(self)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.elsewhere = f"http://localhost:{self.server.server_address[1]}"   # another host, as the files' is
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self):
        self.slow.clear()
        self.server.shutdown()
        self.server.server_close()

    def answer(self, request):
        path = request.path.partition("?")[0]
        start = int((request.headers.get("Range") or "bytes=0-")[6:-1])
        self.requests.append((path, start, request.headers.get("Authorization")))
        words = path.strip("/").split("/")
        if words[0] == "api":
            repo = "/".join(words[2:4])
            if repo in self.refused:
                return self.send(request, self.refused[repo], b"")
            siblings = []
            for name, data in FILES[repo].items():
                large = name.endswith((".safetensors", ".gguf"))
                siblings.append({"rfilename": name, "size": len(data),
                                 "blobId": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
                                 **({"lfs": {"sha256": hashlib.sha256(data).hexdigest()}} if large else {})})
            return self.send(request, 200, json.dumps({"siblings": siblings}).encode())
        if words[0] != "files":     # HuggingFace sends large files from another host
            request.send_response(302)
            request.send_header("Location", f"{self.elsewhere}/files/{'/'.join(words[:2])}/{'/'.join(words[4:])}")
            request.send_header("Content-Length", "0")
            return request.end_headers()
        name = "/".join(words[3:])
        data = self.broken.get(name, FILES["/".join(words[1:3])][name])
        cut = self.cut.pop(name, None)
        return self.send(request, 206 if start else 200, data[start:], start=start, whole=len(data), cut=cut,
                         slow=self.slow.is_set() and name.endswith(".safetensors"))

    def send(self, request, status, data, *, start=0, whole=0, cut=None, slow=False):
        request.send_response(status)
        request.send_header("Content-Length", str(len(data)))
        if status == 206:
            request.send_header("Content-Range", f"bytes {start}-{whole - 1}/{whole}")
        request.end_headers()
        try:
            if slow:                # half of it, and the rest once ``slow`` is cleared
                request.wfile.write(data[:len(data) // 2])
                request.wfile.flush()
                while self.slow.is_set():
                    time.sleep(0.01)
                data = data[len(data) // 2:]
            request.wfile.write(data if cut is None else data[:cut])
        except OSError:
            pass


def stand_in(url):
    designers, changers = specs()
    SPECS.update(designers)
    CHANGERS.update(changers)
    model_install.HUB = url
    model_install._run = run
    model_install.TRY_AGAIN_SECONDS = 0.01
    model_install.CHUNK = 1024      # so that a file grows before it is whole
    assert local_designers.SPECS is SPECS


if __name__ == "__main__":
    stand_in(sys.argv[1])
    model_install.main()
