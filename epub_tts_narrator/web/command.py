"""``audiobook-render web``: start the web interface on this machine's loopback address."""

from __future__ import annotations

import argparse
import os
import sys

DEV_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


def add_parser(commands):
    from pathlib import Path
    web = commands.add_parser("web", help="Open the web interface: read, review, cast and render books in a "
                                          "browser on this machine")
    web.add_argument("--config", type=Path, help="Global TOML file (default: ./epub-tts-narrator.toml); "
                                                 "[web] lists the book folders")
    web.add_argument("--port", type=int, help="Port on 127.0.0.1 (default: web.port, normally 8765)")
    web.add_argument("--dev", action="store_true",
                     help="Serve only the API, for the front end's own dev server (npm run dev in webui/)")
    web.add_argument("--open", action="store_true",
                     help="Open the link in this machine's browser too (with --share, the public one)")
    web.add_argument("--no-browser", action="store_true", help=argparse.SUPPRESS)  # what happens anyway now
    web.add_argument("--share", action="store_true",
                     help="Also give the interface a temporary public web address through Cloudflare (needs "
                          "cloudflared) and print a link to send to someone; it works until the server stops")
    return web


def prepare(args):
    """The ``WebServer`` the arguments ask for (the settings checked, the state folder made private)."""
    from dataclasses import replace
    from epub_tts_narrator.config import resolve_config_path
    from epub_tts_narrator.renderer.config import load_config
    from .app import WebServer
    from .frontend import build_problem
    from .settings import web_settings
    if args.share and args.dev:
        raise ValueError("--share needs the built page; leave out --dev")
    path = resolve_config_path(args.config).resolve()
    config = load_config(path, require_verifier=False, require_engine=False)
    settings = web_settings(config, path)
    if args.port is not None:
        if not 1 <= args.port <= 65535:
            raise ValueError("--port must be from 1 through 65535")
        settings = replace(settings, port=args.port)
    if not args.dev and (problem := build_problem()):
        raise ValueError(problem)
    settings.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(settings.state_dir, 0o700)
    return WebServer(settings, config, dev_origins=DEV_ORIGINS if args.dev else ())


def _share(server):
    """Open the public address; returns its tunnel and login link (``--share``)."""
    import signal
    from .share import Tunnel
    # A stop asked with SIGTERM ends this function's caller normally, so cloudflared never outlives the server.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    def lost(said):
        print("The shared link has stopped working; start the web interface again for a new one. cloudflared "
              "said:\n" + said, file=sys.stderr)

    def ask():
        return Tunnel(server.settings.port, server.settings.state_dir, safe=server.safe, on_lost=lost)
    print("Asking Cloudflare for a public address…", file=sys.stderr)
    try:
        tunnel = ask()
    except RuntimeError as error:
        # Quick Tunnels promise no uptime: one more try, with the first one's reason shown.
        print(f"{error}\nTrying once more…", file=sys.stderr)
        tunnel = ask()
    if not tunnel.connected:
        print("The link may not work: cloudflared has not said that it is connected. It said:\n" + tunnel.said(),
              file=sys.stderr)
    print(f"What cloudflared says is kept in {tunnel.log}", file=sys.stderr)
    return tunnel, server.guard.share(tunnel.url)


def _open_when_ready(url, port):
    """Open ``url`` in this machine's browser once the server answers on ``port`` (it starts after this returns)."""
    import socket
    import threading
    import time
    import webbrowser

    def wait():
        for _ in range(150):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
            except OSError:
                time.sleep(0.2)
            else:
                webbrowser.open(url)
                return
    threading.Thread(target=wait, name="web-open-browser", daemon=True).start()


def run(args) -> int:
    server = prepare(args)
    from .app import create_app
    import uvicorn
    app = create_app(server)
    local = url = server.guard.login_url()
    if args.dev:
        url = url.replace(f"127.0.0.1:{server.settings.port}", "localhost:5173")
    tunnel = None
    if args.share:
        tunnel, url = _share(server)
    try:
        # The link carries this run's login token: it goes to this terminal only, never to a log.
        print("Web interface: " + url, file=sys.stderr)
        if tunnel is not None:
            print("Anyone with that link can do everything you can here, until this server stops.", file=sys.stderr)
            print("On this machine only: " + local, file=sys.stderr)
        print("Keep this terminal open; Ctrl-C stops the server.", file=sys.stderr)
        if args.open:
            _open_when_ready(url, server.settings.port)
        server.watch.start()
        uvicorn.run(app, host="127.0.0.1", port=server.settings.port, log_level="warning", access_log=False,
                    server_header=False, timeout_graceful_shutdown=2)
    finally:
        if tunnel is not None:
            tunnel.close()
        busy = server.busy()
        if busy:
            print("Stopping with work unfinished: " + "; ".join(busy), file=sys.stderr)
        server.shutdown()
    return 0
