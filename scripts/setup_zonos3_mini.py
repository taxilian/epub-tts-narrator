"""Install ZONOS3-Mini by hand, which cast can use to make a character's changed voice (``renderer/zonos_voice.py``).

    python scripts/setup_zonos3_mini.py [models/zonos3-mini] [--weights-from FOLDER]

The speech server does the same by itself when it starts (``renderer/model_downloads.py``), with the same code
(``renderer/model_install.py``). It makes that folder (``local_designers.CHANGERS`` looks there): Zyphra's own code
(MIT), its MLX package in a Python environment of its own (never ``.venv-renderer``), and the four model files
(Apache 2.0), all at fixed revisions, the files checked against their SHA-256. About 2.4 GB in all. Rerunning
finishes what is missing. Needs an Apple Silicon Mac, git and uv. The environment names its own folder, so install
it where it is to stay.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from epub_tts_narrator.renderer.local_designers import CHANGERS, missing  # noqa: E402
from epub_tts_narrator.renderer.model_downloads import take_lock  # noqa: E402
from epub_tts_narrator.renderer.model_install import InstallError, install  # noqa: E402


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", nargs="?", default="models/zonos3-mini", type=Path)
    parser.add_argument("--weights-from", type=Path, metavar="FOLDER",
                        help="copy the model files from FOLDER instead of downloading them (checked the same way)")
    args = parser.parse_args(arguments)
    home = args.directory.resolve()
    settings = {**CHANGERS["zonos3_mini"].settings, "checkpoint": str(home / "models"),
                "python": str(home / "env/bin/python")}
    if not missing("zonos3_mini", settings):
        print(f"ZONOS3-Mini is already in {home}")
        return 0
    lock = take_lock()
    if lock is None:
        raise SystemExit("The speech server is downloading models now; it installs this one too, if it is missing")
    said = None

    def say(progress):
        nonlocal said
        if progress["step"] != said:
            said = progress["step"]
            print(f"ZONOS3-Mini: {said}", flush=True)
    try:
        install("zonos3_mini", settings, say=say, files_from=args.weights_from)
    except InstallError as exc:
        raise SystemExit(f"ZONOS3-Mini was not installed: {exc}") from None
    finally:
        lock.close()
    print(f"ZONOS3-Mini is ready in {home}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
