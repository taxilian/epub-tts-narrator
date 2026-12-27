"""Install ZONOS3-Mini, which cast can use to make a character's changed voice (``renderer/zonos_voice.py``).

    python scripts/setup_zonos3_mini.py [models/zonos3-mini] [--weights-from FOLDER]

Makes that folder (``local_designers.CHANGERS`` looks there): Zyphra's own code (MIT), its
MLX package in a Python environment of its own (never ``.venv-renderer``), and
the four model files (Apache 2.0), all at fixed revisions, the files checked
against their SHA-256. About 2.4 GB in all. Rerunning finishes what is missing.
Needs an Apple Silicon Mac, git and uv. The environment names its own folder, so
install it where it is to stay; a moved one is made again by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

CODE = "https://github.com/Zyphra/ZONOS3-Mini.git"
CODE_REVISION = "9d9dfaae33f8b8303f22966e7b047fb976f261b2"
FILES = "https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/8843977b1f3340c2bd8d7082692809ad5189e33c/gguf/"
SHA256 = {
    "backbone-ptq.gguf": "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
    "zac-keep2.gguf": "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd",
    "spk-encoder.gguf": "9539f340b70be246005403b9c254732e180e85e0b3c57fb1973f0d6bc6c59bdc",
    "steer.gguf": "6e8e3f86e89a09801ce083b9286f43263ec696acfaff72e25aca537aa9efa90c",
}


def checksum(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def model_file(name, target, copy_from=None):
    """``target`` as the pinned file ``name``: kept when right, else copied or downloaded, and checked."""
    if target.is_file() and checksum(target) == SHA256[name]:
        return print(f"{name}: already here")
    partial = target.with_name(target.name + ".partial")
    print(f"{name}: " + ("copying" if copy_from else "downloading"), flush=True)
    with (open(copy_from / name, "rb") if copy_from else urlopen(FILES + name, timeout=60)) as source, \
            open(partial, "wb") as output:
        shutil.copyfileobj(source, output, 1 << 20)
    if checksum(partial) != SHA256[name]:
        partial.unlink()
        raise SystemExit(f"{name} is not the expected file (its SHA-256 differs), so it was not kept")
    os.replace(partial, target)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", nargs="?", default="models/zonos3-mini", type=Path)
    parser.add_argument("--weights-from", type=Path, metavar="FOLDER",
                        help="copy the model files from FOLDER instead of downloading them (checked the same way)")
    args = parser.parse_args(arguments)
    home = args.directory.resolve()
    (home / "models").mkdir(parents=True, exist_ok=True)
    for name in SHA256:
        model_file(name, home / "models" / name, args.weights_from)

    def run(*command, **options):
        subprocess.run([str(part) for part in command], check=True, **options)
    code = home / "code"
    if not (code / ".git").exists():
        run("git", "clone", "--filter=blob:none", "--no-checkout", CODE, code)
    run("git", "-C", code, "checkout", "--quiet", CODE_REVISION)
    run("git", "-C", code, "submodule", "update", "--init", "third_party/fusealign-multilingual")
    run("uv", "sync", "--locked", "--package", "zonos3-mlx", "--no-dev", cwd=code,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(home / "env")})
    print(f"ZONOS3-Mini is ready in {home}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
