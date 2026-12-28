"""Where results came from."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

# The code a scan runs
HASHED_FILES = ("pyproject.toml", "uv.lock")
HASHED_FOLDERS = ("src/tcenter", "scripts")
HASHED_ENDINGS = (".py", ".json", ".toml", ".sh")


def project_root():
    """The folder of the repo."""
    return Path(__file__).resolve().parents[2]


def code_fingerprint():
    """A hash of the code. Means we can avoid a run mixing results of different code."""
    root = project_root()
    files = []

    for name in HASHED_FILES:
        if (root/name).is_file():
            files.append(Path(name))

    for folder in HASHED_FOLDERS:
        for path in (root/folder).rglob("*"):
            if path.is_file() and path.suffix in HASHED_ENDINGS:
                files.append(path.relative_to(root))
    hasher = hashlib.sha256()

    for relative in sorted(files):
        hasher.update(relative.as_posix().encode("utf-8") + b"\0")
        hasher.update((root/relative).read_bytes() + b"\0")

    return hasher.hexdigest()


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_metadata():
    """The Python, machine, and package versions etc etc of this process."""
    packages = {}
    for name in ("numpy", "scipy", "matplotlib", "stim", "pymatching"):
        packages[name] = package_version(name)

    return {
        "python": sys.version.split()[0],
        "python_executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": platform.node(),
        "packages": packages,
    }


def git(*args):
    result = subprocess.run(["git", *args], cwd=project_root(), check=True, capture_output=True, text=True, timeout=5)

    return result.stdout.strip()


def git_metadata():
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {"commit": None, "dirty": None}

    return {"commit": commit, "dirty": dirty}


def canonical_digest(value):
    """A hash of a JSON value, the same way each time."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
