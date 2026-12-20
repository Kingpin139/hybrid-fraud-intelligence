"""
Versioned artifact directories (``<root>/v1``, ``<root>/v2``, ...), manifests and integrity checks.

* A new version is reserved with an atomic ``mkdir``; an existing version is never overwritten.
* ``manifest.json`` is written last and lists every other file with its sha256 and size.
* ``<root>/latest`` is a plain-text file (not a symlink) naming the current version;
  :func:`set_latest` moves it (rollback = point it at an older version).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

MANIFEST_NAME = "manifest.json"
LATEST_NAME = "latest"
ARTIFACT_FORMAT = "hybrid-fraud-intelligence/model-artifact"
ARTIFACT_FORMAT_VERSION = 1
_VERSION_RE = re.compile(r"^v([1-9][0-9]*)$")

#: Distributions whose versions are recorded in every manifest.
TRACKED_PACKAGES = (
    "hybrid-fraud-intelligence",
    "torch",
    "torch_geometric",
    "onnx",
    "onnxruntime",
    "numpy",
    "pandas",
    "scikit-learn",
)


class ArtifactIntegrityError(RuntimeError):
    """A file is missing, unexpected, or its sha256 does not match the manifest."""


def sha256_file(path: Union[str, Path], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def package_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_info(start: Union[str, Path, None] = None) -> Dict[str, Any]:
    """Commit / branch / dirty flag of the repository containing ``start`` (None outside git)."""
    cwd = Path(start) if start else Path(__file__).resolve().parent

    def run(*args: str) -> Optional[str]:
        try:
            res = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
            )
            return res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


# --------------------------------------------------------------------------- versions


def _version_number(name: str) -> Optional[int]:
    m = _VERSION_RE.match(name)
    return int(m.group(1)) if m else None


def list_versions(root: Union[str, Path], complete_only: bool = True) -> List[str]:
    """Version names under ``root`` sorted numerically (``complete_only``: with a manifest)."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = []
    for p in root.iterdir():
        n = _version_number(p.name)
        if n is not None and p.is_dir() and (not complete_only or (p / MANIFEST_NAME).is_file()):
            found.append((n, p.name))
    return [name for _, name in sorted(found)]


def reserve_version(root: Union[str, Path]) -> Path:
    """Create and return the next free ``<root>/vN`` (atomic mkdir; never reuses a name)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    while True:
        taken = [_version_number(p.name) for p in root.iterdir()]
        nxt = max([n for n in taken if n is not None], default=0) + 1
        path = root / f"v{nxt}"
        try:
            path.mkdir()
            return path
        except FileExistsError:  # a concurrent writer won the race; try the next number
            continue


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_latest(root: Union[str, Path]) -> Optional[str]:
    p = Path(root) / LATEST_NAME
    if not p.is_file():
        return None
    name = p.read_text(encoding="utf-8").strip()
    return name or None


def set_latest(root: Union[str, Path], version: str, verify: bool = True) -> Path:
    """Point ``<root>/latest`` at ``version`` (after verifying it). Use it to roll back."""
    root = Path(root)
    if _version_number(version) is None:
        raise ValueError(f"Invalid version name {version!r} (expected v1, v2, ...).")
    target = root / version
    if not (target / MANIFEST_NAME).is_file():
        raise FileNotFoundError(f"{target} is not a complete artifact version.")
    if verify:
        verify_artifact(target)
    _atomic_write_text(root / LATEST_NAME, version + "\n")
    return target


def resolve_artifact_dir(path: Union[str, Path], version: Optional[str] = None) -> Path:
    """
    Resolve an artifact version directory.

    ``path`` may be a version directory itself (contains ``manifest.json``) or an artifacts root;
    for a root, ``version`` is ``"vN"``, ``"latest"`` or ``None`` (= latest, else the highest).
    """
    path = Path(path)
    if (path / MANIFEST_NAME).is_file() and version is None:
        return path
    if version in (None, "latest"):
        version = read_latest(path)
        if version is None:
            versions = list_versions(path)
            if not versions:
                raise FileNotFoundError(f"No artifact versions under {path}.")
            version = versions[-1]
    target = path / version
    if not (target / MANIFEST_NAME).is_file():
        raise FileNotFoundError(f"Artifact version {version!r} not found under {path}.")
    return target


# --------------------------------------------------------------------------- manifest


def file_entries(directory: Union[str, Path]) -> List[Dict[str, Any]]:
    directory = Path(directory)
    entries = []
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.name != MANIFEST_NAME:
            entries.append(
                {
                    "path": p.relative_to(directory).as_posix(),
                    "sha256": sha256_file(p),
                    "bytes": p.stat().st_size,
                }
            )
    return entries


def write_manifest(directory: Union[str, Path], content: Dict[str, Any]) -> Dict[str, Any]:
    """Write ``manifest.json`` = standard header + ``content`` + the file list (written last)."""
    directory = Path(directory)
    manifest: Dict[str, Any] = {
        "format": ARTIFACT_FORMAT,
        "format_version": ARTIFACT_FORMAT_VERSION,
        "version": directory.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "packages": package_versions(),
        "platform": platform.platform(),
        "python_executable_version": sys.version.split()[0],
    }
    manifest.update(content)
    manifest["files"] = file_entries(directory)
    (directory / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return manifest


def read_manifest(directory: Union[str, Path]) -> Dict[str, Any]:
    path = Path(directory) / MANIFEST_NAME
    if not path.is_file():
        raise ArtifactIntegrityError(f"{path} is missing.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != ARTIFACT_FORMAT:
        raise ArtifactIntegrityError(f"{path} is not a {ARTIFACT_FORMAT} manifest.")
    if manifest.get("format_version") != ARTIFACT_FORMAT_VERSION:
        raise ArtifactIntegrityError(
            f"Unsupported artifact format {manifest.get('format_version')}."
        )
    return manifest


#: Files / folders a model hub adds next to the artifact; ignored when looking for unlisted files.
HUB_METADATA_FILES = ("README.md", ".gitattributes")
HUB_METADATA_DIRS = (".cache", ".git")


def _is_hub_metadata(rel: str) -> bool:
    parts = rel.split("/")
    if parts[0] in HUB_METADATA_DIRS:
        return True
    return len(parts) == 1 and parts[0] in HUB_METADATA_FILES


def verify_artifact(directory: Union[str, Path]) -> Dict[str, Any]:
    """
    Check every file against the manifest; raise :class:`ArtifactIntegrityError` on a missing,
    modified (sha256 / size) or unlisted file. Returns the manifest.

    Unlisted top-level ``README.md`` / ``.gitattributes`` and files under ``.cache/`` or ``.git/``
    (added by Hugging Face downloads) are ignored. Every listed file is still hash-checked.
    """
    directory = Path(directory)
    manifest = read_manifest(directory)
    # Version directories are named vN. A download from a model hub (e.g. a Hugging Face
    # snapshot) keeps the repository / commit name instead, so only enforce the match for vN names.
    if manifest.get("version") != directory.name and _VERSION_RE.fullmatch(directory.name):
        raise ArtifactIntegrityError(
            f"Manifest says version {manifest.get('version')!r} but the directory is "
            f"{directory.name}."
        )
    problems = []
    listed = set()
    for entry in manifest.get("files", []):
        rel = entry["path"]
        listed.add(rel)
        p = directory / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
        elif p.stat().st_size != entry["bytes"] or sha256_file(p) != entry["sha256"]:
            problems.append(f"modified: {rel}")
    for p in directory.rglob("*"):
        rel = p.relative_to(directory).as_posix()
        if p.is_file() and p.name != MANIFEST_NAME and rel not in listed:
            if _is_hub_metadata(rel):
                continue  # model card / hub metadata added by e.g. Hugging Face, not model files
            problems.append(f"unlisted: {rel}")
    if problems:
        raise ArtifactIntegrityError(f"{directory}: " + "; ".join(problems))
    return manifest
