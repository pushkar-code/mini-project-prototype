#!/usr/bin/env python3
"""
Package the `ml/` source tree into ml_package.zip for upload to Colab.

Run this before each Colab session (and again after you change anything in
ml/). The zip carries a manifest with the git commit and a SHA-256 of every
file, which the notebook prints on arrival — so if the code in Colab ever
drifts from the code on your laptop, you will see it rather than guess.

    .venv/bin/python scripts/package_for_colab.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "ml_package.zip"
INCLUDE = ["ml"]


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unavailable"


def main() -> int:
    files = sorted(
        p for d in INCLUDE for p in (ROOT / d).rglob("*.py")
        if "__pycache__" not in p.parts
    )
    if not files:
        print("No Python files found to package.", file=sys.stderr)
        return 1

    manifest = {
        "packaged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "files": {},
    }
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        manifest["files"][rel] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2))

    print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB, {len(files)} files)")
    print(f"  commit : {manifest['git_commit']}"
          f"{'  (uncommitted changes present)' if manifest['git_dirty'] else ''}")
    for rel in manifest["files"]:
        print(f"    {rel}")
    print("\nUpload this file when the Colab notebook asks for it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
