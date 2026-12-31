#!/usr/bin/env bash
# Build the four archives against Cargo's temporary local registry.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo package --locked --workspace --exclude demo
python3 - <<'PY'
import json
from pathlib import Path
import subprocess
import tarfile

workspace = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
))
directory = Path(workspace["target_directory"]) / "package"
for package in workspace["packages"]:
    if package["publish"] == []:
        continue
    root = "{name}-{version}".format(**package)
    with tarfile.open(directory / (root + ".crate")) as archive:
        for name in ("LICENSE-APACHE", "LICENSE-MIT", "readme.md"):
            if archive.extractfile(root + "/" + name).read() != Path(name).read_bytes():
                raise SystemExit(f"{root} has an outdated {name}")
    print(f"Checked licenses and readme in {root}")
PY
