"""List and verify the publishable workspace archives without uploading."""

import json
import os
from pathlib import Path
import subprocess
import tempfile


def main() -> None:
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"]
    )
    target = Path(json.loads(metadata)["target_directory"])
    target.mkdir(parents=True, exist_ok=True)
    # Cargo keys its temporary registry by path. Reusing that path while
    # editing an unreleased version can link a sibling's earlier archive.
    with tempfile.TemporaryDirectory(dir=target, prefix="package-check-") as scratch:
        env = dict(os.environ, CARGO_TARGET_DIR=scratch)
        command = ["cargo", "package", "--workspace", "--exclude", "linearspan-bench"]
        subprocess.run([*command, "--list"], check=True, env=env)
        subprocess.run(command, check=True, env=env)
        # Keep only the verified archives in the usual Cargo location.
        destination = target / "package"
        destination.mkdir(exist_ok=True)
        for archive in (Path(scratch) / "package").glob("*.crate"):
            archive.replace(destination / archive.name)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
