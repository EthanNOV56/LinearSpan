"""List and verify the publishable workspace archives without uploading."""

import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile


def verify_archives(directory: Path, workspace: dict) -> list[Path]:
    root = Path(workspace["workspace_root"])
    expected = {
        f"{p['name']}-{p['version']}.crate"
        for p in workspace["packages"] if p["publish"] != []
    }
    archives = sorted(directory.glob("*.crate"))
    if {p.name for p in archives} != expected:
        raise SystemExit(f"unexpected package set in {directory}")
    for path in archives:
        with tarfile.open(path, "r:gz") as archive:
            for name in ("LICENSE-APACHE", "LICENSE-MIT"):
                try:
                    entry = archive.getmember(f"{path.stem}/{name}")
                except KeyError:
                    raise SystemExit(f"{path.name} is missing {name}") from None
                if not entry.isfile() or archive.extractfile(entry).read() != (root / name).read_bytes():
                    raise SystemExit(f"{path.name} has an incorrect copy of {name}")
    return archives


def main() -> None:
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"]
    )
    workspace = json.loads(metadata)
    target = Path(workspace["target_directory"])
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
        for archive in verify_archives(Path(scratch) / "package", workspace):
            archive.replace(destination / archive.name)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
