#!/usr/bin/env python3
"""Save a versioned source snapshot without staging a dirty Git worktree."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from datetime import datetime, timezone


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New snapshot directory")
    args = parser.parse_args()
    example = Path(__file__).resolve().parent
    repo = example.parent.parent
    directories = [example, repo/"Source/Matter/GRHD"]
    if (example/"tests").is_dir():
        directories.append(example/"tests")
    files = sorted(p for directory in directories
                   for p in directory.iterdir()
                   if p.is_file() and not p.is_symlink() and
                   (p.suffix in (".hpp", ".cpp", ".py", ".txt") or
                    p.name == "GNUmakefile"))
    args.destination.mkdir(parents=True, exist_ok=False)
    before = {str(p.relative_to(repo)): digest(p) for p in files}
    archive = args.destination/"source.tar.gz"
    with tarfile.open(archive, "x:gz") as out:
        for p in files:
            out.add(p, arcname=str(p.relative_to(repo)), recursive=False)
    with tarfile.open(archive, "r:gz") as saved:
        archived = {m.name: hashlib.sha256(saved.extractfile(m).read()).hexdigest()
                    for m in saved.getmembers() if m.isfile()}
    after = {str(p.relative_to(repo)): digest(p) for p in files}
    if before != after or before != archived:
        raise RuntimeError("Source changed during snapshot; no COMPLETE marker written")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                   text=True).strip()
    status = subprocess.check_output(["git", "status", "--short", "--",
                                      "Examples/GRHDTeclyn", "Source/Matter/GRHD"],
                                     cwd=repo, text=True)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    repository=str(repo), git_head=head, scoped_status=status,
                    archive_sha256=digest(archive), files=before)
    (args.destination/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    (args.destination/"COMPLETE").write_text(manifest["archive_sha256"]+"\n")
    print(f"Verified {len(files)} source files: {args.destination}")


if __name__ == "__main__":
    main()
