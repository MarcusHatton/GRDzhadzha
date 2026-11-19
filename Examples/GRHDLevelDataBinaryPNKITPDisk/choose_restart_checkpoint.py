#!/usr/bin/env python3
"""Select the newest complete compatible checkpoint across restart attempts."""
import argparse
import math
from pathlib import Path
import struct
import sys

from validate_3d import checkpoint_header


def read_candidate(path):
    with path.open("rb") as stream:
        header = checkpoint_header(stream)
        expected_size = stream.tell() + 8 * header[-1]
    if path.stat().st_size != expected_size or not math.isfinite(header[4]):
        raise ValueError("incomplete checkpoint or nonfinite time")
    return header


def choose(seed, directory):
    reference = read_candidate(seed)
    selected, latest_time = seed, reference[4]
    for path in sorted(directory.glob("attempt_*/checkpoints/*.bin")):
        try:
            header = read_candidate(path)
            if header[:4] != reference[:4] or header[5:] != reference[5:]:
                raise ValueError("checkpoint configuration differs from seed")
        except (OSError, ValueError, struct.error) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
            continue
        if header[4] >= latest_time:
            selected, latest_time = path, header[4]
    print(f"Restart time: {latest_time:.17g}; checkpoint: {selected}", file=sys.stderr)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(choose(args.seed.resolve(), args.directory.resolve()))
