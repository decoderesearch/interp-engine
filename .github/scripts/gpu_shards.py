#!/usr/bin/env python3
"""Split the GPU tier of engine-tests.yml across parallel runners.

The heavy files are named here, one group per shard. The last shard is every other file under
tests/, so a new GPU test runs somewhere without anyone editing this file. Nothing can run twice
or be skipped: the last shard ignores exactly the files the named groups list, and `check` fails if
a listed file is missing or listed twice.

Groups were balanced from per-file times: `--durations` on an RTX 5090, where the whole tier takes
about 11 minutes, then the first sharded run on an L4 (10:32, 14:27 and 11:32 per job), after which
test_oracle.py moved from the second shard to the first. CI prints `--durations=25` for each shard;
move a file when one shard runs well past the others.

    python3 .github/scripts/gpu_shards.py args 2   # pytest path arguments for shard 2
    python3 .github/scripts/gpu_shards.py check    # the lists name real files, each once
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Shards 1..len(GROUPS); shard len(GROUPS) + 1 is the rest.
GROUPS: list[list[str]] = [
    [
        "tests/test_moe_expert_neurons_gpu.py",
        "tests/test_linear_attention_static_gpu.py",
        "tests/test_oracle.py",
    ],
    [
        "tests/test_inkling_gpu.py",
        "tests/test_hybrid_static_gpu.py",
        "tests/test_stop_early_gpu.py",
    ],
]
SHARDS = len(GROUPS) + 1


def problems() -> list[str]:
    listed = [f for group in GROUPS for f in group]
    out = [f"{f} is listed in more than one shard" for f in sorted({f for f in listed if listed.count(f) > 1})]
    out += [f"{f} does not exist" for f in listed if not (REPO_ROOT / f).is_file()]
    return out


def args(shard: int) -> list[str]:
    if not 1 <= shard <= SHARDS:
        raise SystemExit(f"shard must be 1..{SHARDS}, got {shard}")
    if shard <= len(GROUPS):
        return GROUPS[shard - 1]
    return ["tests", *(f"--ignore={f}" for group in GROUPS for f in group)]


def main(argv: list[str]) -> int:
    found = problems()
    for p in found:
        print(f"gpu_shards.py: {p}", file=sys.stderr)
    if found:
        return 1
    if argv[:1] == ["check"]:
        print(f"{SHARDS} shards, {sum(map(len, GROUPS))} files named, the rest in shard {SHARDS}")
        return 0
    if len(argv) == 2 and argv[0] == "args":
        print(" ".join(args(int(argv[1]))))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
