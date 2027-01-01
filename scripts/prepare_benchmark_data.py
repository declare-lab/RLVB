#!/usr/bin/env python3
"""Fetch pinned AgentClinic cases and CodeARC inputs. No benchmark code is executed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "plearn" / "tasks"
CLINIC = "https://raw.githubusercontent.com/SamuelSchmidgall/AgentClinic/b6fbe22300e99a267a7ac94eaa465ab552eef741/"
CODEARC = "https://huggingface.co/datasets/anjiangwei/CodeARC-"
FILES = {
    "agentclinic": [
        (CLINIC + "agentclinic_medqa_extended.jsonl", "efa2f37a0e67b027c054ef0276a11d15fe79940b", 416289, 215),
        (CLINIC + "agentclinic_nejm_extended.jsonl", "8e03d58e67a079898b037b39c7ee9009e3b0b519", 191342, 120),
    ],
    "codearc": [
        (CODEARC + "Problems/resolve/d2ee0ad485724668eabb893a965c681a9ce78031/problems.jsonl",
         "30a89d65490d7b68193780878a943972a68cf130", 855719, None),
        (CODEARC + "Invocations/resolve/119512573bf96148cbb95e99cf7cdd21c06153e4/invocations.jsonl",
         "a4a6b44c2cff0737376b7b96146b69a110c3b496", 4902645, None),
    ],
}


def validate(buf, object_id, size, rows):
    digest = hashlib.sha1(f"blob {len(buf)}\0".encode() + buf, usedforsecurity=False).hexdigest()
    if len(buf) != size or digest != object_id:
        raise ValueError(f"Does not match the pinned file (expected Git blob {object_id})")
    count = 0
    for line in buf.split(b"\n"):
        if line.strip():
            if not isinstance(json.loads(line), dict):
                raise ValueError("Expected a JSON object on every nonempty line")
            count += 1
    if rows is not None and count != rows:
        raise ValueError(f"Expected {rows} rows, got {count}")
    return count


def prepare(benchmark, *, check=False):
    for url, oid, size, rows in FILES[benchmark]:
        path = ROOT / benchmark / "data" / url.rsplit("/", 1)[1]
        if path.exists() or check:
            count = validate(path.read_bytes(), oid, size, rows)
        else:
            with urlopen(url, timeout=90) as response:
                buf = response.read(size + 1)
            count = validate(buf, oid, size, rows)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    stream.write(buf)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.link(temp, path)  # never replace an existing local copy
                finally:
                    temp.unlink(missing_ok=True)
        print(f"Verified {path.name} ({count} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=FILES)
    parser.add_argument("--check", action="store_true", help="Verify the local files offline.")
    args = parser.parse_args()
    prepare(args.benchmark, check=args.check)
