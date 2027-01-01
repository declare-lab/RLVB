"""Small helpers shared by the Terminal-Bench runners."""
import json
import os
import time
from pathlib import Path


def parallelism(requested, jobs):
    # Keep the queue in the executor instead of starting a thread for every
    # task and blocking most of them on DockerBox's semaphore.
    slots = max(1, int(os.getenv("PL_TBENCH_CONTAINERS", "16")))
    return max(1, min(int(requested), slots, jobs))


def load_saved(part, specs):
    """Read only complete, matching rows. Preserve interrupted bytes for audit."""
    path = Path(part)
    wanted = {json.dumps(s, sort_keys=True) for s in specs}
    saved = {}
    with path.open("rb") as f:
        for line in f:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n"):
                    raise
                # A crash during the very last append. Keep the torn suffix
                # before truncating it, so the next append is valid JSONL.
                backup = path.with_name(path.name + ".torn-" + str(time.time_ns()))
                with backup.open("xb") as out:
                    out.write(line)
                    out.flush()
                    os.fsync(out.fileno())
                with path.open("r+b") as out:
                    if out.seek(0, 2) != f.tell():
                        raise RuntimeError("part changed during recovery")
                    out.truncate(f.tell() - len(line))
                break
            key = json.dumps(row["spec"], sort_keys=True)
            if key not in wanted:
                raise ValueError(f"unmatched Terminal-Bench spec: {key}")
            if "error" not in row:
                if key in saved and saved[key] != row:
                    raise ValueError(f"conflicting Terminal-Bench rows: {key}")
                saved[key] = row
            if not line.endswith(b"\n"):
                with path.open("ab") as out:
                    out.write(b"\n")
                break
    return saved


def observe(ep, generation_s, log=print):
    """Record wall time separately from the command budget. Never print prompts."""
    ep.generation_s = getattr(ep, "generation_s", 0.0) + generation_s
    count = len(ep.turns)
    if count == 1 or count % 10 == 0 or ep.done:
        log(f"TB progress task={ep.name} turns={count} invalid={ep.invalid} "
            f"generation_s={ep.generation_s:.2f} command_s={ep.used:.2f}")
