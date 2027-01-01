"""Run a single method on one phone, or one of the ten disjoint GPU units."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import time
import uuid

from android import play, score_file
from phone_channel import Link
from study import (D, METHODS, ORDER, JOBS, UNITS, IMAGE_SIZE, MAX_THINK, GENERATION,
                   COMMIT, VERSION, cases, phones, inventory, check_population,
                   processor, read, seal, sha, fingerprint, allocate)


def lane(server, proc, out, method, slot, plan, program):
    link = Link(slot)
    try:
        for seed, tasks in plan:
            pending = list(tasks)
            for trial in range(4):
                if not pending:
                    break
                if trial >= 2:
                    time.sleep(45)
                retry = []
                for case in pending:
                    root = out / method / f"seed-{seed}" / case
                    graded = list(root.glob("attempt-*/scored.json"))
                    if graded:
                        path, = graded
                        row = score_file(path, program)
                        assert (row["method"], row["study_seed"], row["case"]) == (method, seed, case)
                        continue
                    dest = root / f"attempt-{trial}"
                    if (dest / "infrastructure.json").exists():
                        retry.append(case)
                        continue
                    if (dest / "start.json").exists():
                        raise RuntimeError(f"Unresolved attempt at {dest}. Inspect the original device before continuing.")
                    if link.proc is None:
                        link.connect()
                    token = uuid.uuid4().hex
                    seal(dest / "start.json", dict(case=case, run=token, slot=slot, study_seed=seed,
                                                  method=method, program=program, at=time.time()))
                    if play(server, proc, link, dest, case, method, program, token, seed):
                        score_file(dest / "scored.json", program)
                    else:
                        retry.append(case)
                pending = retry
            if pending:
                raise RuntimeError(f"Unscored infrastructure failures on slot {slot}: {pending}")
    finally:
        link.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=METHODS)
    mode.add_argument("--unit", choices=JOBS)
    p.add_argument("--slot", type=int, choices=range(30))
    p.add_argument("--seeds", type=int, nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--gpu", default="0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry", action="store_true")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("duplicate task seed")
    check_population()
    if args.unit is not None:
        if args.slot is not None:
            p.error("units have fixed slots")
        unit = JOBS[args.unit]
        method = UNITS[unit][1]
        plan = {i: [(s, cases(unit, i, s)) for s in args.seeds] for i in phones(unit)}
    else:
        method = args.method
        plan = {args.slot or 0: [(s, [k for block in allocate(s) for k in block]) for s in args.seeds]}
    out = args.out.resolve()
    env = "RLVB_27B_PATH" if method == "rlvb" else "QWEN38_27B_PATH"
    count = sum(len(tasks) for jobs in plan.values() for _, tasks in jobs)
    print(f"method={method} slots={list(plan)} seeds={list(args.seeds)} episodes={count} weights={env}", flush=True)
    if args.dry:
        return
    model = Path(os.environ[env]).expanduser().resolve()
    if not (model / "config.json").is_file():
        p.error(f"Set {env} to the local full model folder")
    sources = {str(f.relative_to(D)): sha(f) for f in
               [*D.glob("*.py"), *(D / "phone").glob("*.py"), D / "roster.json"]}
    spec = dict(version=VERSION, upstream=COMMIT, method=method, weights=str(model),
                generation=GENERATION, images=IMAGE_SIZE, thinking=MAX_THINK, files=sources)
    program = fingerprint(spec)
    unit_id = args.unit if args.unit is not None else "single"
    (out / method).mkdir(parents=True, exist_ok=True)
    with (out / method / f"{unit_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal(out / method / "config.json", dict(spec, program=program,
             layout="single" if args.unit is None else "distributed"))
        from plearn import models
        proc = processor(model)
        server = models.serve(str(model), args.gpu, mem=0.86, log=str(out / method / f"{unit_id}.log"),
                              max_think=MAX_THINK, max_images=2, mm_size=os.environ["PL_MM_SIZE"])
        try:
            with ThreadPoolExecutor(max_workers=len(plan)) as pool:
                jobs = [pool.submit(lane, server, proc, out, method, slot, work, program)
                        for slot, work in plan.items()]
                for job in jobs:
                    job.result()
        finally:
            server.stop()
    print(f"Verified {count} episodes for {method}", flush=True)


if __name__ == "__main__":
    main()
