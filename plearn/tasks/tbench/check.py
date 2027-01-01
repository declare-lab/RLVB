"""Check the tbench harness on real containers before a model run: each task's own solution (solution/solve.sh, run as Harbor's
oracle agent runs it: the solution folder in /solution, `bash /solution/solve.sh` in the start folder) must pass the task's tests
through tb_env.py's box, shell and verifier; with --noop the tests run on the untouched container and must fail.

    python -m plearn.tasks.tbench.check                       # every task, its solution: expect reward 1
    python -m plearn.tasks.tbench.check --noop                # every task, nothing done: expect reward 0
    python -m plearn.tasks.tbench.check --tasks chess-best-move fix-git --containers 4 --out check.jsonl

It needs Docker, the task repository (prepare.py --fetch) and network access (the images, and the tests install pytest with
uv). The solution runs with the task's whole agent time as its time limit.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

from plearn.tasks.tbench import prepare as P, tb_env as E


def play(e, noop=False):
    """The solution (or nothing) in an open episode, then the tests. Returns the check's row."""
    row = {"task": e.name, "noop": noop}
    if not noop:
        e.box.put_dir(str(e.dir / "solution"), "/solution")
        r = e.sh.run('bash "${PL_ROOT:-}/solution/solve.sh"', e.time)    # PL_ROOT: LocalBox (this repository's tests) only
        row.update(solve_exit=r["exit"], solve_seconds=r["seconds"], solve_timed_out=r["timed_out"], solve_output=r["output"][-1500:])
    v = e.verify()
    row.update(reward=v["reward"], verifier_error=v["verifier_error"], verifier_seconds=v["verifier_seconds"],
               test_output=v["test_output"][-1500:])
    return row


def check(name, i, noop, **kw):
    t0 = time.time(); e = None
    try:
        e = E.Episode(["test", i, name], **kw); row = play(e, noop)
        row["start_seconds"] = e.start_seconds
    except Exception as ex: row = {"task": name, "noop": noop, "error": repr(ex)[:500]}
    finally:
        if e is not None: e.close()
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--noop", action="store_true")
    ap.add_argument("--containers", type=int, default=int(os.environ.get("PL_TBENCH_CONTAINERS", "8")))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    names = E.Episode.names(a.tasks); allnames = E.Episode.names()
    out = open(a.out, "a") if a.out else None
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, a.containers)) as ex:
        futs = [ex.submit(check, n, allnames.index(n), a.noop) for n in names]
        for f in futs:
            r = f.result(); rows.append(r)
            print(f"{r['task']}: " + (f"error {r['error'][:200]}" if "error" in r else
                                      f"reward {r['reward']}" + (f" (verifier: {r['verifier_error']})" if r.get("verifier_error") else "")
                                      + ("" if a.noop else f", solve exit {r.get('solve_exit')} in {r.get('solve_seconds')} s")), flush=True)
            if out: out.write(json.dumps(r) + "\n"); out.flush()
    ok = [r for r in rows if r.get("reward") == (0.0 if a.noop else 1.0)]
    bad = [r["task"] for r in rows if r not in ok]
    print(f"\n{len(ok)} of {len(rows)} as expected ({'reward 0, nothing done' if a.noop else 'reward 1 with the solution'})"
          + (f"; not as expected: {', '.join(bad)}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
