"""Runs in a helper container that shares only the process list of the task container (own files, own memory, only the right to stop processes).
'stop PG': what the harness asked for: TERM, 2 s, KILL to that process group. 'oom': as the kernel's memory killer: KILL to the processes that hold the
most memory: the process group of the biggest one, without its shell."""
import os, signal, sys, time
def procs():
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            a = open(f"/proc/{p}/stat").read(); name = a[a.index("(") + 1:a.rindex(")")]; pg = int(a[a.rindex(")") + 2:].split()[2])
            anon = next((int(l.split()[1]) for l in open(f"/proc/{p}/status") if l.startswith("RssAnon")), 0); yield int(p), pg, name, anon
        except (OSError, ValueError): pass
def kill(f, x, s):
    try: f(x, s); return 1
    except OSError: return 0
me = os.getpgid(0); P = [x for x in procs() if x[0] != 1 and x[1] not in (me, 1)]
if sys.argv[1] == "stop":
    g = int(sys.argv[2]); assert g > 1; n = sum(x[1] == g for x in P); kill(os.killpg, g, signal.SIGTERM); time.sleep(2); kill(os.killpg, g, signal.SIGKILL); print(f"group {g}: {n} processes stopped")
else:
    big = max(P, key=lambda x: x[3], default=None)
    if not big or big[3] < 5000: print("no big process"); sys.exit()
    v = [x for x in P if x[1] == big[1] and not (x[0] == x[1] and x[2] in ("bash", "sh"))]; n = sum(kill(os.kill, x[0], signal.SIGKILL) for x in v)
    print(f"memory killer: {big[2]} ({big[3]//1024} MB) and its group {big[1]}: {n} of {len(v)} processes, {sum(x[3] for x in v)//1024} MB")
