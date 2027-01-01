"""Scheduling for dedicated text-only Terminal-Bench evaluations."""
import os
import re
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

TASKS = {"tbench", "tbench_p1", "tbench_p2"}


def enabled():
    return os.getenv("PL_TB_FAST", "1") == "1"


@contextmanager
def dedicated(tasks, adapter):
    """Only the new server child inherits the setting. Never change a shared server."""
    name = "_PL_TB_SERVER_MODE"
    old = os.environ.pop(name, None)
    try:
        if enabled() and tasks and all(t.name in TASKS for t in tasks) and not os.getenv("PL_EVAL_SERVER_URL"):
            os.environ[name] = "adapter" if adapter else "plain"
        yield
    finally:
        os.environ.pop(name, None)
        if old is not None:
            os.environ[name] = old


def tune(kw):
    mode = os.getenv("_PL_TB_SERVER_MODE")
    if mode not in ("adapter", "plain") or not enabled():
        return
    # A worker issues one request at a time, n=1. Leave the batch token budget intact.
    slots = max(1, int(os.getenv("PL_TBENCH_CONTAINERS", "16")))
    kw["max_num_seqs"] = min(kw["max_num_seqs"], max(16, slots))
    kw["language_model_only"] = True
    kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    kw.pop("mm_processor_kwargs", None)
    if mode == "plain":
        kw["enable_lora"] = False
        kw.pop("max_loras", None)
        kw.pop("max_lora_rank", None)
    else:
        kw["max_loras"] = 1
    print(f"TB server text-only mode={mode} sequences={kw['max_num_seqs']}", flush=True)


STATS = re.compile(rb"Running: (\d+) reqs?, Waiting: (\d+) reqs?, GPU KV cache usage: ([\d.]+)%")


class Admission:
    """Keep a working set of episodes hot. Only block between complete turns.

    Cache pressure reduces the number of *simultaneous* generations. Slots expire
    during slow commands. Under contention rotate after four turns, oldest waiter
    first. The server remains responsible for the actual KV allocation.
    """
    def __init__(self, directory, workers, log=print):
        self.path = Path(directory) / "vllm.log" if directory and enabled() else None
        self.limit = self.maximum = workers
        self.minimum = max(1, (workers + 2) // 3)
        self.hot = self.cool = 0
        self.log = log
        self.cv = threading.Condition()
        self.queue = deque()
        self.busy = set()
        self.held = {}  # owner -> (expires, turns in this burst)
        self.change = self.poll = self.seen = float("-inf")
        self.identity, self.offset, self.fragment = None, 0, b""
        if self.path:
            try:
                st = self.path.stat()
                self.identity, self.offset = st.st_ino, st.st_size
            except OSError:
                pass

    def resize(self, new, now, reason):
        new = min(self.maximum, max(self.minimum, new))
        if self.limit == new:
            return
        self.log(f"TB inference concurrency {self.limit}->{new} ({reason})")
        self.limit, self.change = new, now
        self.hot = self.cool = 0
        self.held.clear()

    def sample(self, running, waiting, kv, now):
        self.seen = now
        # vLLM logs every 10 s. A full cache alone can mean useful reuse.
        pressure = waiting > 0 and kv >= 90
        self.hot = self.hot + 1 if pressure else 0
        self.cool = self.cool + 1 if waiting == 0 and kv < 70 and running > 0 else 0
        if self.hot >= 3 and now - self.change >= 60:
            self.resize(self.limit * 3 // 4, now, "waiting with high KV usage")
        elif self.cool >= 9 and now - self.change >= 90:
            self.resize(self.limit + max(1, self.maximum // 12), now, "KV headroom")

    def check(self, now):
        if not self.path or now - self.poll < 3:
            return
        self.poll = now
        try:
            with self.path.open("rb") as f:
                st = os.fstat(f.fileno())
                if self.identity != st.st_ino or st.st_size < self.offset:
                    self.identity, self.offset, self.fragment = st.st_ino, 0, b""
                    self.hot = self.cool = 0
                if st.st_size - self.offset > 65536:
                    self.offset, self.fragment = st.st_size - 65536, b""
                f.seek(self.offset)
                data = f.read(65536)
                self.offset = f.tell()
            *lines, tail = (self.fragment + data).split(b"\n")
            self.fragment = tail[-1024:]
            for line in lines:
                m = STATS.search(line)
                if m:
                    self.sample(int(m[1]), int(m[2]), float(m[3]), now)
        except (OSError, ValueError):
            pass
        if now - self.seen > 180:
            self.hot = self.cool = 0
            self.resize(self.maximum, now, "no recent stats")

    @contextmanager
    def turn(self):
        owner = threading.get_ident()
        start = time.monotonic()
        with self.cv:
            self.queue.append(owner)
            try:
                while True:
                    now = time.monotonic()
                    self.check(now)
                    for key, (expiry, _) in list(self.held.items()):
                        if expiry <= now:
                            del self.held[key]
                    if owner in self.held:
                        _, burst = self.held.pop(owner)
                        break
                    if self.queue[0] == owner and len(self.busy) + len(self.held) < self.limit:
                        burst = 0
                        break
                    self.cv.wait(timeout=1)
                self.busy.add(owner)
            finally:
                self.queue.remove(owner)
                self.cv.notify_all()
        try:
            yield now - start
        finally:
            with self.cv:
                self.busy.remove(owner)
                if (self.limit < self.maximum and burst + 1 < 4
                        and len(self.busy) + len(self.held) < self.limit):
                    self.held[owner] = (time.monotonic() + 3, burst + 1)
                self.cv.notify_all()

    def release(self):
        with self.cv:
            self.held.pop(threading.get_ident(), None)
            self.cv.notify_all()
