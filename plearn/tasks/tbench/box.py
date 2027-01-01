"""The machine of a Terminal-Bench task (tb_env.py): its container (DockerBox) or, for the tests of this repository, a folder on
this machine (LocalBox), and a persistent bash shell in it (Shell).

DockerBox runs the task's prebuilt image as Harbor does (`sh -c "sleep infinity"`, the task's CPUs and memory), with the docker
command line (PL_DOCKER, default docker; DOCKER_HOST selects the Docker daemon). At most PL_TBENCH_CONTAINERS boxes (default 16)
run at once: a new episode waits for a free slot.

The shell keeps its folder and variables from one command to the next. Each command block is written to a file in the box and
sourced with its output (stdout and stderr) going to a file of its own and its input empty (/dev/null), then the shell prints a
line with a random tag and the exit code. A command that runs past its time limit is stopped with everything it started (the
shell's process group: the shell is started with setsid), and the shell is started again in the start folder. A job started with
`setsid nohup ... &` has its own process group and keeps running.
"""
from __future__ import annotations
import hashlib, os, queue, re, shutil, signal, subprocess, tempfile, threading, time, uuid
from pathlib import Path

DOCKER = os.environ.get("PL_DOCKER", "docker")
HELPER_SECONDS = 600   # the harness's own short execs (shell folder, stop of a timed-out command, rm, mkdir) wait up to 600 s: a container at its memory limit answers slowly
_SLOTS = threading.BoundedSemaphore(max(1, int(os.environ.get("PL_TBENCH_CONTAINERS", "16"))))
OUT_HEAD, OUT_TAIL = 1000, 3000                                       # characters of a command's output shown: first and last
PULL_SECONDS, START_SECONDS = 3600, 300
# thpoff (thpoff.c) sets PR_SET_THP_DISABLE and then runs its command; child processes keep the flag. The kernel of a
# host with no free 2 MB blocks held programs that ask for 2 MB pages (numpy, qemu) for minutes. The shell and the test run start through it.
THPOFF = "/.plearn-thpoff"
_THPOFF_LOCK = threading.Lock()


def thpoff_file():
    """The static thpoff program, built once from thpoff.c with the C compiler (PL_CC, default cc) into ~/.cache/plearn."""
    src = Path(__file__).with_name("thpoff.c")
    out = Path.home() / ".cache" / "plearn" / f"thpoff-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}"
    with _THPOFF_LOCK:
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_name(f"{out.name}.{os.getpid()}")
            try: subprocess.run([os.environ.get("PL_CC", "cc"), "-static", "-O2", "-o", str(tmp), str(src)], check=True, capture_output=True)
            except (OSError, subprocess.CalledProcessError) as e:
                raise BoxError(f"thpoff.c did not build (a C compiler and static libc are needed): {e} {(getattr(e, 'stderr', b'') or b'')[-300:]!r}")
            os.replace(tmp, out)
    return out


class BoxError(RuntimeError):
    """The box could not be started or used (an error of the machine, not of the agent: the episode's row gets 'error')."""


def _clean(b: bytes) -> str:
    """UTF-8 text (bad bytes replaced) with each line's last carriage-return segment (progress bars draw over one line)."""
    return "\n".join(line.rstrip("\r").rsplit("\r", 1)[-1] for line in b.decode("utf-8", "replace").split("\n"))


def show(first: bytes, last: bytes | None, total: int) -> str:
    """A command's output as the agent sees it: all of it, or (last is not None: longer than OUT_HEAD + OUT_TAIL bytes) its first
    OUT_HEAD and last OUT_TAIL bytes with the count of the bytes between."""
    if last is None: return _clean(first)
    return _clean(first) + f"\n[... {total - len(first) - len(last)} characters not shown ...]\n" + _clean(last)


class Shell:
    """A persistent bash in a box: argv starts it (setsid bash -l, or locally bash with its own session)."""

    def __init__(self, box, argv, env=None, cwd=None, new_session=False):
        self.box, self.argv, self.env, self.cwd, self.new_session = box, argv, env, cwd, new_session
        self.proc, self.pid, self.n = None, None, 0
        try:
            self.start()
        except BaseException:
            self.close()
            raise

    def start(self):
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     env=self.env, cwd=self.cwd, start_new_session=self.new_session)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.lines), daemon=True).start()
        tag = uuid.uuid4().hex
        self._send(f"echo __PL_PID_{tag}__ $$\n")
        line = self._wait(f"__PL_PID_{tag}__", START_SECONDS)
        if line is None: raise BoxError("the shell did not start")
        self.pid = int(line.split()[-1])
        self.start_dir = self.box.shell_dir(self)

    @staticmethod
    def _read(proc, lines):
        try:
            with proc.stdout:
                for raw in iter(proc.stdout.readline, b""):
                    lines.put(raw.decode("utf-8", "replace").rstrip("\n"))
        finally:
            lines.put(None)                                              # the shell ended

    def _send(self, text):
        try: self.proc.stdin.write(text.encode()); self.proc.stdin.flush(); return True
        except (BrokenPipeError, OSError, ValueError): return False

    def _wait(self, marker, seconds):
        """The first line that starts with marker within seconds; None when the shell ended or the time ran out."""
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0: return None
            try: line = self.lines.get(timeout=min(left, 1.0))
            except queue.Empty: continue
            if line is None: self.lines.put(None); return None
            if line.startswith(marker): return line

    def alive(self): return self.proc is not None and self.proc.poll() is None

    def run(self, script: str, seconds: float):
        """Run a command block. Returns {exit, seconds, timed_out, restarted, ended, out_chars, output}: exit is None when the
        command did not finish (timed_out) or the shell ended (ended: for example `exit`); restarted: the shell was started again in
        its start folder."""
        self.n += 1; tag = uuid.uuid4().hex; cmd, out = f"/tmp/.pl_cmd_{tag}", f"/tmp/.pl_out_{tag}"
        text = (f"cat > {cmd} <<'__PL_EOF_{tag}__'\n{script}\n__PL_EOF_{tag}__\n"
                f"source {cmd} > {out} 2>&1 < /dev/null; echo \"__PL_END_{tag}__ $?\"\n")
        t0 = time.monotonic(); sent = self._send(text)
        line = self._wait(f"__PL_END_{tag}__", seconds) if sent else None
        took = time.monotonic() - t0
        timed_out = line is None and self.alive()
        if timed_out: self.box.stop_group(self)
        if hasattr(self.box, "collect_output"):
            first, last, total = self.box.collect_output(cmd, out)
        else:
            first, last, total = self.box.read_head_tail(out)
            self.box.remove(cmd, out)
        ended = line is None and not timed_out
        restarted = False
        if line is None:
            self.close()
            self.start(); restarted = True
        return {"exit": int(line.split()[-1]) if line else None, "seconds": round(took, 2), "timed_out": timed_out,
                "restarted": restarted, "ended": ended, "out_chars": total, "output": show(first, last, total)}

    def close(self):
        if self.proc is not None:
            try: self.proc.stdin.close()
            except Exception: pass
            proc, self.proc = self.proc, None
            if proc.poll() is None:
                try: proc.kill()
                except ProcessLookupError: pass
            proc.wait(timeout=5)


class DockerBox:
    """The task's prebuilt image in a container of its own."""
    prefix = [THPOFF]                                                 # in front of the shell and of the test run (tb_env.py verify)

    def __init__(self, image, cpus=1, memory_mb=2048, name=None):
        self.image, self.cpus, self.memory_mb = image, cpus, memory_mb
        self.name = name or f"plearn-tb-{uuid.uuid4().hex[:12]}"
        self.slot = False; self.started = False

    def _docker(self, args, timeout, data=None, check=True):
        try: r = subprocess.run([DOCKER, *args], input=data, capture_output=True, timeout=timeout)
        except FileNotFoundError: raise BoxError(f"no docker command ({DOCKER}): Terminal-Bench needs Docker")
        except subprocess.TimeoutExpired: raise BoxError(f"docker {args[0]} did not end within {timeout} s")
        if check and r.returncode != 0:
            raise BoxError(f"docker {' '.join(args[:2])} failed: {r.stderr.decode('utf-8', 'replace')[-400:]}")
        return r

    def start(self):
        _SLOTS.acquire(); self.slot = True
        try:
            if self._docker(["image", "inspect", self.image], 60, check=False).returncode != 0:
                self._docker(["pull", self.image], PULL_SECONDS)
            self._docker(["run", "-d", "--name", self.name, "--label", "plearn=tbench", "--cpus", str(self.cpus),
                          "--memory", f"{int(self.memory_mb)}m", "--pids-limit", "4096", self.image, "sh", "-c", "sleep infinity"], START_SECONDS)   # at most 4,096 processes + threads
            self.started = True
            self._docker(["cp", str(thpoff_file()), f"{self.name}:{THPOFF}"], HELPER_SECONDS)
            rc, out = self.exec([*self.prefix, "sh", "-c", 'while read -r k v; do [ "$k" != THP_enabled: ] || echo "THP $v"; done < /proc/self/status'], HELPER_SECONDS)
            if rc != 0 or out.split() != [b"THP", b"0"]: raise BoxError(f"2 MB pages are not off in the container (rc={rc}, {out[-200:]!r})")
        except Exception:
            self.stop(); raise
        return self

    def shell(self):
        return Shell(self, [DOCKER, "exec", "-i", self.name, *self.prefix, "setsid", "-w", "bash", "-l"])

    def exec(self, argv, timeout, data=None, merge=True):
        """(exit code, stdout + stderr, or stdout alone) of argv run in the container as root, in the image's working folder."""
        r = self._docker(["exec", "-i", "-u", "root", self.name, *argv], timeout, data=data, check=False)
        return r.returncode, (r.stdout + r.stderr) if merge else r.stdout

    def shell_dir(self, sh):
        rc, out = self.exec(["sh", "-c", f"readlink /proc/{sh.pid}/cwd"], HELPER_SECONDS)
        return out.decode("utf-8", "replace").strip() or "/"

    def stop_group(self, sh):
        """Stop a timed-out command: TERM, then KILL, to the shell's process group (the shell and what it started)."""
        self.exec(["bash", "-c", f"kill -TERM -- -{sh.pid} 2>/dev/null; sleep 2; kill -KILL -- -{sh.pid} 2>/dev/null; true"], HELPER_SECONDS)

    def collect_output(self, cmd, path):
        """Read bounded output and unlink both transient files in one exec."""
        script = (
            'if [ -f "$1" ]; then wc -c < "$1" || exit 1; else echo 0; fi; '
            f'head -c {OUT_HEAD + OUT_TAIL} "$1" 2>/dev/null; '
            "printf '\\n__PL_SPLIT__\\n'; "
            f'tail -c {OUT_TAIL} "$1" 2>/dev/null; '
            'rm -f -- "$1" "$2"'
        )
        rc, data = self.exec(["sh", "-c", script, "collect", path, cmd], 120, merge=False)
        if rc or b"\n__PL_SPLIT__\n" not in data:
            raise BoxError(f"collecting command output failed (rc={rc})")
        count, _, body = data.partition(b"\n")
        if not count.strip().isdigit():
            raise BoxError("invalid output size")
        total = int(count)
        n = min(total, OUT_HEAD + OUT_TAIL)
        marker = b"\n__PL_SPLIT__\n"
        if body[n:n + len(marker)] != marker or len(body) != n + len(marker) + min(total, OUT_TAIL):
            raise BoxError("incomplete command output")
        if total <= n:
            return body[:n], None, total
        return body[:OUT_HEAD], body[-OUT_TAIL:], total

    def read_head_tail(self, path):
        """(first bytes, last bytes or None, total bytes) of a file: all of it in first when it has at most OUT_HEAD + OUT_TAIL."""
        rc, out = self.exec(["sh", "-c", f"if [ -f {path} ]; then wc -c < {path}; else echo 0; fi; "
                             f"head -c {OUT_HEAD + OUT_TAIL} {path} 2>/dev/null; printf '\\n__PL_SPLIT__\\n'; "
                             f"tail -c {OUT_TAIL} {path} 2>/dev/null"], 120, merge=False)
        return _head_tail(out)

    def remove(self, *paths): self.exec(["rm", "-f", *paths], HELPER_SECONDS)

    def put_dir(self, local_dir, path):
        """Copy a local folder's contents into the container's folder path (made first)."""
        self.exec(["mkdir", "-p", path], HELPER_SECONDS)
        self._docker(["cp", f"{local_dir}/.", f"{self.name}:{path}"], 600)

    def read_file(self, path, limit=1 << 20):
        rc, out = self.exec(["sh", "-c", f"test -f {path} && head -c {limit} {path}"], 120)
        return out if rc == 0 else None

    def stop(self):
        if self.started:
            try: self._docker(["rm", "-f", self.name], 120, check=False)
            except Exception: pass
            self.started = False
        if self.slot: _SLOTS.release(); self.slot = False


def _head_tail(out):
    """(first bytes, last bytes or None, total bytes) from the output of DockerBox.read_head_tail's command."""
    count, _, rest = out.partition(b"\n")
    try: total = int(count.strip() or b"0")
    except ValueError: total = 0
    a, _, b = rest.rpartition(b"\n__PL_SPLIT__\n")
    if total <= OUT_HEAD + OUT_TAIL: return a[:total], None, total
    return a[:OUT_HEAD], b[-OUT_TAIL:], total


class LocalBox:
    """A folder on this machine standing in for a container (the tests of this repository; no isolation). Absolute paths of the
    harness (put_dir, read_file) are under its root; the shell runs bash in root/<workdir> and sees PL_ROOT."""

    def __init__(self, workdir="/app", files=None):
        self.root = Path(tempfile.mkdtemp(prefix="plearn-tb-")); self.workdir = workdir
        (self.root / workdir.lstrip("/")).mkdir(parents=True, exist_ok=True)
        for rel, text in (files or {}).items():
            p = self.root / rel.lstrip("/"); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)

    def start(self): return self
    def _env(self): return {**os.environ, "PL_ROOT": str(self.root), "HOME": str(self.root)}
    def shell(self):
        return Shell(self, ["bash", "--noprofile", "--norc"], env=self._env(), cwd=str(self.root / self.workdir.lstrip("/")),
                     new_session=True)

    def exec(self, argv, timeout, data=None, merge=True):
        try: r = subprocess.run(argv, input=data, capture_output=True, timeout=timeout, env=self._env(),
                                cwd=str(self.root / self.workdir.lstrip("/")))
        except subprocess.TimeoutExpired: return 124, b""
        return r.returncode, (r.stdout + r.stderr) if merge else r.stdout

    def shell_dir(self, sh): return self.workdir
    def stop_group(self, sh):
        for s in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(sh.pid, s)
            except (ProcessLookupError, PermissionError): break          # gone (macOS: EPERM once only zombies are left)
            time.sleep(0.5)

    def read_head_tail(self, path):
        p = Path(path)
        if not p.exists(): return b"", None, 0
        data = p.read_bytes(); total = len(data)
        if total <= OUT_HEAD + OUT_TAIL: return data, None, total
        return data[:OUT_HEAD], data[-OUT_TAIL:], total

    def remove(self, *paths):
        for p in paths: Path(p).unlink(missing_ok=True)

    def put_dir(self, local_dir, path):
        dst = self.root / path.lstrip("/"); dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_dir, dst, dirs_exist_ok=True)

    def read_file(self, path, limit=1 << 20):
        p = self.root / path.lstrip("/")
        return p.read_bytes()[:limit] if p.is_file() else None

    def stop(self): shutil.rmtree(self.root, ignore_errors=True)
