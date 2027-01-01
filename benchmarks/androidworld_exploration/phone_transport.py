"""One phone per worker lane, local Docker or Docker over an SSH alias."""
import os
import re
import subprocess


class RelayUnavailable(ConnectionError):
    pass


def open_link(slot):
    if type(slot) is not int or slot not in range(30):
        raise ValueError("invalid phone slot")
    args = ["docker", "exec", "-i", f"aw-exploration-{slot}",
            "flock", "-n", "/tmp/aw-client.lock", "python3", "-Bu", "/aw/control/client.py"]
    host = os.environ.get("AW_HOST", "")
    if host:
        if not re.fullmatch(r"[a-zA-Z0-9_][A-Za-z0-9_.@-]*", host):
            raise ValueError("AW_HOST must be an SSH host or alias")
        args = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3", host, *args]
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")


def _close(processes):
    for proc in processes:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
        finally:
            proc.stdout.close()
