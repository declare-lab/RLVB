"""The side model of the AgentClinic tests (README.md beside this file): AgentClinic's patient, measurement reader and, for the
MedQA cases, moderator (the judge of the diagnosis), through an OpenAI-compatible chat API. The default is a local vLLM server of Qwen3-30B-A3B-Instruct-2507.

Environment:
  AGENTCLINIC_MODEL        Qwen3-30B-A3B-Instruct-2507 (default) | Qwen3.8-27B | deepseek-flash | another id (needs AGENTCLINIC_URL)
  AGENTCLINIC_URL          the OpenAI base URL, for example http://HOST:8000/v1 (required for the local models)
  AGENTCLINIC_ENV_FILE     a .env file with the API key, when the profile needs one (deepseek-flash: DEEPSEEK_API_KEY)
  AGENTCLINIC_TEMPERATURE  0.05, AGENTCLINIC_MAX_TOKENS 200 (AgentClinic's own values for its side models)
  AGENTCLINIC_TIMEOUT 120, AGENTCLINIC_RETRIES 3, AGENTCLINIC_CONCURRENCY 32 (calls at once, over all episodes of the process)
The key is read at call time and never written to a row or a log.
"""
from __future__ import annotations
import json, os, random, re, threading, time, urllib.error, urllib.request

PROFILES = {
    "Qwen3-30B-A3B-Instruct-2507": {"url": "", "key_env": "", "extra_body": {}},
    "Qwen3.8-27B": {"url": "", "key_env": "", "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    "deepseek-flash": {"url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY", "extra_body": {"thinking": {"type": "disabled"}}},
}
DEFAULT_MODEL = "Qwen3-30B-A3B-Instruct-2507"
RETRY_CODES = (408, 409, 425, 429, 500, 502, 503, 504)


class SideModelError(RuntimeError):
    """The side model gave no reply after the retries: the episode fails with this error (the evaluator keeps the others)."""


def read_env_file(path):
    """{KEY: VALUE} of a .env file (KEY=VALUE lines, '#' comments, optional 'export ', optional quotes)."""
    out = {}
    if not path or not os.path.isfile(path): return out
    with open(path) as f: lines = f.read().splitlines()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1); k = k.strip()
        if k.startswith("export "): k = k[len("export "):].strip()
        out[k] = v.strip().strip("'\"")
    return out


def config(env=None):
    """The side model's settings from the environment, over the model's profile (the key itself is not in the result)."""
    env = os.environ if env is None else env
    model = env.get("AGENTCLINIC_MODEL") or DEFAULT_MODEL
    p = PROFILES.get(model, {"url": "", "key_env": "", "extra_body": {}})
    return {"model": model, "url": str(env.get("AGENTCLINIC_URL") or p["url"]).rstrip("/"), "key_env": p["key_env"],
            "env_file": env.get("AGENTCLINIC_ENV_FILE", ""), "extra_body": p["extra_body"],
            "temperature": float(env.get("AGENTCLINIC_TEMPERATURE", 0.05)), "max_tokens": int(env.get("AGENTCLINIC_MAX_TOKENS", 200)),
            "timeout": float(env.get("AGENTCLINIC_TIMEOUT", 120)), "retries": int(env.get("AGENTCLINIC_RETRIES", 3)),
            "concurrency": int(env.get("AGENTCLINIC_CONCURRENCY", 32))}


def api_key(c, env=None):
    """The API key: the variable key_env of the process environment, else of the env file; '' when the model needs none."""
    if not c.get("key_env"): return ""
    env = os.environ if env is None else env
    return env.get(c["key_env"]) or read_env_file(c.get("env_file")).get(c["key_env"], "")


class Chat:
    """One side model; thread-safe (the episodes of a run share one Chat and its limit on calls at once)."""
    def __init__(self, c=None):
        self.c = c or config()
        if not self.c["url"]:
            raise SideModelError(f"AGENTCLINIC_URL is not set: the side model {self.c['model']} needs an OpenAI-compatible server "
                                 "(see plearn/tasks/agentclinic/README.md and set AGENTCLINIC_URL=http://HOST:PORT/v1)")
        self.key = api_key(self.c)
        if self.c["key_env"] and not self.key: raise SideModelError(f"{self.c['model']} needs {self.c['key_env']} (environment or AGENTCLINIC_ENV_FILE)")
        self.sem = threading.Semaphore(max(1, self.c["concurrency"]))

    def __call__(self, system, user):
        """The reply text to one (system, user) exchange, as AgentClinic's query_model sends it and reads it: every run of white
        space becomes one space (query_model: re.sub("\\s+", " ", answer)), and the ends are stripped. SideModelError after the
        retries."""
        body = {"model": self.c["model"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": self.c["temperature"], "max_tokens": self.c["max_tokens"], **self.c["extra_body"]}
        data = json.dumps(body).encode(); err = ""
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        with self.sem:
            for k in range(self.c["retries"] + 1):
                try:
                    req = urllib.request.Request(self.c["url"] + "/chat/completions", data=data, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=self.c["timeout"]) as r: out = json.loads(r.read().decode())
                    text = out["choices"][0]["message"]["content"]
                    if isinstance(text, str): return re.sub(r"\s+", " ", text).strip()
                    err = "content is not text"
                except urllib.error.HTTPError as e:
                    err = f"HTTP {e.code}"
                    if e.code not in RETRY_CODES: break
                except Exception as e:                                    # its type only, never the request or its headers
                    err = type(e).__name__
                if k < self.c["retries"]: time.sleep(min(30.0, 2.0 ** k) * (0.5 + random.random()))
        raise SideModelError(f"side model {self.c['model']}: no reply ({err})")


_CHAT, _LOCK = [], threading.Lock()


def shared():
    """The process's one Chat (made on first use, from the environment)."""
    with _LOCK:
        if not _CHAT: _CHAT.append(Chat())
        return _CHAT[0]


def reset():
    """Forget the shared Chat (the tests change the environment between cases)."""
    with _LOCK: _CHAT.clear()
