"""Runtime for CodeARC-Write only. Preserve model inputs and outputs across worker cuts."""
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def atomic(path, blob):
    tmp = path.with_suffix('.tmp.' + str(os.getpid()))
    tmp.write_bytes(blob)
    os.replace(tmp, path)

class Journal:
    """Append a record per completed turn, outside folders moved on job rollover."""
    def __init__(self, ep, task, spec, g, root, identity):
        self.ep = ep
        self.path = Path(root) / (task + '-' + str(ep.item['pid']) + '.jsonl')
        self.origin = len(ep.turns)
        self.key = digest([2, identity, task, spec, ep.item, ep.examples, ep.turns, ep.log,
                           g, ep.C, ep.K, ep.T, ep.per_turn, ep.one_line, ep.vbppo,
                           os.getenv("PL_VLLM_SEED"), os.getenv("PL_PRESENCE_PENALTY")])
        self.last = self.key
        if self.path.exists():
            self.restore()

    def restore(self):
        ep = self.ep
        data = self.path.read_bytes()
        # Only a torn final append may be discarded. Do not use corrupt records.
        if data and not data.endswith(b'\n'):
            data = data[:data.rfind(b'\n')+1]
            atomic(self.path, data)
        records = []
        last = self.key
        for line in data.splitlines():
            sig, rec = json.loads(line)
            idx, turn, entry, invalid, fallback = rec
            if (digest([last, rec]) != sig or idx != self.origin + len(records) + 1
                    or idx >= ep.T or turn['kind'] not in ('invalid','check','call')):
                raise ValueError('Turn checkpoint mismatch: '+str(self.path))
            last = sig
            records.append(rec)
        for _, turn, entry, invalid, fallback in records:
            if turn['kind'] == 'call':
                ep.calls.extend(map(tuple, entry['results']))
            if turn['kind'] == 'check':
                ep.checks.append({k:v for k,v in entry.items() if k!='kind'})
            ep.log.append(entry)
            ep.turns.append(turn)
            ep.note, ep.invalid, ep.fallback = turn['belief'], invalid, fallback
        self.last = last
        if records:
            print('CW restored', self.path.name, len(records), 'turns', flush=True)

    def save(self):
        ep = self.ep
        if ep.done:
            return
        rec = [len(ep.turns), ep.turns[-1], ep.log[-1], ep.invalid, ep.fallback]
        sig = digest([self.last, rec])
        with self.path.open('ab') as f:
            f.write((json.dumps([sig, rec], separators=(',', ':'))+'\n').encode())
        self.last = sig

    def finish(self):
        # Caller has already closed the completed row in the partial results file.
        self.path.unlink(missing_ok=True)

class Admission:
    """Keep the same episodes resident across turns. Park surplus at safe boundaries."""
    fields = re.compile(r'Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%')
    def __init__(self, out, maximum, enabled):
        self.maximum = maximum
        self.path = Path(out)/'vllm.log'
        self.enabled = enabled and maximum >= 40
        self.floor = min(maximum, 40)
        self.limit = min(maximum, 48) if self.enabled else maximum
        self.cv = threading.Condition()
        self.active = set()
        self.next_check = 0
        self.change_at = time.monotonic()
        self.hot = self.cool = 0
        self.offset = 0

    def sample(self, wait, kv, now):
        self.hot = self.hot+1 if kv>=94 or (wait>=3 and kv>88) else 0
        self.cool = self.cool+1 if kv<66 and not wait else 0
        new = self.limit
        if self.hot>=3 and now-self.change_at>=60:
            new = max(self.floor, self.limit-8)
        elif self.cool>=12 and now-self.change_at>=180:
            new = min(self.maximum, self.limit+4)
        if new!=self.limit:
            print('CW concurrency',self.limit,'->',new,'KV',kv,'wait',wait,flush=True)
            self.limit, self.change_at = new, now
            self.hot = self.cool = 0

    def check(self):
        now = time.monotonic()
        if now < self.next_check: return
        self.next_check = now + 5
        try:
            with self.path.open('rb') as f:
                if f.seek(0, 2)<self.offset: self.offset=0
                f.seek(self.offset)
                for line in f:
                    if not line.endswith(b'\n'): break
                    self.offset+=len(line)
                    match=self.fields.search(line.decode(errors='replace'))
                    if match: self.sample(int(match[2]),float(match[3]),now)
        except OSError:
            pass  # Missing telemetry keeps a bounded level of concurrency.

    def enter(self):
        if not self.enabled: return
        who = threading.get_ident()
        with self.cv:
            self.check()
            if who in self.active:
                if len(self.active)<=self.limit: return
                self.active.remove(who)
            while len(self.active)>=self.limit:
                self.cv.wait(5)
                self.check()
            self.active.add(who)

    def leave(self):
        if not self.enabled: return
        with self.cv:
            self.active.discard(threading.get_ident())
            self.cv.notify_all()

def check_rows(rows, task, specs):
    from plearn.tasks.codearc.write_env import load, load_resume
    items = load(task.env_args['data'])
    resume = task.env_args.get('resume')
    replay = load_resume(resume) if resume else {}
    seen=set()
    for r in rows:
        s=r['spec']
        if not isinstance(s,list) or len(s)!=2 or s[0]!='test' or type(s[1])!=int or not 0<=s[1]<len(items):
            raise ValueError('Unexpected CodeARC spec')
        pid=items[s[1]]['pid']
        if ('error' in r or r['pid']!=pid or pid in seen or r['success'] not in (0,1)
                or bool(r['success'])!=r['correct'] or len(r['turn_log'])!=r['turns']
                or not 1<=r['turns']<=162 or (resume and (pid not in replay or r.get('resumed')!=len(replay[pid])))):
            raise ValueError(f'Invalid or duplicate CodeARC row: {task.name} {s}')
        seen.add(pid)
    if seen!={items[s[1]]['pid'] for s in specs} or len(seen)!=len(specs):
        raise ValueError('Missing or extra CodeARC episodes: '+task.name)

def export_parts(out, unit, kind):
    """Expose complete part directories only. Never silently accept a stale export."""
    out=Path(out)
    for t,metrics in unit['tasks'].items():
        part=out.parent/(('cwr' if kind=='cwr' else 'cw')+t[-1])
        doc={**unit, 'tasks':{t:metrics}, 'merged_unit':str(out)}
        files=('results.json','eval.out',t+'.jsonl')
        if part.exists():
            import filecmp
            if (json.loads((part/'unit.json').read_text())!=doc or
                not all(filecmp.cmp(out/f,part/f,shallow=False) for f in files)):
                raise ValueError('Conflicting existing export '+str(part))
            continue
        tmp=Path(tempfile.mkdtemp(dir=out.parent,prefix='.cw-export-'))
        for f in files:
            shutil.copyfile(out/f,tmp/f)
        (tmp/'unit.json').write_text(json.dumps(doc,indent=1))
        tmp.rename(part)
        print('CW exported',part,metrics['episodes'])
