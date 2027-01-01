"""AndroidWorld-Exploration, with disjoint device assignments."""
from phone.response import digest,fingerprint,METHODS
D=__import__('pathlib').Path(__file__).resolve().parent
COMMIT='55ddaf5edc6f6c25673aed343907d5b9dca66f84'
GENERATION=dict(max_tokens=512,n=1,temperature=0.0,top_p=0.7,top_k=-1,stop=[],priority=0,use_adapter=False)
IMAGE_SIZE=dict(shortest_edge=65536,longest_edge=16777216)
from collections import Counter
from functools import lru_cache
import sys
from pathlib import Path
import json
import os
import socket
import time
import tempfile

if not __debug__:
    raise RuntimeError("Python assertions must be enabled")
DATA_KEY='9b72d0ab8bdaa74713dfc81e2fc516c252636bc5e4ed7e070fa89d129f569e6e'
SLOTS = [str(i) for i in range(10)]
PARTS = [(m,i,n) for i in range(4) for m,n in zip(METHODS,(3,3,4),strict=True) if i<n]
JOBS = {z:f'{m}-{i}-of-{n}' for z,(m,i,n) in zip(SLOTS,PARTS,strict=True)}
UNITS = {JOBS[z]:(z,*part) for z,part in zip(SLOTS,PARTS,strict=True)}
assert len(UNITS)==10 and len(set(JOBS.values()))==10
MODELS = {m:'Qwen3.8-27B-RLVB' if m=='rlvb' else 'Qwen38-27B' for m in METHODS}
THREADS = 4
ORDER = (1,0,2,3,4)
MAX_THINK=8192
EFFORT='medium'
from phone import explore as exp
from phone.explore import VERSION
FIXTURES='a8a7afc75273eeb65a2baa5abbf829dbd7061a944679daae3f5242a1069570fc'
def limit(s,k):
    return exp.budget(inventory(s),k)
def planned(s,k):
    return dict(seed=inventory(s)[k]['seed'],budget=limit(s,k),goal=exp.goal(exp.params(s,k)['project']))


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return digest(path.read_bytes())


def seal(path, data):
    """Atomic first writer. Independent retries may verify the bytes, never replace them."""
    path.parent.mkdir(exist_ok=True,parents=True,mode=0o700)
    if isinstance(data, str):
        raw=data.encode()
    elif isinstance(data, bytes):
        raw=data
    else:
        raw=(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.exists():
        assert not path.is_symlink() and path.read_bytes()==raw, path
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,prefix='.writing.') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.link(out.name,path)
    except FileExistsError:
        assert not path.is_symlink() and path.read_bytes()==raw, path
    finally:
        Path(out.name).unlink()


@lru_cache(maxsize=1)
def inventories():
    reg=D/'roster.json'
    assert sha(reg)==DATA_KEY
    db=read(reg)
    assert len(db)==116 and sum(v['budget'] for v in db.values())==2349
    assert set(ORDER)==set(range(5))
    out={}
    for seed in ORDER:
        out[str(seed)]={case:dict(budget=v['budget'],seed=int(digest(f'{seed}_{case}_0'.encode()),16)%(2**32))
                        for case,v in db.items()}
    assert out['1']==db
    return out

def inventory(seed=1):
    assert type(seed)==int and seed in ORDER
    return inventories()[str(seed)]

def phones(u):
    # Interleave all methods on the available devices. Phone identity never enters the prompt.
    return [[1,21,0,10],[7,24,2,12],[11,4,17],[3,26,20],[8,27,22],[13,5,18],
            [6,15,28],[9,23,29],[14,19],[16,25]][SLOTS.index(UNITS[u][0])]

@lru_cache(maxsize=5)
def allocate(seed):
    db=inventory(seed)
    buckets=[[] for _ in range(10)]
    cost=[0]*10
    for key in sorted(db,key=lambda k:(-db[k]['budget'],digest(f'{seed}_{k}'.encode()))):
        j=min(range(10),key=lambda i:(cost[i],len(buckets[i]),i))
        buckets[j].append(key)
        cost[j]+=db[key]['budget']+26
    return [sorted(row,key=lambda k:digest(f'{seed}_{k}'.encode())) for row in buckets]

def cases(u,slot,seed):
    assert slot in phones(u)
    m=UNITS[u][1]
    offsets=[phones(t)[j] for j in range(4) for t in UNITS if UNITS[t][1]==m and j<len(phones(t))]
    return list(allocate(seed)[offsets.index(slot)])
def tasks(u):
    return [(s,k) for s in ORDER for i in phones(u) for k in cases(u,i,s)]
def check_population():
    assert sorted(i for u in UNITS for i in phones(u))==list(range(30))
    for m in METHODS:
        units=[u for u in UNITS if UNITS[u][1]==m]
        ids=[x for u in units for x in tasks(u)]
        assert len(ids)==len(set(ids))==580 and set(ids)=={(s,k) for s in ORDER for k in inventory(s)}
        assert max(len(phones(u)) for u in units)<=THREADS
        for seed in ORDER:
            assert set(inventory(seed))==set(exp.FAMILY)
            assert all(limit(seed,k)>=inventory(seed)[k]['budget']+30 for k in inventory(seed))
    assert all(Counter(limit(s,k) for k in inventory(s))==Counter({50:64,52:8,54:4,64:12,70:4,78:4,80:4,90:8,108:4,150:4}) for s in ORDER)
    return inventory()
def processor(model,*,dry=False):
    from transformers import AutoProcessor
    proc=AutoProcessor.from_pretrained(str(model),local_files_only=True)
    assert all(getattr(proc.image_processor.size,side)==v for side,v in IMAGE_SIZE.items())
    from phone_channel import render
    text=render(proc,'Hello','base')
    assert 'Hello' in text
    return proc
