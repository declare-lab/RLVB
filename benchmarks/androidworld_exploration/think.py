"""Two-stage Qwen generation. Only the final response enters the GUI and history."""
from study import MAX_THINK, EFFORT, GENERATION, digest, seal
from urllib.error import URLError
from http.client import HTTPException
import time

CLOSE='\n</think>\n\n'
OPEN='<|im_start|>assistant\n<think>\n'


def emit(srv,payload,folder,i,part):
    for attempt in range(3):
        if srv.proc.poll() is not None:raise RuntimeError('missing model server')
        try:
            result=srv._post('/generate',payload,timeout=600)
        except (OSError,HTTPException,URLError) as exc:
            seal(folder/'transport'/f'{i}-{part}-{attempt}.json',dict(reason=type(exc).__name__,at=time.time()))
            if attempt==2:raise
            time.sleep(2*(attempt+1))
            continue
        (row,),=result
        assert row['finish'] in ('stop','length') and isinstance(row['text'],str)
        return row['text'],row['finish']


def submit(srv,body,folder,i,proc):
    item,=body['requests']
    cap={1:256,2:512}[len(item['images'])]
    assert item['prompt'].endswith(OPEN)
    assert all(body[k]==v for k,v in dict(GENERATION,max_tokens=cap).items())
    start=time.monotonic()
    thought,end=emit(srv,dict(body,max_tokens=MAX_THINK,stop=['</think>']),folder,i,'thinking')
    assert '</think>' not in thought
    meta=dict(max_tokens=MAX_THINK,effort=EFFORT,finish=end,cut=end=='length',
              tokens=len(proc.tokenizer.encode(thought,add_special_tokens=False)),chars=len(thought),
              seconds=round(time.monotonic()-start,3),response_cap=cap)
    tail=dict(item,prompt=item['prompt']+thought+CLOSE)
    # Retain only metadata and the final answer. Do not parse any JSON inside thinking.
    answer,finish=emit(srv,dict(body,requests=[tail]),folder,i,'answer')
    return answer,finish,meta


def verify(t):
    r=t['thinking']
    assert r['response_cap']=={1:256,2:512}[len(t['images'])]
    assert r['max_tokens']==MAX_THINK and r['effort']==EFFORT
    assert r['finish'] in ('stop','length') and r['cut']==(r['finish']=='length')
    assert r['chars']>=0 and r['tokens']>=0 and r['seconds']>=0
    return int(r['cut'])
