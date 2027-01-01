"""AndroidWorld-Exploration. Retry only incomplete attempts with an explicit infrastructure exception."""
from phone_channel import *
from phone.response import prompt,system,CARRY_RULE,carried
import traceback
from urllib.error import URLError
from http.client import HTTPException
from phone.response import BELIEF
import think
def play(srv,proc,link,p,key,m,program,token,seed):
    start=time.monotonic()
    obs=link.start(key,m,token,seed)
    history=[]
    views=[]
    target=planned(seed,key)
    i=0
    invalid=cuts=beliefs=think_cuts=think_tokens=0
    while True:
        if obs['op']=='exception':
            seal(p/'infrastructure.json',obs)
            print('ENV ERROR',key,obs['diagnostic'][-380:],flush=True)
            return False
        if i:
            got=obs['previous']
            assert got==decision or (str(got['invalid']).startswith('environment:') and
                got['action']==decision['action'] and not decision['invalid'])
            seal(p/f'action-{i-1:02d}.json',got)
            invalid+=bool(got['invalid'])
            beliefs+=bool(got['belief'])
            history.append(remembered(i-1,views[-1],got))
        assert obs['hist']==fingerprint(history)
        if not i:
            goal=obs['goal']
            seal(p/'reset.json',dict(case=key,study_seed=seed,slot=link.slot,run=token,boot=link.boot,goal=goal,at=time.time()))
        assert obs['goal']==goal==target['goal']
        if obs['op']=='score':
            assert obs['study_seed']==seed
            verify_seen(obs,views)
            assert i>0 and i==obs['turns'] and obs['case']==key and obs['method']==m
            assert all(obs[k]==v for k,v in target.items())
            assert 0<=obs['score']<=1 and (obs['stop']!='limit' or i==obs['budget'])
            row=dict(**obs,program=program,run=token,invalid=invalid,beliefs=beliefs,cuts=cuts,thinking_cuts=think_cuts,thinking_tokens=think_tokens,
                     premature=obs['score']<1 and obs['stop']=='complete' and i<obs['budget'],
                     first_at=start,seconds=round(time.monotonic()-start,2),saved=time.time(),reconnects=link.restores)
            seal(p/'scored.json',row)
            print('GRADE',seed,key,m,obs['score'],obs['stop'],i,invalid,cuts,row['seconds'],flush=True)
            return True
        assert obs['op']=='screen' and i==obs['i']<target['budget']
        assert all(line in obs['user'] for line in history)
        user=obs['user']
        view=obs['view']
        views.append(view)
        assert i or view['page']=='home'
        assert user==prompt(goal,history,obs['ui'],m,obs['previous'],target['budget'])
        assert obs['common']==digest(prompt(goal,history,obs['ui'],'base',None,target['budget']).encode())
        text=render(proc,user,m)
        assert system(m) in text
        req,raw,mark=request(text,obs)
        seal(p/'images'/f'{i:02d}.png',raw)
        seal(p/'images'/f'{i:02d}-marks.png',mark)
        seal(p/'prompts'/f'{i:02d}.txt',user)
        begin=time.monotonic()
        answer,finish,meta=think.submit(srv,req,p,i,proc)
        think_cuts+=int(meta['cut']);think_tokens+=meta['tokens']
        decision=parsed(answer,obs['n'])
        cuts+=int(finish=='length')
        step=dict(i=i,view=view,ui=obs['ui'],reply=answer,thinking=meta,finish=finish,infer=round(time.monotonic()-begin,3),n=obs['n'],
            hist=obs['hist'],common=obs['common'],prompt=digest(text.encode()),images=req['requests'][0]['images'],
            user=digest(user.encode()),action=decision,at=time.time())
        seal(p/f'turn-{i:02d}.json',step)
        print('TURN',key,i,step['infer'],meta['tokens'],meta['finish'],(decision['action'] or {}).get('action_type','invalid'),flush=True)
        obs=link.perform(i,answer)
        i+=1
def verify_seen(r,views):
    s,k=r['study_seed'],r['case']
    assert len(views)==r['turns'] and views[0]['page']=='home'
    pages={q:{} for q in r['page_ids']}
    observed=exp.seen_rows(s,k,pages,views)
    assert observed['partial_views']==0
    observed['desk']=r['exploration']['desk']
    assert observed==r['exploration']
    for name in (r['order_hash'],observed['desk']):
        assert len(name)==64 and int(name,16)>0
def score_file(p,program):
    r=read(p);a=p.parent;k=r['case'];hist=[];inv=cuts=beliefs=tc=tt=0
    seed=r['study_seed']
    assert seed==read(a/'reset.json')['study_seed']==read(a/'start.json')['study_seed'] and p.parents[2].name==f'seed-{seed}'
    assert read(a/'reset.json')['run']==r['run']==read(a/'start.json')['run']
    assert r['program']==program and r['op']=='score' and r['turns']<=r['budget'] and 0<=r['score']<=1
    assert all(r[n]==v for n,v in planned(seed,k).items())
    last=None;views=[]
    for i in range(r['turns']):
        step=read(a/f'turn-{i:02d}.json')
        d=read(a/f'action-{i:02d}.json')
        tc+=think.verify(step);tt+=step['thinking']['tokens']
        assert step['i']==i and step['hist']==fingerprint(hist)
        assert parsed(step['reply'],step['n'])==step['action']
        if d!=step['action']:
            assert d['invalid'].startswith('environment:') and d['action']==step['action']['action']
        user=(a/'prompts'/f'{i:02d}.txt').read_text()
        assert digest(user.encode())==step['user'] and all(x in user for x in hist)
        assert user==prompt(r['goal'],hist,step['ui'],r['method'],last,r['budget'])
        assert step['common']==digest(prompt(r['goal'],hist,step['ui'],'base',None,r['budget']).encode())
        views.append(step['view'])
        last=d
        assert step['images']==[sha(a/'images'/f'{i:02d}{x}.png') for x in ('','-marks')]
        hist.append(remembered(i,step['view'],d))
        inv+=bool(d['invalid']);cuts+=step['finish']=='length';beliefs+=bool(d['belief'])
    assert (inv,cuts,beliefs,fingerprint(hist))==(r['invalid'],r['cuts'],r['beliefs'],r['hist'])
    assert (tc,tt)==(r['thinking_cuts'],r['thinking_tokens'])
    verify_seen(r,views)
    assert d==r['previous']
    if r['stop']=='limit':assert r['turns']==r['budget'] and r['score']==0
    else:assert d['action']==dict(action_type='status',goal_status=r['stop'])
    assert r['premature']==(r['score']<1 and r['stop']=='complete' and r['turns']<r['budget'])
    return r
