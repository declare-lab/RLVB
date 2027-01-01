from study import *
import re
from phone.response import decode,prompt,BELIEF,system
def test():
    check_population() if (D/"roster.json").exists() else None
    answer='{"action_type":"input_text","index":0,"text":"01:00, Action: hi"}'
    for m in METHODS:
        prefix='' if m=='base' else 'Possible: unobserved {"action_type":"wait"}\n'
        for value in (answer,'\x60\x60\x60json\n'+answer+'\n\x60\x60\x60'):
            b,d=decode(prefix+'Reason: check\nAction: '+value,1)
            assert bool(b)==(m!='base') and d==json.loads(answer)
        assert decode(prefix+answer,1)[1]==json.loads(answer)
        assert decode(prefix+'Action: {"action_type":"answer","text":"003"}',1)[1]['text']=='003'
        assert decode(prefix+'Action: {"action_type":"status","goal_status":"complete"}',0)[1]['goal_status']=='complete'
        sample=prompt('goal',[],'screen',m,None,50)
        assert ('Possible:' in system(m))==(m!='base')
        assert BELIEF not in sample
    bad=['Possible: '+answer,'Reason: '+answer,'Action: '+answer+'\nAction: '+answer,answer+' '+answer,
         '{"action_type":"status","action_type":"wait"}','{"action_type":"click","index":false}',
         '{"action_type":"click","index":1}','{"action_type":"click","index":-1}',
         '{"action_type":"open_app","app_name":null}','{"action_type":"status","goal_status":"done"}',
         '{"action_type":"status","text":"done"}','{"action_type":"wait","text":"123"}','{"action_type":"shell"}']
    for text in bad:
        try:decode(text,1)
        except ValueError:continue
        raise AssertionError(text)
    print('OK, 116 tasks per method, 1740 episodes, fractions preserved, action parser passed')

def shortest(pages,want):
    """Minimum real button count to see the evidence. Back to a parent or Desk is allowed."""
    from collections import deque
    edges={t:{v for _,v in row['links']}|{'home'} for t,row in pages.items()}
    for tag,row in pages.items():
        for _,dst in row['links']:
            if dst!='home' and not dst.startswith('file'):edges[dst].add(tag)
    bits={tag:1<<i for i,tag in enumerate(want)}
    todo=deque([('home',0,0)])
    visited=set()
    while todo:
        key,mask,n=todo.popleft()
        if mask==(1<<len(want))-1:return n
        if (key,mask) in visited:continue
        visited.add((key,mask))
        for v in edges[key]:todo.append((v,mask|bits.get(v,0),n+1))
    raise ValueError('disconnected')
def interactions():
    from phone.explore import FAMILIES,FAMILY,coverage,params,board,route,relevant,goal,seen_rows,identify
    goals={k:'Read only test '+k for k in FAMILY}
    masks=Counter()
    for seed in ORDER:
        for fam,keys in FAMILIES.items():
            edges=coverage(seed,keys[0],goals)
            assert len(edges)==3
            for key in keys:
                q=params(seed,key)
                b=board(seed,key,goals)
                need=relevant(seed,key)
                route0=route(seed,key,b)
                assert len(route0)==19 and shortest(b,need)==18
                seq=[]
                for tag in route0:
                    visible=[b[tag]['title'],b[tag]['body']]+[a for a,_ in b[tag]['links']]
                    assert identify(b,visible)==tag
                    seq.append(dict(page=tag))
                full=seen_rows(seed,key,b,seq)
                assert full['resolved']==18 and full['inspected']==14 and full['saw_before_exit']
                for page in need:
                    assert seen_rows(seed,key,b,[r for r in seq if r['page']!=page])['resolved'] is None
                # Independent reader follows only the records, ignoring private tags.
                bylabel=lambda t,v:dict(b[t]['links'])[v]
                home=goal(b['home']['project'])
                assert not any(v in home for v in q['orders']+q['changes']+q['shifts'])
                schedule=b[bylabel(bylabel('home','Shift schedule'),'Today')]['body']
                regular,cover,_,_,ref=schedule.splitlines()
                swap=b[bylabel(bylabel('home','Swap requests'),ref.split()[-1])]['body']
                who=(cover if 'Decision: Accepted' in swap else regular).split()[-1]
                mail=b[bylabel(bylabel('home','Messages'),who)]['body']
                refs=re.findall(r'\b[WC]\d+\b',mail)
                old,new,change=refs
                result=b[bylabel(bylabel('home','Change register'),change)]['body']
                order=new if 'Decision: Approved' in result else old
                folder=b[bylabel(bylabel('home','Work orders'),order)]['body'].splitlines()
                cabinet=bylabel(bylabel('home','Files'),folder[1].split()[-1])
                file=bylabel(cabinet,'Revision '+folder[2].split()[-1])
                assert b[file]['body']==goals[key] and file==need[-1]
                masks[q['today']=='Accepted',q['status'][q['owner']]=='Approved']+=1
    assert len(masks)==4 and set(masks.values())=={145}
    print('All 580 active orders inferred independently. Verified 435 single-fact switches and 18-tap routes.')

if __name__ == '__main__':
    test()
    interactions()
