"""Exercise the worker and verifier beyond the native cap without a model or device."""
import tempfile,contextlib,io
from pathlib import Path
from unittest.mock import patch
import android as game
import study
from phone.response import prompt,parsed,digest,fingerprint,remembered,system
from phone import explore as exp

class Driver:
    slot=0
    boot='unscored'
    restores=0
    def __init__(self,mode):
        self.mode=mode
    def start(self,k,m,token,s):
        self.k=k;self.m=m;self.s=s
        self.h=[];self.prev=None;self.rows=[]
        self.spec=study.planned(s,k)
        self.goal=self.spec['goal']
        self.pages=exp.board(s,k,{j:'Unscored '+j for j in exp.FAMILY})
        self.path=exp.route(s,k,self.pages)
        return self.screen(0)
    def screen(self,i):
        page=self.path[min(i,len(self.path)-1)]
        view=dict(page=page,visible=self.pages[page]['body'],outside=False)
        self.rows.append(view)
        get=lambda m:prompt(self.goal,self.h,'visible ui',m,self.prev,self.spec['budget'])
        return dict(op='screen',goal=self.goal,hist=fingerprint(self.h),user=get(self.m),
                    common=digest(get('base').encode()),n=1,ui='visible ui',previous=self.prev,i=i,view=view)
    def perform(self,i,answer):
        d=parsed(answer,1)
        assert not d['invalid']
        self.h.append(remembered(i,self.rows[-1],d));self.prev=d
        if i+1==self.spec['budget'] or d['action']['action_type']=='status':
            return dict(op='score',study_seed=self.s,**self.spec,case=self.k,method=self.m,turns=i+1,
                score=0.0,stop=self.mode,previous=d,hist=fingerprint(self.h),page_ids=list(self.pages),
                order_hash='5'*64,exploration=exp.seen_rows(self.s,self.k,self.pages,self.rows))
        return self.screen(i+1)
def exercise(s,k,m,mode):
    cap=study.limit(s,k)
    native=study.inventory(s)[k]['budget']
    def fake(srv,body,p,i,proc):
        belief='Possible: record still unknown\n' if m!='base' else ''
        action='{"action_type":"wait"}'
        if mode=='complete' and i==cap-2:action='{"action_type":"status","goal_status":"complete"}'
        return belief+'ACTION: '+action,'stop',dict(tokens=3,max_tokens=8192,chars=7,seconds=.4,
                response_cap=512,effort='medium',finish='stop',cut=False)
    img=b'not-an-image'
    with tempfile.TemporaryDirectory() as td:
        a=Path(td)/('seed-'+str(s))/k/'attempt-0'
        study.seal(a/'start.json',dict(study_seed=s,run='budget-test'))
        with patch.object(game,'render',side_effect=lambda proc,user,m:system(m)+user), \
             patch.object(game,'request',return_value=({'requests':[{'images':[digest(img)]*2}]},img,img)), \
             patch.object(game.think,'submit',side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
            assert game.play(None,None,Driver(mode),a,k,m,'unscored','budget-test',s)
        row=game.score_file(a/'scored.json','unscored')
        assert native<row['turns']==cap-(mode=='complete')
        assert row['premature']==(mode=='complete') and (a/f'turn-{native:02d}.json').exists()
def test():
    assert __debug__
    reps={}
    for seed in study.ORDER:
        for k in study.inventory(seed):
            task=study.planned(seed,k)
            cap=task['budget']
            assert 50<=cap<=150 and cap==exp.budget(study.inventory(seed),k)
            assert cap>=study.inventory(seed)[k]['budget']+30
            reps.setdefault(cap,(seed,k))
    assert len(reps)==10
    for n,(cap,(s,k)) in enumerate(sorted(reps.items())):
        exercise(s,k,study.METHODS[n%3],'limit')
        exercise(s,k,study.METHODS[(n+1)%3],'complete')
    print('PASSED worker through all ten caps, original boundaries, early completion, verification and timing')
if __name__=='__main__':test()
