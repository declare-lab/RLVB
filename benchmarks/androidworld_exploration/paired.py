"""Pre-specified two-sided tests at the four-task project level with paired seeds."""
from collections import Counter
from math import comb
def sign_flip(differences):
    """Exact distribution when method labels are swapped jointly across seeds for each task."""
    dist=Counter({0:1})
    values=list(differences)
    assert values and all(type(v)==int for v in values)
    for x in values:
        if not x:continue
        step=Counter()
        for old,n in dist.items():
            step[old+x]+=n
            step[old-x]+=n
        dist=step
    t=abs(sum(values))
    return sum(n for x,n in dist.items() if abs(x)>=t)/sum(dist.values())
def adjust(pair):
    first,second=sorted(pair,key=pair.get)
    p=min(1.,pair[first]*2)
    return {first:p,second:max(p,pair[second])}
def paired(rows,names,seeds,families=None):
    """Full data only. Pooling five results for a task preserves paired task dependence."""
    names=sorted(names)
    assert len(set(seeds))==len(seeds)==5 and len(set(names))==len(names)==116
    assert len(rows)==1740
    assert {m for m,_,_ in rows}=={'rlvb','base','belief'}
    def compare(control,metric):
        def value(r):
            if metric=='accuracy':return int(r['score']==1)
            return int(r['premature'])
        delta=[[value(rows['rlvb',s,k])-value(rows[control,s,k]) for s in seeds] for k in names]
        sums=[sum(line) for line in delta]
        combined=[v for x in delta for v in x]
        if families is None:clusters=sums
        else:
            counts=dict(zip(names,sums))
            assert len(families)==29 and sum(len(q) for q in families.values())==116
            assert set(counts)=={k for q in families.values() for k in q}
            clusters=[sum(counts[k] for k in keys) for keys in families.values()]
        return dict(rlvb_minus_control_pp=100*sum(sums)/len(combined),
                    task_wins=sum(x>0 for x in sums),task_losses=sum(x<0 for x in sums),
                    task_ties=sums.count(0),episode_plus=combined.count(1),episode_minus=combined.count(-1),
                    p_two_sided=sign_flip(clusters),blocks=len(clusters),task_only_p=sign_flip(sums),per_seed_delta_pp=[100*sum(v)/len(names) for v in zip(*delta)])
    tests={}
    for key in ('accuracy','premature'):
        group={control:compare(control,key) for control in ('base','belief')}
        corrected=adjust({c:r['p_two_sided'] for c,r in group.items()})
        for c,v in group.items():v['p_holm']=corrected[c]
        tests[key]=group
    acc=all(t['p_holm']<.05 and t['rlvb_minus_control_pp']>0 for t in tests['accuracy'].values())
    prem=all(t['rlvb_minus_control_pp']<0 for t in tests['premature'].values())
    tests['both_accuracy_tests_pass']=acc
    tests['rlvb_lowest_premature']=prem
    tests['success']=acc and prem
    tests['both_ranks_in_each_seed']=all(min(t['per_seed_delta_pp'])>0 for t in tests['accuracy'].values()) and all(max(t['per_seed_delta_pp'])<0 for t in tests['premature'].values())
    return tests

def check():
    import itertools
    for x in [[0]*8,[1,2,-2,1,0],[5,-3,1,1,1,-2],[-1]*6]:
        n=sum(abs(sum(sign*v for sign,v in zip(r,x)))>=abs(sum(x)) for r in itertools.product([-1,1],repeat=len(x)))
        assert sign_flip(x)==n/2**len(x) and sign_flip(x)==sign_flip([-q for q in x])
    assert sign_flip([5]*5)==.0625 and sign_flip([5]*6)==.03125
    assert adjust({'a':.022,'b':.046})=={'a':.044,'b':.046}
    assert adjust({'a':.035,'b':.032})=={'b':.064,'a':.064}
    names=list(range(116));seeds=list(range(5))
    rows={(m,s,k):dict(score=int((k<7 and m=='rlvb') or k>52),premature=(k<10 and m!='rlvb')) for m in ('rlvb','base','belief') for s in seeds for k in names}
    result=paired(rows,names,seeds)
    assert result['success'] and result['both_ranks_in_each_seed'] and result['accuracy']['base']['p_holm']==.03125
    b=paired(rows,names,seeds,{j:list(range(4*j,4*j+4)) for j in range(29)})
    assert b['accuracy']['base']['blocks']==29 and b['accuracy']['base']['p_two_sided']==.5
    for k in range(116):
        for s in range(5):rows['rlvb',s,k]=rows['base',s,k]
    result=paired(rows,names,seeds)
    assert not result['success'] and result['accuracy']['belief']['p_holm']==1
    print('Verified clustered tests, tie handling, denominator, five paired seeds and Holm correction')
if __name__=='__main__':check()
