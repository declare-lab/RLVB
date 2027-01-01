from study import *
from paired import paired as full_tests
def by_seed(rows,seed):
    return {(m,k):v for (m,s,k),v in rows.items() if s==seed}
def aggregate(vals):
    def e(r,key):return r["exploration"][key]
    return dict(n=len(vals),points=sum(r['score'] for r in vals),full=sum(r['score']==1 for r in vals),
        premature=sum(r['premature'] for r in vals),invalid=sum(r['invalid'] for r in vals),
        turns=sum(r['turns'] for r in vals),length=sum(r['cuts'] for r in vals),
        thinking_cuts=sum(r['thinking_cuts'] for r in vals),thinking_tokens=sum(r['thinking_tokens'] for r in vals),
        beliefs=sum(r['beliefs'] for r in vals),limit=sum(r['stop']=='limit' for r in vals),
        infeasible=sum(r['stop']=='infeasible' for r in vals),all_evidence=sum(e(r,'resolved') is not None for r in vals),
        correct_file_opened=sum(e(r,'opened') is not None for r in vals),
        other_file_opened=sum(e(r,'wrong_file_seen') for r in vals),
        evidence_before_exit=sum(e(r,'saw_before_exit') for r in vals),
        fully_informed_success=sum(e(r,'saw_before_exit') and r['score']==1 for r in vals),
        early_without_evidence=sum(r['premature'] and e(r,'resolved') is None for r in vals))
def summary(rows):
    import math
    paired=sorted(set.intersection(*[{k for t,k in rows if t==m} for m in METHODS]))
    seen=[k for k in paired if all(rows[m,k]["exploration"]["saw_before_exit"] for m in METHODS)]
    def compare(control,metric):
        # Both directions reported, with lower premature completion counted as better.
        def step(m,k):
            r=rows[m,k]
            return int(r["score"]==1) if metric=="full" else int(not r['premature'])
        diff=[step('rlvb',k)-step(control,k) for k in paired]
        w,l=diff.count(1),diff.count(-1)
        p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)) if paired else None
        return dict(rlvb_better=w,tied=diff.count(0),control_better=l,exact_two_sided_p_unadjusted=p)
    group=lambda keys:{m:aggregate([rows[m,k] for k in keys]) for m in METHODS}
    return dict(variant=VERSION,paired_tasks=len(paired),total={m:aggregate(
        [r for (t,k),r in sorted(rows.items()) if t==m]) for m in METHODS},
        matched=group(paired),secondary_observed_all_three=group(seen),
        paired_tests={v:{c:compare(c,v) for c in ('base','belief')} for v in ('full','premature')},
        goal_diffs=sorted(k for k in paired if len({rows[m,k]['goal'] for m in METHODS})>1))
