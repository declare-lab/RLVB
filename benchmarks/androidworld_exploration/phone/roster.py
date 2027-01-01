import random, numpy as np
import ready
from android_world import suite_utils as su,episode_runner as er,constants
from android_world.agents import base_agent,m3a_utils
from android_world.env import representation_utils
import pathlib,hashlib,os,json
def make(seed,env=None):
    assert type(seed)==int and 0<=seed<5
    np.random.seed(seed);random.seed(seed)
    suite=su.create_suite(ready.REG,n_task_combinations=1,seed=seed,env=env)
    # The only wall-clock parameter in the suite. Pin it to the emulated date.
    t,=suite["MarkorCreateFolder"]
    t.params["folder_name"]=f"folder_20231015_12121{seed}"
    assert t.params['folder_name'] in t.goal
    return suite
def initialized_goal(t):
    # AndroidWorld may rephrase dates inside initialize_task. Generate the
    # same wording on a private copy. The actual template and grader stay intact.
    from android_world.task_evals.information_retrieval import information_retrieval as ir
    if not isinstance(t,ir.InformationRetrieval):
        return t.goal
    from copy import deepcopy
    state=random.getstate()
    try:
        random.seed(t.params[constants.EpisodeConstants.SEED])
        copy=deepcopy(t)
        ir.proto_utils.initialize_proto(copy.task,copy.params)
        ir._maybe_replace_date(copy.params)
        return copy.goal
    finally:
        random.setstate(state)

def manifest(suite):
    return {key:dict(budget=su._allocate_step_budget(t.complexity),seed=t.params[constants.EpisodeConstants.SEED]) for key,(t,) in suite.items()}
if __name__=='__main__':
    import contextlib,sys
    with contextlib.redirect_stdout(sys.stderr):r={str(k):manifest(make(k)) for k in range(5)}
    assert all(len(d)==116 and sum(v['budget'] for v in d.values())==2349 for d in r.values())
    print(json.dumps(r,sort_keys=True))
