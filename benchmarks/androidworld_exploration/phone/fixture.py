"""Desk preflight and launch. Uses the ordinary Android activity and accessibility tree."""
import subprocess as sp,base64,json,os,time,sys
import roster,explore as e
from pathlib import Path
component=e.PACKAGE+'/.Desk'
def adb(*args):
    return sp.check_output(['adb','shell',*args],text=True,timeout=25,stderr=sp.STDOUT).strip()
def start(pages=None):
    args=['am','start','-W','-n',component]
    if pages:
        args+=['--es','desk',base64.urlsafe_b64encode(json.dumps(pages,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).decode()]
    resp=adb(*args)
    if 'Status: ok' not in resp:raise RuntimeError('Desk failed to launch: '+resp[-170:])
def visible(items):
    return [(x.text or x.content_description).strip() for x in items if x.package_name==e.PACKAGE and (x.text or x.content_description)]
def initial(pages,env):
    adb('cmd','statusbar','collapse')
    start(pages)
    for i in range(22):
        state=env.get_state(wait_to_stabilize=i in (0,9,16))
        if i==11:start(pages)
        if e.identify(pages,visible(state.ui_elements))=='home':
            others=[v for v in state.ui_elements if v.package_name and v.package_name!=e.PACKAGE and (v.text or v.content_description)]
            if not others:return state
            if i in (0,4,9):adb('cmd','statusbar','collapse')
            if i>=16:raise RuntimeError('System overlay at Desk start')
        time.sleep(.28)
    raise RuntimeError('Desk initial state missing')
def away(env):
    for delay in (.32,.45,.60,.8,1.0,1.4):
        time.sleep(delay)
        state=env.get_state(wait_to_stabilize=False)
        if not visible(state.ui_elements) and any(v.package_name and v.package_name!='com.android.systemui' for v in state.ui_elements):
            return state
    return env.get_state(wait_to_stabilize=True)
def make_cases():
    # Independently regenerate native inputs for all seeds. Nothing model-written is used.
    public={};manifest={}
    for s in range(5):
        db=roster.make(s)
        assert set(e.FAMILY)==set(db)
        names={k:roster.initialized_goal(t) for k,(t,) in db.items()}
        aux={}
        for group,keys in e.FAMILIES.items():
            e.coverage(s,keys[0],names)
            times=set(e.budget(roster.manifest(db),k) for k in keys)
            assert len(times)==1
            for k in keys:
                pages=e.board(s,k,names)
                ref=e.params(s,k)['order']
                text=''.join(v['body'] for key,v in pages.items() if key.startswith('file'+ref))
                assert text==names[k]
                aux[k]=[e.dig(pages),e.dig(names[k])]
        from collections import Counter
        limits=roster.manifest(db)
        assert Counter(e.budget(limits,k) for k in db)==Counter({50:64,52:8,54:4,64:12,70:4,78:4,80:4,90:8,108:4,150:4})
        public[s]=names
        manifest[str(s)]=aux
    return public,e.dig(manifest)
def preflight(slot):
    import ready
    from android_world.env import json_action
    from android_world.agents import m3a_utils
    assert Path('/tmp/awfive28-verified').is_file()
    assert os.environ["DESK_SHA256"]==__import__('hashlib').sha256(Path('/tmp/aworders28.apk').read_bytes()).hexdigest()
    assert adb('pm','path',e.PACKAGE).startswith('package:')
    public,fp=make_cases()
    print('INPUTS',fp,flush=True)
    env=ready.connect()
    try:
        env.reset(go_home=True)
        env.hide_automation_ui()
        group=list(e.FAMILIES)[slot%29]
        index=(slot*3)%4
        s=slot%5
        k=e.FAMILIES[group][index]
        rounds=[(s,k)]
        if slot==13:
            rounds.extend([(1,v) for v in e.FAMILIES['New appointments']])
            rounds.extend([(3,'RecipeAddMultipleRecipes'),(0,'VlcCreateTwoPlaylists')])
        initials=[]
        for s,k in rounds:
            q=e.params(s,k);pages=e.board(s,k,public[s])
            initial(pages,env)
            trail=e.route(s,k,pages)+['home']
            for h,tag in enumerate(trail):
                for attempt in range(9):
                    time.sleep(.24)
                    state=env.get_state(wait_to_stabilize=attempt in (3,7))
                    lines=visible(state.ui_elements)
                    if e.identify(pages,lines)==tag:break
                    time.sleep(.42)
                else:raise RuntimeError((tag,lines[:10]))
                if tag=='home':
                    if k in e.FAMILIES['New appointments'] and s==1:initials.append(e.dig(lines))
                    assert all(pages[a]['body'].strip() not in lines for a in pages if a!=tag)
                if h+1==len(trail):break
                text,=[t for t,d in pages[tag]['links'] if d==trail[h+1]]
                idx,=[n for n,ui in enumerate(state.ui_elements) if ui.text==text and ui.is_clickable and m3a_utils.validate_ui_element(ui,env.logical_screen_size)]
                env.execute_action(json_action.JSONAction(action_type='click',index=idx))
            print('GUI',k,'read',len(trail),'views',flush=True)
        if slot==13:assert len(set(initials))==1 and len(initials)==28
        env.execute_action(json_action.JSONAction(action_type='navigate_home'))
        assert not visible(away(env).ui_elements)
        start()
        for delay in (.3,.5,.8,1.1,1.4):
            time.sleep(delay)
            if e.identify(pages,visible(env.get_state(wait_to_stabilize=False).ui_elements))=='home':break
        else:raise AssertionError('Desk reopen failed')
        env.execute_action(json_action.JSONAction(action_type='navigate_home'))
        adb('am','force-stop',e.PACKAGE)
        assert adb('pm','clear',e.PACKAGE)=='Success'
        print('PASS',slot,fp,flush=True)
        Path('/tmp/orders-probed').write_text(fp)
    finally:env.close()
if __name__=='__main__':preflight(int(os.environ['AW_SLOT']))
