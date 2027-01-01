"""One local AndroidWorld environment. Idempotent stop-and-wait requests over a private Unix socket."""
import ast,base64,contextlib,fcntl,io,json,os,random,re,socket,sys,time,traceback,cv2
from pathlib import Path
from roster import make,initialized_goal,manifest,ready,su,er,constants,base_agent,m3a_utils,representation_utils,np
from android_world.env import json_action,adb_utils
from android_env.components.errors import AdbControllerError
import dispatch
import explore as x,fixture
from response import remembered
from response import parsed,digest,fingerprint,prompt,METHODS
from android_world import registry
cv2.setNumThreads(1)
E=constants.EpisodeConstants
slot=int(os.environ['AW_SLOT'])
path=Path('/tmp/awchecks28.sock')
def versions():
    return {p.name:digest(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')}
def m3a():
    source=Path(registry.__file__).with_name('agents')/'m3a.py'
    assert digest(source.read_bytes())=='672f96be7073c7fc35e0e7810d1ba7d0e277e639c4abc16e572480f95daa564d'
    script=ast.parse(source.read_bytes())
    needed={'_generate_ui_elements_description_list','_generate_ui_element_description','_action_selection_prompt'}
    constants={'PROMPT_PREFIX','GUIDANCE','ACTION_SELECTION_PROMPT_TEMPLATE'}
    script.body=[x for x in script.body if (isinstance(x,ast.Assign) and x.targets[0].id in constants) or
                 (isinstance(x,ast.FunctionDef) and x.name in needed)]
    assert len(script.body)==6
    ns=dict(m3a_utils=m3a_utils,representation_utils=representation_utils)
    exec(compile(script,str(source),'exec'),ns)
    return ns['_generate_ui_elements_description_list'],ns['_action_selection_prompt']
describe,template=m3a()
def png(pixels):
    ok,raw=cv2.imencode('.png',pixels[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
    assert ok
    return base64.b64encode(raw).decode()
class Channel:
    def __init__(self):
        lock=open('/tmp/awchecks28-server.lock','w')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.lock=lock
        self.listen=socket.socket(socket.AF_UNIX)
        self.listen.settimeout(None)
        path.unlink(missing_ok=True)
        self.listen.bind(str(path));path.chmod(0o600);self.listen.listen(3)
        self.peer=None;self.last=None;self.packet=None;self.current=None;self.finished=set()
        self.info=dict(version=versions(),slot=slot,desk=FIXTURES,roster=fingerprint({str(k):manifest(make(k)) for k in range(5)}),boot=f'{os.getpid()}-{time.time_ns()}')
    def close(self):
        if self.peer is not None:
            with contextlib.suppress(OSError):self.stream.close()
            with contextlib.suppress(OSError):self.peer.close()
        self.peer=None
    def send(self,buf):
        try:self.peer.sendall(buf)
        except OSError:self.close()
    def reply(self,**data):
        self.last=fingerprint(self.current)
        self.packet=json.dumps(dict(req=self.last,**data),allow_nan=False,ensure_ascii=True,separators=(',',':')).encode()+b'\n'
        self.send(self.packet)
    def receive(self,prior=None):
        while True:
            try:
                if self.peer is None:
                    self.peer,_=self.listen.accept()
                    self.peer.settimeout(460)
                    self.stream=self.peer.makefile('rb')
                raw=self.stream.readline(131073)
                if not raw or len(raw)>131072:self.close();continue
                msg=json.loads(raw)
            except (OSError,ValueError):self.close();continue
            if msg=={'op':'hello'}:
                self.send(json.dumps(dict(hello=self.info,latest=self.last)).encode()+b'\n');continue
            if fingerprint(msg)==self.last:self.send(self.packet);continue
            valid=(type(msg)==dict and msg.get('boot')==self.info['boot'] and
                   type(msg.get('run'))==str and re.fullmatch('[0-9a-f]{32}',msg['run']))
            if valid and prior is None:
                valid=(msg.get('op')=='start' and type(msg.get('study_seed'))==int and 0<=msg['study_seed']<5 and msg.get('case') in ready.REG and msg.get('method') in METHODS and msg['run'] not in self.finished)
            elif valid:
                valid=msg.get('op')=='step' and msg['run']==prior['run'] and msg.get('i')==prior['i'] and type(msg.get('reply'))==str
            if not valid:
                self.send(b'{"fault":"unexpected request or sequence"}\n');continue
            self.current=msg
            return msg
class Policy(base_agent.EnvironmentInteractingAgent):
    def __init__(self,env,channel,start,pages,budget):
        super().__init__(env,'Qwen',None)
        self.ch=channel;self.start=start;self.history=[];self.last=None;self.stop='limit'
        self.pages=pages;self.views=[];self.budget=budget;self.expect=None;self.state=None
    def reset(self,go_home=False):
        super().reset(go_home)
        self.env.hide_automation_ui()
        self.history.clear()
        self.state=fixture.initial(self.pages,self.env)
    def observe(self):
        if self.state is not None:
            state,self.state=self.state,None
            return state
        if self.expect=='away':return fixture.away(self.env)
        if self.expect:
            # Only static, local Desk pages have deterministic view changes. Wait for actual
            # GUI evidence. Never generate a state or make a missed input count as a tap.
            for delay in (.24,.25,.40):
                time.sleep(delay)
                state=self.env.get_state(wait_to_stabilize=False)
                lines=fixture.visible(state.ui_elements)
                if x.identify(self.pages,lines)==self.expect:return state
        return self.get_post_transition_state()
    def step(self,goal):
        i=len(self.history)
        state=self.observe()
        elements=state.ui_elements
        size=self.env.logical_screen_size
        orientation=self.env.orientation
        edge=self.env.physical_frame_boundary
        info=describe(elements,size)
        raw=state.pixels.copy()
        marked=raw.copy()
        valid=[]
        for ix,ui in enumerate(elements):
            if m3a_utils.validate_ui_element(ui,size):
                m3a_utils.add_ui_element_mark(marked,ui,ix,size,edge,orientation)
                valid.append(ui)
        observed=fixture.visible(valid)
        page=x.identify(self.pages,observed)
        if not i:assert page=='home',page
        if page=='?':raise RuntimeError('Desk page not fully rendered')
        if page:
            assert all(v in info for v in observed)
            reading=' | '.join(observed)
        else:
            labels=[str(v.text or v.content_description or v.hint_text or '').strip() for v in valid]
            reading=' | '.join(v for v in labels if v)[:240] or '(screen without text)'
        outside=any((v.package_name or '') not in ('',x.PACKAGE,'com.android.systemui','com.google.android.inputmethod.latin') for v in valid)
        view=dict(page=page,visible=reading,outside=outside)
        self.views.append(view)
        common=prompt(goal,self.history,info,'base',None,self.budget)
        user=prompt(goal,self.history,info,self.start['method'],self.last,self.budget)
        self.ch.reply(op='screen',i=i,goal=goal,user=user,view=view,ui=info,common=digest(common.encode()),hist=fingerprint(self.history),
                      raw=png(raw),mask=png(np.bitwise_xor(raw,marked)),n=len(elements),previous=self.last)
        answer=self.ch.receive(dict(run=self.start['run'],i=i))['reply']
        decision=parsed(answer,len(elements))
        a=decision['action']
        terminal=a is not None and a['action_type']=='status'
        if terminal:self.stop=a['goal_status']
        self.expect=None
        if not terminal and a:
            if a['action_type']=='open_app' and a['app_name'].strip().casefold()=='desk':
                fixture.start()
                self.expect='home'
            else:
                if page and a['action_type']=='navigate_home':self.expect='away'
                if page and a['action_type']=='click':
                    label=elements[a['index']].text
                    self.expect=dict(self.pages[page]['links']).get(label)
                decision['invalid']=dispatch.execute(a,self.env,adb_utils,json_action.JSONAction,AdbControllerError)
        self.last=decision
        self.history.append(remembered(i,view,decision))
        return base_agent.AgentInteractionResult(terminal,dict(response=answer,choice=decision))
FIXTURES='a8a7afc75273eeb65a2baa5abbf829dbd7061a944679daae3f5242a1069570fc'
def serve():
    public,manifest_hash=fixture.make_cases()
    assert manifest_hash==Path('/tmp/orders-probed').read_text()==FIXTURES
    assert __debug__ and Path('/tmp/awfive28-verified').is_file()
    assert os.environ.get('PYTHONHASHSEED')=='1'
    env=ready.connect()
    chan=Channel()
    print('ready',slot,chan.info,flush=True)
    try:
        while True:
            m=chan.receive()
            case=m['case'];method=m['method']
            print('start',slot,case,method,time.time(),flush=True)
            try:
                if 'sms' in case.lower():
                    import verify
                    # A slot without working in-emulator telephony is never a model score.
                    assert verify.adb('getprop','gsm.sim.state') in ('LOADED','READY')
                    assert 'defaultSmsSubId=1' in verify.adb('dumpsys','isub')
                study=m['study_seed']
                suite=make(study)
                t,=suite[case]
                assert case==t.name and initialized_goal(t)==public[study][case]
                seed=t.params[E.SEED]
                pages=x.board(study,case,public[study])
                goal=x.goal(pages['home']['project'])
                budget=x.budget(manifest(suite),case)
                random.seed(seed);np.random.seed(seed)
                agent=Policy(env,chan,m,pages,budget)
                def callback(task):
                    assert task.start_on_home_screen and task.goal==public[study][case]
                    return er.run_episode(goal=goal,agent=agent,max_n_steps=budget,
                                          start_on_home_screen=True,print_fn=lambda *_:None)
                result=su._run_task(t,callback,env,demo_mode=False)
                if result[E.EXCEPTION_INFO] is not None:
                    # Upstream skips tear_down on failed setup or interaction.
                    if t.initialized:
                        with contextlib.suppress(Exception):t.tear_down(env)
                    raise RuntimeError(result[E.EXCEPTION_INFO][-640:])
                assert result[E.SEED]==seed and result[E.TASK_TEMPLATE]==case and result[E.GOAL]==public[study][case]
                score=float(result[E.IS_SUCCESSFUL])
                assert 0<=score<=1 and len(agent.history)==result[E.EPISODE_LENGTH]
                packet=dict(op='score',study_seed=study,exploration=x.seen_rows(study,case,pages,agent.views),
                            case=case,method=method,seed=seed,budget=budget,turns=len(agent.history),order_hash=x.dig(result[E.GOAL]),page_ids=list(pages),
                            score=score,previous=agent.last,stop=agent.stop,hist=fingerprint(agent.history),
                            goal=goal,elapsed=round(result[E.RUN_TIME],3))
                print('scored',case,method,score,agent.stop,len(agent.history),flush=True)
            except Exception as ex:
                traceback.print_exc()
                packet=dict(op='exception',case=case,method=method,diagnostic=traceback.format_exc()[-720:])
                with contextlib.suppress(Exception):env.close()
                try:env=ready.connect()
                except Exception:chan.reply(**packet);raise
            chan.finished.add(m['run'])
            chan.reply(**packet)
    finally:
        chan.close();env.close()
if __name__=='__main__':serve()
