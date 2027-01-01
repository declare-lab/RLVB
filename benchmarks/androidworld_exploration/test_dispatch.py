"""Phone action checks. A real ADB failure must never become an agent score."""
from phone import dispatch as d
import subprocess
class Failed(Exception):pass
class Alias:
    _DEFAULT_URIS=dict.fromkeys(('calendar','contacts','browser','email','gallery'))
    def get_adb_activity(self,n):return 'real' if n in ['Simple Calendar Pro','Contacts','Files'] else None
    def issue_generic_request(self,args,controller,timeout_sec):
        assert args[:6]==['shell','am','start','-a','android.intent.action.MAIN','-c']
        controller.got.append(args[-1])
        return 'OK'
    def check_ok(self,response,info):assert response=='OK'
class Stub:
    @property
    def controller(self):return self
    def __init__(self,problem=None): self.got=[];self.problem=problem
    def execute_action(self,a):
        self.got.append(a)
        if self.problem:raise self.problem
def run():
    alias=Alias()
    def op(name):return dict(action_type="open_app",app_name=name)
    def call(a,env):return d.execute(a,env,alias,dict,Failed)
    for name,target in [('Calendar','calendar'),('calendar','calendar'),(' Calendar ','calendar'),('Contacts','Contacts'),('Simple Calendar Pro','Simple Calendar Pro'),('com.sample.application','com.sample.application')]:
        a=op(name);env=Stub()
        if target.lower() in d.DEFAULTS:wanted=['android.intent.category.APP_'+target.upper()]
        else:wanted=[op(target)]
        assert call(a,env) is None and env.got==wanted and a==op(name)
    for name in ('Simple Calendrr','nonexistent','', 'app.with numbers','CalendarReminder', 'hy-phen'):
        env=Stub();assert call(op(name),env)=='environment:ValueError' and not env.got
    a=dict(action_type="click",index=2);env=Stub()
    assert call(a,env) is None and env.got==[a]
    a=op('com.example.missing')
    request=['adb','-s','emulator-5554','shell','monkey','-p',a['app_name'],'1']
    gone=b'** No activities found to run, monkey aborted.\n'
    for cause,act,expected in [
        (subprocess.CalledProcessError(252,request,output=gone),a,True),
        (subprocess.CalledProcessError(252,request,output=gone),op('com.other.missing'),False),
        (subprocess.CalledProcessError(252,request,output=gone),dict(action_type='wait'),False),
        (subprocess.CalledProcessError(1,request,output=gone),a,False),
        (subprocess.CalledProcessError(252,request,output=b'offline'),a,False),
        (subprocess.TimeoutExpired(request,5),a,False)]:
        e=Failed('controller');e.__cause__=cause
        try:v=call(act,Stub(e))
        except Failed:assert not expected
        else:assert expected and v=='environment:UnavailableApp'
    for e in (ValueError(),IndexError()):
        assert call(a,Stub(e))=='environment:'+type(e).__name__
    print('PASS native mappings preserved, default names, unknown apps, exact missing-handler test, real failures propagate')
if __name__=='__main__':run()
