"""Small adapter for native open_app actions. No information from the task or method."""
import re
import subprocess

# Verified against Android's own launch categories on all isolated test phones.
# The image has two calendar apps. Never choose one based on the hidden task.
DEFAULTS=dict(calendar='com.google.android.calendar',contacts='com.google.android.contacts',
              gallery='com.google.android.apps.photos',browser='com.android.chrome',email='com.google.android.gm')

def native_default(a,env,adb):
    if a['action_type']!='open_app':return False
    key=a['app_name'].strip().casefold()
    if key not in DEFAULTS:return False
    assert key in adb._DEFAULT_URIS
    response=adb.issue_generic_request(['shell','am','start','-a','android.intent.action.MAIN',
        '-c','android.intent.category.APP_'+key.upper()],env.controller,timeout_sec=10)
    adb.check_ok(response,'Unable to launch default app')
    return True

def resolved(a,adb):
    if a['action_type']!='open_app':
        return a
    name=a['app_name']
    if name in adb._DEFAULT_URIS or adb.get_adb_activity(name):
        return a
    # AndroidWorld's last fallback treats arbitrary text as a package ID.
    if not re.fullmatch('[a-zA-Z][a-zA-Z0-9_]*(?:[.][a-zA-Z][a-zA-Z0-9_]*)+',name):
        raise ValueError('unsupported launch name')
    return a

def missing_handler(exc,action):
    if action.get('action_type')!='open_app':return False
    cause=exc.__cause__
    if not isinstance(cause,subprocess.CalledProcessError):return False
    cmd=cause.cmd
    if not isinstance(cmd,(list,tuple)) or list(cmd[-5:])!=['shell','monkey','-p',action.get('app_name'),'1']:return False
    output=cause.stdout
    if isinstance(output,bytes):output=output.decode(errors='replace')
    return (cause.returncode==252 and isinstance(output,str)
            and '** No activities found to run, monkey aborted.' in output)
def execute(a,env,adb,make_action,controller_error):
    native=a
    try:
        if native_default(a,env,adb):return None
        native=resolved(a,adb)
        env.execute_action(make_action(**native))
    except (ValueError,IndexError) as ex:
        return 'environment:'+type(ex).__name__
    except controller_error as ex:
        if not missing_handler(ex,native):raise
        return 'environment:UnavailableApp'
    return None
