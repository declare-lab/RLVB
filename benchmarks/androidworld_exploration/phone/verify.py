"""Check app preconditions before a task gets a phone. Operates only inside the offline emulator."""
import json,os,re,subprocess as sp,time,xml.etree.ElementTree as ET
from pathlib import Path
import ready
from android_world.env import adb_utils
from android_world.utils import app_snapshot
phone=os.environ['AW_SLOT']
marker=Path('/tmp/awfive28-verified')
def adb(*args):
    return sp.check_output(['adb','shell',*args],text=True,timeout=20,stderr=sp.STDOUT).strip()
def tree(env):
    state=env.get_state(wait_to_stabilize=False)
    items=[]
    for item in state.ui_elements:
        box=item.bbox_pixels
        if box is None:continue
        items.append({'package':item.package_name or '', 'text':item.text or '', 'content-desc':item.content_description or '',
                      'enabled':'true' if item.is_enabled else 'false','bounds':f'[{box.x_min},{box.y_min}][{box.x_max},{box.y_max}]'})
    assert items
    return items
def click(node):
    x,y,u,v=map(int,re.findall(r'\d+',node.get('bounds')))
    adb('input','tap',str((x+u)//2),str((y+v)//2))
def radio():
    assert adb("getprop","gsm.sim.state") in ("READY","LOADED")
    assert "defaultSmsSubId=1" in adb("dumpsys","isub")
    assert adb("settings","get","global","airplane_mode_on")=="0"


def markers():
    sql="sqlite3 -readonly /data/data/net.osmand/databases/map_markers_db 'SELECT count(*) FROM map_markers;'"
    return adb(sql)


def onboarding_map(env):
    adb_utils.launch_app('osmand',env.controller)
    dismissed=False
    for _ in range(16):
        time.sleep(1.6)
        try:
            items=tree(env)
        except (RuntimeError,AssertionError,sp.SubprocessError):
            continue
        labels={(a['text'] or a['content-desc']).strip().lower() for a in items}
        b=next((a for a in items if a['text'].strip().lower()=='skip download' and a['package']=='net.osmand'),None)
        if b is not None:
            click(b)
            dismissed=True
            continue
        if 'map' in labels and 'configure map' in labels and 'welcome' not in labels:
            try:
                if markers()=='0':break
            except sp.CalledProcessError:pass
    else:raise RuntimeError('OsmAnd did not initialize')
    adb_utils.close_app('osmand',env.controller)
    assert markers()=='0'
    assert 'Liechtenstein_europe.obf' in adb('ls','/storage/emulated/0/Android/data/net.osmand/files/')
    app_snapshot.save_snapshot('osmand',env.controller)
    print('Map ready',dismissed,'empty table',markers(),flush=True)


def camera_setup(env):
    key='camera'
    adb_utils.launch_app(key,env.controller)
    for _ in range(12):
        time.sleep(1.5)
        try:items=tree(env)
        except (RuntimeError,AssertionError):continue
        controls=[a for a in items if a['package']=='com.android.camera2']
        labels={a['text'] or a['content-desc'] for a in controls}
        button=next((a for a in controls if a['text'].upper()=='NEXT' and a['enabled']=='true'),None)
        if button and 'Remember photo locations?' in labels:
            click(button)
            continue
        if any('shutter' in t.lower() or 'take photo' in t.lower() or 'take picture' in t.lower() for t in labels):break
    else:raise RuntimeError('Camera did not initialize: '+str(sorted(labels))[:200])
    adb_utils.close_app(key,env.controller)
    app_snapshot.save_snapshot(key,env.controller)
    print('Camera ready',flush=True)


def run(env):
    assert Path('/tmp/awfive28-ready').is_file() and not Path('/tmp/awfive28.sock').exists()
    warnings={p.name[8:-8] for p in Path('/tmp').glob('prepare-*.warning')}
    print('onboarding',phone,warnings,flush=True)
    if 'CameraApp' in warnings:
        assert Path('/tmp/prepare-CameraApp.warning').read_text()=='Target text "NEXT" not found.'
        camera_setup(env)
        warnings.remove('CameraApp')
    assert warnings<=set('VlcApp ContactsApp SimpleGalleryProApp SimpleSMSMessengerApp ChromeApp'.split())
    c='com.google.android.contacts'
    adb('pm','revoke',c,'android.permission.POST_NOTIFICATIONS')
    adb('pm','set-permission-flags',c,'android.permission.POST_NOTIFICATIONS','user-set')
    app='com.simplemobiletools.smsmessenger'
    assert adb('settings','get','secure','sms_default_application')==app
    adb('cmd','role','add-role-holder','--user','0','android.app.role.SMS',app)
    for pkg in ('org.videolan.vlc','com.simplemobiletools.gallery.pro'):
        adb('appops','set','--uid',pkg,'MANAGE_EXTERNAL_STORAGE','allow')
        assert 'MANAGE_EXTERNAL_STORAGE: allow' in adb('appops','get',pkg,'MANAGE_EXTERNAL_STORAGE')
    for key,pkg in [('vlc','org.videolan.vlc'),('contacts',c),('simple gallery pro','com.simplemobiletools.gallery.pro'),('simple sms messenger',app),('chrome','com.android.chrome')]:
        adb('input','keyevent','KEYCODE_HOME')
        if key=='vlc':
            adb('monkey','-p',pkg,'-c','android.intent.category.LAUNCHER','1')
        else:adb_utils.launch_app(key,env.controller)
        for n in range(11):
            time.sleep(1.7)
            try:items=tree(env)
            except (ET.ParseError,sp.SubprocessError,AssertionError,RuntimeError):continue
            labels=[a.get('text','') or a.get('content-desc','') for a in items]
            print('page',key,n,sorted(set(a.get('package','') for a in items)),[x[:48] for x in labels if x][:7],flush=True)
            options={'chrome':['Accept & continue','No thanks','Use without an account'],'vlc':['Skip','SKIP'],
                    'simple sms messenger':['Set as default','SMS Messenger'],'contacts':['Skip','Don’t allow',"Don't allow"],
                    'simple gallery pro':['All files','OK']}
            overlays={'Skip','SKIP','Grant permission','GRANT PERMISSION','Don’t allow',"Don't allow",'Accept & continue','No thanks',
                      'Set as default','All files','Use without an account'}
            focus=next((x for x in adb('dumpsys','window').splitlines() if 'mCurrentFocus=' in x),'')
            if key=='simple sms messenger' and 'permissioncontroller' in focus and 'Current default' in labels and 'SMS Messenger' in labels:
                assert adb('settings','get','secure','sms_default_application')==app
                assert re.search(r'name=android[.]app[.]role[.]SMS\s+holders=com[.]simplemobiletools[.]smsmessenger\b',adb('dumpsys','role'))
                # Android can leave the chooser on top after granting the role.
                adb('input','keyevent','KEYCODE_BACK')
                adb_utils.close_app(key,env.controller)
                adb_utils.launch_app(key,env.controller)
                continue
            if 'Allow access to manage all files' in labels and key in ('simple gallery pro','vlc'):
                assert 'MANAGE_EXTERNAL_STORAGE: allow' in adb('appops','get',pkg,'MANAGE_EXTERNAL_STORAGE')
                adb('input','keyevent','KEYCODE_BACK')
                continue
            if not set(labels)&overlays and pkg in focus and pkg in {a.get('package') for a in items}:break
            button=next((a for target in options[key] for a in items if a.get('text')==target and a.get('enabled')=='true'),None)
            if button is not None:click(button)
            elif n in (3,7):adb_utils.launch_app(key,env.controller)
        else:raise RuntimeError('onboarding '+key)
        if key=='vlc':
            time.sleep(1.5)
            assert 'vlc_media.db' in adb('ls','/data/data/org.videolan.vlc/app_db')
        adb_utils.close_app(key,env.controller)
        app_snapshot.save_snapshot(key,env.controller)
    adb('input','keyevent','KEYCODE_HOME')
    radio()
    assert re.search(r'name=android[.]app[.]role[.]SMS\s+holders=com[.]simplemobiletools[.]smsmessenger\b',adb('dumpsys','role'))
    onboarding_map(env)
    adb('input','keyevent','KEYCODE_HOME')
    marker.write_text(json.dumps(dict(slot=phone,checked=sorted(warnings),time=time.time())))
    print('VERIFIED',phone,flush=True)
if __name__=='__main__':
    if marker.exists():print('verified earlier',phone)
    else:
        env=ready.connect()
        try:run(env)
        finally:env.close()
