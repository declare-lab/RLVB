"""Initialize every app used by AndroidWorld on its own offline fixture."""
import json,time,os,subprocess,random,sys
from pathlib import Path
from android_world.env import env_launcher,adb_utils
from android_world.env.setup_device import apps,setup
from android_world.utils import datetime_utils,app_snapshot
from android_world.task_evals.information_retrieval import information_retrieval_registry as ir
import numpy as np
from android_world import registry
APPSET=tuple(a for a in setup._APPS if a!=apps.MiniWobApp)
REG=registry.TaskRegistry().get_registry(registry.TaskRegistry.ANDROID_WORLD_FAMILY)
assert len(REG)==116 and len(APPSET)==23
def connect():
    # AndroidEnv usually downloads this exact resource at each connect.
    from android_env.wrappers import a11y_grpc_wrapper as a11y
    import hashlib
    helper=Path('/aw/apk/forwarder.apk').read_bytes()
    assert hashlib.sha256(helper).hexdigest()=='97a56a544e44d79f9b3181fc7dbdd72cffa908efd3d53c82afad1773061a350a'
    a11y._get_accessibility_forwarder_apk=lambda:helper
    assert sorted(os.listdir('/sys/class/net'))==['eth0','lo'] and os.environ['AW_SLOT'].isdigit()
    assert subprocess.check_output(['adb','shell','getprop','ro.build.version.sdk']).strip()==b'33'
    return env_launcher.load_and_setup_env(console_port=5554,grpc_port=8554,adb_path='/opt/android-sdk/platform-tools/adb',emulator_setup=False,freeze_datetime=True)
def foreground_tracks(env):
    # This OpenTracks build starts with the introduction wizard even
    # when all the standard runtime grants have succeeded.
    import re,xml.etree.ElementTree as ET
    package='de.dennisguse.opentracks'
    adb_utils.launch_app('activity tracker',env.controller)
    for n in range(13):
        time.sleep(1.1)
        subprocess.run(['adb','shell','uiautomator','dump','/data/local/tmp/awfive28-check.xml'],check=True,stdout=subprocess.DEVNULL,timeout=14)
        tree=ET.fromstring(subprocess.check_output(['adb','exec-out','cat','/data/local/tmp/awfive28-check.xml']))
        focus=subprocess.check_output(['adb','shell','dumpsys','window'],text=True)
        focus=next((x.strip() for x in focus.splitlines() if 'mCurrentFocus=' in x),'')
        opts={v.get('resource-id','').split('/')[-1]:v for v in tree.iter('node') if v.get('clickable')=='true'}
        print('OpenTracks',n,focus[:120],list(opts)[:8],flush=True)
        if package in focus and 'introduction' not in focus.lower() and not ('next_button' in opts or 'done_button' in opts):
            if n==0:continue
            assert 'MainActivity' in focus or 'TrackList' in focus or 'MainMenu' in focus,focus
            adb_utils.close_app('activity tracker',env.controller);return
        if package in focus:
            item=next((opts[k] for k in ('next_button','done_button','finish_button','skip_button') if k in opts),None)
        elif 'permissioncontroller' in focus and 'OpenTracks' in str([v.get('text') for v in tree.iter('node')]):
            item=opts.get('permission_allow_button')
        else:item=None
        if item is None:
            raise ValueError('Unexpected OpenTracks onboarding control: '+str([(v.get('text','')[:66],v.get('content-desc','')[:36]) for v in tree.iter('node') if v.get('text') or v.get('content-desc')][:8]))
        x,y,w,h=map(int,re.findall(r'\d+',item.get('bounds')))
        subprocess.run(['adb','shell','input','tap',str((x+w)//2),str((y+h)//2)],check=True)
    raise RuntimeError('OpenTracks onboarding did not finish')
def main():
    dest=Path('/tmp/awfive28-ready')
    assert not dest.exists()
    env=connect()
    print('Connected',time.time(),flush=True)
    adb_utils.press_home_button(env.controller)
    adb_utils.set_root_if_needed(env.controller)
    for app in APPSET:
        stamp=Path('/tmp/awfive28-'+app.__name__)
        if stamp.is_file():continue
        print('Starting',app.app_name,flush=True)
        setup.maybe_install_app(app,env)
        try:app.setup(env)
        except ValueError as ex:
            print('Check onboarding',app.app_name,type(ex).__name__,str(ex)[:160],flush=True)
            if app!=apps.OpenTracksApp:
                Path('/tmp/prepare-'+app.__name__+'.warning').write_text(str(ex)[:500])
        if app==apps.OpenTracksApp:foreground_tracks(env)
        app_snapshot.save_snapshot(app.app_name,env.controller)
        stamp.write_text('ok\n')
        print('App ready',app.app_name,flush=True)
    adb_utils.press_home_button(env.controller)
    state=env.get_state(wait_to_stabilize=True)
    shape=list(state.pixels.shape)
    print('Screen',shape)
    assert shape[:2]==[2400,1080]
    dest.write_text(json.dumps({'image':shape,'apps':[app.app_name for app in APPSET],'registered':len(REG)}))
    env.close()
    time.sleep(.5)
    print('READY',os.environ['AW_SLOT'])
if __name__=='__main__':main()
