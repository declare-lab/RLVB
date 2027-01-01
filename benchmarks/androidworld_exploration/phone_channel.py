"""One ordered phone relay. Reconnecting reuses the last reply without repeating its action."""
from study import *
from phone_transport import open_link,_close
from phone.response import parsed,system,remembered
import select,uuid,base64,io
def render(proc,user,method):
    text=proc.apply_chat_template([dict(role='system',content=system(method)),dict(role='user',content=[dict(type='image',image='raw.png'),
        dict(type='image',image='marked.png'),dict(type='text',text=user)])],tokenize=False,
        add_generation_prompt=True,enable_thinking=True,reasoning_effort=EFFORT)
    assert text.count('<|vision_start|><|image_pad|><|vision_end|>')==2
    assert text.endswith('<|im_start|>assistant\n<think>\n')
    return text
def request(text,obs):
    from PIL import Image
    import numpy as np
    raw=base64.b64decode(obs['raw'],validate=True)
    delta=base64.b64decode(obs['mask'],validate=True)
    def image(blob):
        with Image.open(io.BytesIO(blob)) as im:
            assert im.size in ((1080,2400),(2400,1080)) and im.mode=='RGB'
            return np.array(im)
    marked=Image.fromarray(np.bitwise_xor(image(raw),image(delta)))
    out=io.BytesIO()
    marked.save(out,format='PNG',compress_level=2)
    data=out.getvalue()
    keys=[digest(raw),digest(data)]
    return {**GENERATION,'requests':[dict(prompt=text,images=keys)],'new':{keys[0]:obs['raw'],keys[1]:base64.b64encode(data).decode()}},raw,data
def versions():
    return {p.name:sha(p) for p in (D/'phone').glob('*.py')}
class Link:
    def __init__(self,slot):
        assert type(slot)==int and 0<=slot<30
        self.slot=slot
        self.proc=None;self.boot=None;self.restores=0
    def close(self):
        if self.proc is not None:_close([self.proc]);self.proc=None
    def transmit(self,msg,timeout):
        self.proc.stdin.write(json.dumps(msg,separators=(',',':'))+'\n')
        self.proc.stdin.flush()
        fd=self.proc.stdout.fileno()
        end=time.monotonic()+timeout
        buf=bytearray()
        while time.monotonic()<end:
            if not select.select([fd],[],[],max(0,end-time.monotonic()))[0]:break
            part=os.read(fd,262144)
            if not part:raise EOFError('phone connection')
            buf.extend(part)
            if len(buf)>33000000:raise ValueError('bad envelope')
            if buf.endswith(b'\n'):return json.loads(buf)
        raise TimeoutError('phone connection')
    def connect(self):
        self.close()
        self.proc=open_link(self.slot)
        hello=self.transmit(dict(op='hello'),30)['hello']
        assert hello['slot']==self.slot and hello['roster']==fingerprint(inventories())
        assert hello['desk']==FIXTURES
        assert hello['version']==versions(),(hello['version'],versions())
        if self.boot:assert self.boot==hello['boot'],'phone restarted'
        self.boot=hello['boot']
    def exchange(self,msg):
        from phone_transport import RelayUnavailable
        for attempt in range(7):
            try:
                if self.proc is None:self.connect()
                pkt=dict(msg,boot=self.boot)
                result=self.transmit(pkt,212)
                if result.get('fault'):raise RuntimeError(result['fault'])
                assert result['req']==fingerprint(pkt)
                return result
            except (EOFError,OSError,RelayUnavailable) as ex:
                self.close()
                if attempt>=6:raise
                self.restores+=1
                print('Reconnect to same phone',self.slot,attempt,str(ex)[:92],flush=True)
                time.sleep(min(6,attempt+1))
    def start(self,case,method,run,study_seed):
        self.run=run
        return self.exchange(dict(op='start',study_seed=study_seed,case=case,method=method,run=run))
    def perform(self,i,reply):
        return self.exchange(dict(op='step',run=self.run,i=i,reply=reply))
