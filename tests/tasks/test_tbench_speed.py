import os, threading, time, unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from plearn.tasks.tbench import speed as S

class SpeedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stats = self.root/'vllm.log'
        self.hot = b"Running: 10 reqs, Waiting: 2 reqs, GPU KV cache usage: 97.8%, Prefix cache hit rate: 1.2%\n"
        env = patch.dict(os.environ, PL_TB_FAST='1', PL_TBENCH_CONTAINERS='12')
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('_PL_TB_SERVER_MODE',None)
        os.environ.pop('PL_EVAL_SERVER_URL',None)

    def test_pressure_and_recovery(self):
        self.stats.write_bytes(self.hot*6)
        a=S.Admission(self.root,12)
        a.check(0)
        self.assertEqual(a.hot,0)
        with self.stats.open('ab') as f: f.write(self.hot*2+self.hot[:15])
        a.check(25)
        self.assertEqual(a.limit,12)
        with self.stats.open('ab') as f: f.write(self.hot[15:])
        a.check(35)
        self.assertEqual(a.limit,9)
        a.check(40)
        self.assertEqual(a.limit,9)
        for i in range(9): a.sample(9,0,45,45+i*10)
        self.assertEqual(a.limit,10)
        a.check(320)
        self.assertEqual(a.limit,12)

    def test_bounds(self):
        a=S.Admission(None,24,lambda m:None)
        for i in range(120): a.sample(22,0,99,10*i)
        self.assertEqual(a.limit,24)
        for i in range(120): a.sample(16,8,99,1200+10*i)
        self.assertEqual(a.limit,8)
        for i in range(200): a.sample(8,0,30,2500+10*i)
        self.assertEqual(a.limit,24)

    def test_rotation(self):
        self.stats.write_bytes(b'')
        a=S.Admission(self.root,12)
        self.stats.write_bytes(self.hot*60)
        a.check(10)
        self.assertEqual(a.limit,9)
        self.stats.write_bytes(self.hot*3)
        a.check(75)
        self.assertEqual(a.limit,6)
        self.stats.unlink()
        a.check(76)
        self.assertEqual(a.limit,6)
        a.check(260)
        self.assertEqual(a.limit,12)

    def test_parallel(self):
        a=S.Admission(None,12)
        a.limit=4
        def run(i):
            try:
                for j in range(10):
                    with a.turn():
                        self.assertLessEqual(len(a.busy),4)
                        time.sleep(.003)
                        if i==3 and j==1: raise ValueError('fixture')
            except ValueError:
                self.assertEqual(i,3)
            finally:
                a.release()
            return i
        with ThreadPoolExecutor(max_workers=12) as pool:
            self.assertEqual(list(pool.map(run,range(24))),list(range(24)))
        self.assertFalse(a.held or a.queue or a.busy)

    def test_server(self):
        kw=dict(max_num_seqs=192,max_model_len=163840,enable_lora=True,max_loras=2,max_lora_rank=16,
                mm_processor_kwargs={'size':1},enable_prefix_caching=True, kv_offloading_size=80,
                speculative_config={'method':'mtp','num_speculative_tokens':3},seed=2)
        for name,adapter,slots in [('tbench','',12),('tbench','model',24),('codearc','',24)]:
            opts=kw.copy()
            with patch.dict(os.environ, PL_TBENCH_CONTAINERS=str(slots)):
                with S.dedicated([SimpleNamespace(name=name)],adapter):
                    S.tune(opts)
            self.assertNotIn('_PL_TB_SERVER_MODE',os.environ)
            if name!='tbench':
                self.assertEqual(opts,kw)
                continue
            self.assertEqual(opts['enable_lora'],bool(adapter))
            self.assertTrue(opts['language_model_only'])
            self.assertEqual(opts['max_num_seqs'],max(slots,16))
            for key in ['max_model_len','enable_prefix_caching','kv_offloading_size','speculative_config','seed']:
                self.assertEqual(opts[key],kw[key])
            if adapter: self.assertEqual(opts['max_lora_rank'],16)

    def test_opt_out_and_shared(self):
        for override in [dict(PL_TB_FAST='0'),dict(PL_EVAL_SERVER_URL='shared')]:
            with patch.dict(os.environ,**override):
                with S.dedicated([SimpleNamespace(name='tbench')],None):
                    self.assertNotIn('_PL_TB_SERVER_MODE',os.environ)

    def test_play(self):
        from plearn import evaluator as E
        from tests.tasks.test_tbench import make_task
        from plearn.tasks.tbench import tb_env as T, box
        import shutil
        d=make_task()
        self.addCleanup(shutil.rmtree,d.parent)
        task=E.Task.load('tbench')
        def fixture(spec, **kw):
            return T.Episode(['test',0,'hello'],_box=box.LocalBox(),_task_dir=d)
        with patch.object(E.Task,'episode',side_effect=fixture),patch.object(E,'prompt_of',return_value='fixture'), \
                patch.object(E,'turn',side_effect=[('','b','bad',{}),('','b','ACTION: SUBMIT',{})]) as turn:
            rows,_=E.play(None,None,[task],out_dir=str(self.root),n=1)
            row=rows['tbench'][0]
            self.assertNotIn('error',row,row.get('error'))
            self.assertEqual(row['turns'],2)
            self.assertGreaterEqual(row['admission_seconds'],0)
            E.play(None,None,[task],out_dir=str(self.root),n=1)
            self.assertEqual(turn.call_count,2)
