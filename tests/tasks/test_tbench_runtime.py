import json, os, subprocess, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
from plearn.tasks.tbench import box as B, runtime as R


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.p = self.root / 'result.part'
        self.spec = ['test', 0, 'simple']
        self.ok = json.dumps({'spec': self.spec, 'success': 1}).encode()

    def test_recover(self):
        prefix = self.ok + b'\n'
        self.p.write_bytes(prefix + b'{"spec":"\xc3')
        self.assertEqual(len(R.load_saved(self.p, [self.spec])), 1)
        self.assertEqual(self.p.read_bytes(), prefix)
        self.assertEqual(len(list(self.root.glob('*.torn-*'))), 1)

    def test_valid_no_newline(self):
        self.p.write_bytes(self.ok)
        self.assertEqual(len(R.load_saved(self.p, [self.spec])), 1)
        self.assertEqual(self.p.read_bytes(), self.ok+b'\n')

    def test_invalid_interior(self):
        self.p.write_bytes(b'{x\n'+self.ok)
        with self.assertRaises(ValueError): R.load_saved(self.p, [self.spec])

    def test_wrong_and_conflicting(self):
        self.p.write_bytes(self.ok+b'\n')
        with self.assertRaises(ValueError): R.load_saved(self.p, [])
        self.p.write_bytes(self.ok+b'\n'+self.ok.replace(b': 1',b': 0')+b'\n')
        with self.assertRaises(ValueError): R.load_saved(self.p, [self.spec])

    def test_slot_cap(self):
        with patch.dict(os.environ, PL_TBENCH_CONTAINERS='12'):
            self.assertEqual(R.parallelism(256,89),12)
            self.assertEqual(R.parallelism(4,89),4)
            self.assertEqual(R.parallelism(24,2),2)

    def test_output(self):
        box=B.DockerBox('fixture')
        def run(args, timeout, merge=False):
            proc=subprocess.run(args, timeout=timeout, capture_output=True)
            return proc.returncode,proc.stdout
        cmd=self.root/'command'
        for n in [0,1,B.OUT_HEAD+B.OUT_TAIL,B.OUT_HEAD+B.OUT_TAIL+1000]:
            body=(b'abc\n__PL_SPLIT__\nxyz\x00'*50000)[:n]
            cmd.touch()
            self.p.write_bytes(body)
            with patch.object(box,'exec',side_effect=run) as call:
                first,last,total=box.collect_output(str(cmd),str(self.p))
                self.assertEqual(call.call_count,1)
            self.assertEqual(total,len(body))
            self.assertEqual(first,body[:B.OUT_HEAD] if last is not None else body)
            if last is not None: self.assertEqual(last,body[-B.OUT_TAIL:])
            self.assertFalse(cmd.exists() or self.p.exists())
