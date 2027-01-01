"""A test run past its time is no grade and no error row, and keeps the processes."""
import shutil, unittest
from plearn.tasks.tbench import box as B, tb_env as E
from tests.tasks.test_tbench import make_task


class TestRunTimeout(unittest.TestCase):
    def setUp(self): self.dir = make_task()
    def tearDown(self): shutil.rmtree(self.dir.parent, ignore_errors=True)

    def test_timeout_is_no_grade_with_processes(self):
        e = E.Episode(["test", 0, "hello"], _box=B.LocalBox(), _task_dir=self.dir)
        real = e.box.exec
        def fake(argv, timeout, data=None, merge=True):
            if "test.sh" in " ".join(argv): raise B.BoxError(f"docker exec did not end within {timeout} s")
            if argv[:2] == ["sh", "-c"] and "ps -eo" in argv[2]: return 0, b"PID ELAPSED TIME %CPU RSS COMMAND\n42 20:00 19:58 99.0 900 caffe.bin test -iterations 100\n"
            return real(argv, timeout, data, merge)
        e.box.exec = fake
        e.step("", "ACTION: SUBMIT", {})
        self.assertTrue(e.done)
        r = e.row()
        self.assertIsNone(r["reward"]); self.assertIsNone(r["success"]); self.assertNotIn("error", r); self.assertEqual(r["verifier_status"], "timeout")
        self.assertTrue(r["verifier_timeout"]); self.assertIn("caffe.bin test", r["verifier_procs"])
        self.assertIn("ran past their time", r["verifier_error"] or "")

    def test_other_box_errors_stay_errors(self):
        e = E.Episode(["test", 0, "hello"], _box=B.LocalBox(), _task_dir=self.dir)
        real = e.box.exec
        def fake(argv, timeout, data=None, merge=True):
            if "test.sh" in " ".join(argv): raise B.BoxError("docker exec failed: no such container")
            return real(argv, timeout, data, merge)
        e.box.exec = fake
        with self.assertRaises(B.BoxError): e.step("", "ACTION: SUBMIT", {})


if __name__ == "__main__": unittest.main()
