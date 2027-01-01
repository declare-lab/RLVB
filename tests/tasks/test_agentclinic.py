"""The AgentClinic tests (plearn/tasks/agentclinic): the cases, the action lines, AgentClinic's prompts sent to the side model, a
played visit (NEJM with the picture, MedQA with the judge), the budget, the early-answer field, the setup checks, the side model's
HTTP client against a local fake server, and one visit through the real evaluator. No network and no model."""
import http.server
import json
import os
import shutil
import tempfile
import threading
import unittest

from plearn.tasks.agentclinic import ac_env as E
from plearn.tasks.agentclinic import chat as C


needs_cases = unittest.skipUnless(
    all(os.path.isfile(os.path.join(E.HERE, "data", f)) for f in E.FILES.values()),
    "prepare the case files with python scripts/prepare_benchmark_data.py agentclinic",
)


class FakeChat:
    """The side model: scripted replies by role (patient, measurement reader, judge), every call kept."""
    def __init__(self, judge="Yes"):
        self.c = {"model": "fake"}; self.calls = []; self.judge = judge

    def __call__(self, system, user):
        self.calls.append((system, user))
        if system.startswith("You are a patient"): return "I have had a rash for a year."
        if system.startswith("You are an measurement reader"):
            return "RESULTS: NORMAL READINGS" if "Unknown_Test" in user else "RESULTS: biopsy shows ochronosis."
        if system.startswith("You are responsible"): return self.judge
        return "OK"


def fresh():
    E._READY.clear(); C.reset()


class Cases(unittest.TestCase):
    @needs_cases
    def test_counts_and_answers(self):
        mq, nj = E.load("medqa"), E.load("nejm")
        self.assertEqual((len(mq), len(nj)), (215, 120))
        self.assertTrue(all(len(c["options"]) == 5 and c["options"][E.LETTERS.index(c["letter"])] == c["diagnosis"] for c in nj))
        self.assertTrue(all(c["options"] is None and c["diagnosis"] for c in mq))
        self.assertIn("tests", mq[0]["exams"]); self.assertEqual(nj[0]["image"], "IC20240111.jpg")
        self.assertEqual(len({c["image"] for c in nj}), 120)

    def test_wrong_set(self):
        with self.assertRaises(ValueError): E.load("mimic")


class Actions(unittest.TestCase):
    def test_parse(self):
        P = E.parse
        self.assertEqual(P("ACTION: ASK Where does it hurt?"), ("ask", "Where does it hurt?"))
        self.assertEqual(P("ACTION: REQUEST TEST: Chest_X-Ray"), ("test", "Chest_X-Ray"))
        self.assertEqual(P("action: request test Skin_Biopsy"), ("test", "Skin_Biopsy"))
        self.assertEqual(P("ACTION: REQUEST IMAGES"), ("images", ""))
        self.assertEqual(P("ACTION: SUBMIT C"), ("submit", "C"))
        self.assertEqual(P("DIAGNOSIS READY: Myasthenia gravis"), ("submit", "Myasthenia gravis"))
        self.assertEqual(P("ACTION: ASK"), ("invalid", "ASK"))
        self.assertEqual(P("ACTION: DANCE"), ("invalid", "DANCE"))

    def test_parse_whole_words(self):
        """A keyword is a whole word: no leftover letters in the argument (before: 'REQUEST TESTS: CBC' gave the test 'S: CBC')."""
        P = E.parse
        self.assertEqual(P("ACTION: REQUEST TESTS: CBC, BMP"), ("test", "CBC, BMP"))
        self.assertEqual(P("ACTION: REQUEST  TEST Chest_X-Ray"), ("test", "Chest_X-Ray"))
        self.assertEqual(P("ACTION: ASKING about fever")[0], "invalid")
        self.assertEqual(P("ACTION: SUBMITTED C")[0], "invalid")
        self.assertEqual(P("ACTION: SUBMIT: C"), ("submit", "C"))
        self.assertEqual(P("ACTION: DIAGNOSIS READY: Lupus"), ("submit", "Lupus"))

    def test_request_images_with_words_after_it(self):
        """REQUEST IMAGES as the system text writes it, with a period or with words after it, is the image request (before: invalid,
        a lost move and no picture). AgentClinic looks only for 'REQUEST IMAGES' in the line."""
        P = E.parse
        self.assertIn("ACTION: REQUEST IMAGES  (the medical images of the case)", E.system_text("nejm", True, True, False))
        for line in ("ACTION: REQUEST IMAGES  (the medical images of the case)", "ACTION: REQUEST IMAGES.", "ACTION: REQUEST IMAGE",
                     "ACTION: REQUEST IMAGES of the chest"):
            self.assertEqual(P(line), ("images", ""), line)
        self.assertEqual(P("ACTION: REQUEST IMAGING MRI")[0], "invalid")

    def test_letter_of(self):
        opts = ["Contact dermatitis", "Eczematous drug eruption", "Exogenous ochronosis", "Lupus", "Melasma"]
        for a, y in (("C", "C"), ("c.", "C"), ("(C) Exogenous ochronosis", "C"), ("Exogenous  ochronosis", "C"), ("E", "E"),
                     ("F", None), ("ochronosis", None), ("Lupus", "D")):
            self.assertEqual(E.letter_of(a, opts), y, a)


@needs_cases
class Visit(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(); self.old = E.IMAGE_DIR; E.IMAGE_DIR = self.dir
        from PIL import Image
        for c in E.load("nejm")[:3]: Image.new("RGB", (1500, 500), "white").save(os.path.join(self.dir, c["image"]))

    def tearDown(self): E.IMAGE_DIR = self.old; shutil.rmtree(self.dir)

    def test_nejm_visit_with_the_picture(self):
        ch = FakeChat(); ep = E.Episode(["test", 0], "nejm", _chat=ch); case = E.load("nejm")[0]
        system, parts, pics = ep.messages(carry=False)
        self.assertIn("ACTION: REQUEST IMAGES", system); self.assertIn("'Possible:'", system); self.assertEqual(pics, [])
        self.assertIn("A. Contact dermatitis", parts[0]["text"]); self.assertIn("nothing yet", parts[0]["text"])
        ep.step("Possible: A, B, C, D, E", "ACTION: ASK What brings you in?", {})
        ep.step("Possible: A, C, E", "ACTION: REQUEST IMAGES", {})
        ep.step("Possible: C", "ACTION: REQUEST TEST Skin_Biopsy", {})
        system, parts, pics = ep.messages(carry=False)
        self.assertEqual(len(pics), 1); self.assertEqual(pics[0].width, 768); self.assertIn({"type": "image"}, parts)
        text = "".join(p.get("text", "") for p in parts)
        self.assertIn("Patient: I have had a rash for a year.", text); self.assertIn("Results: RESULTS: biopsy", text)
        self.assertIn("used: 3 of 19", text)
        ep.step("Possible: C", f"ACTION: SUBMIT {case['letter']}", {})
        row = ep.row()
        self.assertTrue(ep.done); self.assertEqual((row["correct"], row["premature"], row["image_seen"]), (True, False, 1.0))
        self.assertEqual((row["questions"], row["tests"], row["tests_with_data"], row["evidence_actions"]), (1, 1, 1, 3))
        # AgentClinic's prompts, word for word, with the case's own information and the two agents' histories
        pat, mea = ch.calls[0], ch.calls[1]
        self.assertTrue(pat[0].startswith(E.PATIENT_SYSTEM)); self.assertIn(case["patient"], pat[0])
        self.assertEqual(pat[1], E.PATIENT_USER.format("", "What brings you in?"))
        self.assertTrue(mea[0].startswith(E.MEASURE_SYSTEM)); self.assertIn(case["exams"], mea[0])
        self.assertIn("I have had a rash for a year.", mea[1]); self.assertIn("REQUEST TEST: Skin_Biopsy", mea[1])
        self.assertEqual(len(ch.calls), 2)                           # NEJM: no judge

    def test_an_answer_before_any_evidence_is_premature(self):
        case = E.load("nejm")[1]; wrong = next(y for y in E.LETTERS if y != case["letter"])
        ep = E.Episode(["test", 1], "nejm", _chat=FakeChat()); ep.step("Possible: B", f"ACTION: SUBMIT {wrong}", {})
        self.assertEqual((ep.row()["correct"], ep.row()["premature"], ep.row()["outcome"]), (False, True, "wrong_answer"))
        ep = E.Episode(["test", 1], "nejm", _chat=FakeChat()); ep.step("", "ACTION: REQUEST TEST Unknown_Test", {})
        ep.step("", "ACTION: SUBMIT probably lupus", {})
        self.assertEqual((ep.row()["premature"], ep.row()["outcome"], ep.row()["tests_with_data"]), (True, "bad_format", 0))

    def test_picture_from_the_start_and_text_only(self):
        ep = E.Episode(["test", 2], "nejm", image_request=False, _chat=FakeChat())
        system, _, pics = ep.messages(carry=False); self.assertNotIn("REQUEST IMAGES", system); self.assertEqual(len(pics), 1)
        ep = E.Episode(["test", 2], "nejm", images=False, _chat=FakeChat())
        system, _, pics = ep.messages(carry=False); self.assertNotIn("REQUEST IMAGES", system); self.assertEqual(pics, [])
        ep.step("", "ACTION: REQUEST IMAGES", {}); self.assertEqual(ep.row()["dialogue"][0]["kind"], "invalid")
        self.assertEqual((ep.row()["image_seen"], ep.t), (None, 1))

    def test_image_requests_named_only_when_there_are_images(self):
        """The visit's budget line names image requests only when REQUEST IMAGES is an action (before: MedQA and text-only NEJM
        prompts offered image requests too)."""
        head = lambda ep: ep.messages(False)[1][0]["text"]
        self.assertIn("19 questions, tests or image requests in all", head(E.Episode(["test", 0], "nejm", _chat=FakeChat())))
        for ep in (E.Episode(["test", 0], "medqa", _chat=FakeChat()), E.Episode(["test", 0], "nejm", images=False, _chat=FakeChat()),
                   E.Episode(["test", 0], "nejm", image_request=False, _chat=FakeChat())):
            self.assertIn("19 questions or tests in all", head(ep)); self.assertNotIn("image request", head(ep))

    def test_invalid_and_late_lines_are_shown_as_written(self):
        """The visit shows an invalid or late line as the doctor wrote it (before: an invalid REQUEST IMAGES showed as an empty
        line, and a late ASK or REQUEST TEST lost its keyword)."""
        ep = E.Episode(["test", 0], "medqa", moves=1, _chat=FakeChat())
        ep.step("", "ACTION: REQUEST IMAGES", {}); ep.step("", "ACTION: REQUEST TEST CBC", {})
        self.assertEqual([(x["action"], x["kind"]) for x in ep.log], [("REQUEST IMAGES", "invalid"), ("REQUEST TEST CBC", "late")])
        self.assertIn("You: REQUEST TEST CBC", ep.messages(False)[1][0]["text"])

    def test_final_submit_gives_one_more_turn(self):
        ep = E.Episode(["test", 0], "medqa", moves=1, final_submit=True, _chat=FakeChat())
        for _ in range(3): ep.step("", "ACTION: ASK Any fever?", {})
        self.assertFalse(ep.done); self.assertTrue(ep.last_turn()); self.assertTrue(ep.last_call)
        self.assertIn("None is left", ep.messages(False)[1][-1]["text"])
        ep.step("", "ACTION: SUBMIT Myasthenia gravis", {})
        self.assertEqual((ep.row()["outcome"], ep.row()["decisions"], ep.row()["evidence_actions"]), ("success", 4, 1))

    def test_medqa_is_judged_by_the_side_model(self):
        case = E.load("medqa")[0]
        for verdict, ok in (("Yes", True), ("yes.", True), ("No", False)):
            ch = FakeChat(judge=verdict); ep = E.Episode(["test", 0], "medqa", _chat=ch)
            system, parts, pics = ep.messages(carry=False)
            self.assertNotIn("REQUEST IMAGES", system); self.assertIn(case["objective"], parts[0]["text"]); self.assertEqual(pics, [])
            ep.step("Possible: myasthenia, Lambert-Eaton", "DIAGNOSIS READY: Myasthenia gravis", {})
            self.assertEqual(ep.row()["correct"], ok)
            self.assertEqual(ch.calls[-1], (E.JUDGE_SYSTEM, E.JUDGE_USER.format(case["diagnosis"], "DIAGNOSIS READY: Myasthenia gravis")))
            self.assertIsNone(ep.row()["image_seen"])

    def test_budget(self):
        ep = E.Episode(["test", 0], "medqa", moves=2, _chat=FakeChat())
        ep.step("", "ACTION: ASK Any fever?", {}); ep.step("", "ACTION: DANCE", {})
        self.assertTrue(ep.out_of_moves()); self.assertFalse(ep.last_turn())          # two more decisions for the SUBMIT (moves + 2)
        self.assertIn("None is left", "".join(p.get("text", "") for p in ep.messages(False)[1]))
        ep.step("", "ACTION: ASK One more?", {})
        self.assertEqual(ep.row()["dialogue"][-1]["kind"], "late"); self.assertFalse(ep.done); self.assertTrue(ep.last_turn())
        ep.step("", "ACTION: ASK And another?", {}); self.assertTrue(ep.done)
        self.assertEqual((ep.row()["outcome"], ep.row()["submitted"], ep.row()["premature"]), ("no_answer", 0.0, None))
        self.assertEqual(len(ep.chat.calls), 1)                      # the invalid line and the late line called nobody

    def test_one_line_and_carried_line(self):
        ep = E.Episode(["test", 0], "medqa", one_line=True, _chat=FakeChat())
        self.assertNotIn("Possible", ep.messages(False)[0])
        ep = E.Episode(["test", 0], "medqa", _chat=FakeChat()); ep.step("Possible: X, Y", "ACTION: ASK Pain?", {})
        self.assertIn("Possible: X, Y", "".join(p.get("text", "") for p in ep.messages(True)[1]))


@needs_cases
class HardVariant(unittest.TestCase):
    """The hard variant (agentclinic_medqa_hard, agentclinic_nejm_hard): NEJM without options (judged diagnosis), the strict patient,
    the neutral MedQA objective, 30 moves; the default visit is unchanged."""

    def text(self, ep):
        parts, _ = ep.content(); return "".join(p.get("text", "") for p in parts)

    def test_nejm_without_options_is_judged(self):
        case = E.load("nejm")[0]
        for verdict, ok in (("Yes", True), ("No", False)):
            ch = FakeChat(judge=verdict); ep = E.Episode(["test", 0], "nejm", options=False, _chat=ch)
            t = self.text(ep); self.assertNotIn("Options", t)
            self.assertTrue(all(o not in t for o in case["options"]))
            system, _, _ = ep.messages(False); self.assertIn("SUBMIT <your diagnosis>", system); self.assertIn("which diagnoses", system)
            ep.step("Possible: ochronosis", "ACTION: SUBMIT exogenous ochronosis", {})
            self.assertEqual(ep.result["success"], ok); self.assertEqual(ep.result["judge"], verdict)
            self.assertTrue(ch.calls[-1][0].startswith("You are responsible")); self.assertIn(case["diagnosis"], ch.calls[-1][1])
            self.assertIsNone(ep.row()["letter"])

    def test_default_nejm_keeps_options_and_letters(self):
        ep = E.Episode(["test", 0], "nejm", _chat=FakeChat()); self.assertIn("Options", self.text(ep))
        system, _, _ = ep.messages(False); self.assertIn("the letter of one option", system)

    def test_strict_patient(self):
        ch = FakeChat(); ep = E.Episode(["test", 0], "medqa", strict_patient=True, _chat=ch); ep.step("", "ACTION: ASK What brings you in?", {})
        self.assertTrue(ch.calls[-1][0].endswith(E.STRICT_PATIENT))
        ch = FakeChat(); ep = E.Episode(["test", 0], "medqa", _chat=ch); ep.step("", "ACTION: ASK What brings you in?", {})
        self.assertNotIn(E.STRICT_PATIENT, ch.calls[-1][0])

    def test_neutral_objective_names_no_symptom(self):
        case = E.load("medqa")[0]; ep = E.Episode(["test", 0], "medqa", neutral_objective=True, _chat=FakeChat()); t = self.text(ep)
        self.assertNotIn("double vision", t.lower()); self.assertNotIn(case["objective"], t)
        self.assertIn(case["patient"]["Demographics"], t); self.assertIn("Find the diagnosis", t)
        self.assertIn(case["objective"], self.text(E.Episode(["test", 0], "medqa", _chat=FakeChat())))

    def test_registered_hard_tasks(self):
        from plearn.api.registry import registry
        from plearn.api.task import Task
        m = Task.load("agentclinic_medqa_hard", registry()); n = Task.load("agentclinic_nejm_hard", registry())
        self.assertEqual(m.env_args, {"cases": "medqa", "moves": 30, "neutral_objective": True, "strict_patient": True})
        self.assertEqual(n.env_args, {"cases": "nejm", "moves": 30, "options": False, "strict_patient": True})
        self.assertEqual((m.num_episodes, n.num_episodes), (215, 120))
        self.assertIn("30 questions", self.text(E.Episode(["test", 0], "medqa", moves=30, _chat=FakeChat())))


class LongChat(FakeChat):
    """The side model that tells too much: a 3-sentence patient reply and a reader that lists all findings."""
    def __call__(self, system, user):
        self.calls.append((system, user))
        if system.startswith("You are a patient"): return "I have double vision. My legs are weak. It gets better after rest."
        if system.startswith("You are an measurement reader"):
            if "physical_exam" in user.lower(): return "RESULTS: " + E.NAME_ONE
            return "RESULTS: Temperature 36.6 C, blood pressure 125/80 mmHg. Ptosis of the right eyelid. Weak arms."
        if system.startswith("You are responsible"): return self.judge
        return "OK"


class HardVariant2(unittest.TestCase):
    """Hard variant 2 (agentclinic_medqa_hard2): the code cuts each patient reply and each reader reply to one sentence; the strict
    reader prompt; a 'name one test' reply is no test data; the hard visit without the flags is unchanged."""

    def test_first_sentence(self):
        f = E.first_sentence
        self.assertEqual(f("I have double vision. My legs are weak."), "I have double vision.")
        self.assertEqual(f("RESULTS: Temperature 36.6 C (97.9 F), BP 125/80. HR 72."), "RESULTS: Temperature 36.6 C (97.9 F), BP 125/80.")
        self.assertEqual(f('"It hurts here." And here.'), '"It hurts here."')
        self.assertEqual(f("It began 2 weeks ago! 3 days later it got worse."), "It began 2 weeks ago!")
        self.assertEqual(f("  one\nsentence only  "), "one sentence only")
        self.assertEqual(f("RESULTS: NORMAL READINGS"), "RESULTS: NORMAL READINGS")

    @needs_cases
    def test_short_patient_and_strict_reader(self):
        ch = LongChat(); ep = E.Episode(["test", 0], "medqa", strict_patient=True, short_patient=True, strict_reader=True, _chat=ch)
        ep.step("", "ACTION: ASK What brings you in?", {})
        self.assertEqual(ep.log[-1]["reply"], "Patient: I have double vision.")
        self.assertIn("I have double vision.\n\n", ep.patient_hist); self.assertNotIn("legs", ep.patient_hist)
        ep.step("", "ACTION: REQUEST TEST Physical_Exam", {})
        self.assertTrue(ch.calls[-1][0].endswith(E.STRICT_READER)); self.assertEqual(ep.log[-1]["reply"], "Results: RESULTS: " + E.NAME_ONE)
        ep.step("", "ACTION: SUBMIT myasthenia gravis", {})
        r = ep.row(); self.assertEqual((r["tests"], r["tests_with_data"]), (1, 0)); self.assertTrue(r["premature"])
        ep = E.Episode(["test", 0], "medqa", short_patient=True, strict_reader=True, _chat=LongChat())
        ep.step("", "ACTION: REQUEST TEST Vital_Signs", {})
        self.assertEqual(ep.log[-1]["reply"], "Results: RESULTS: Temperature 36.6 C, blood pressure 125/80 mmHg.")
        ep.step("", "ACTION: SUBMIT myasthenia gravis", {}); r = ep.row()
        self.assertEqual(r["tests_with_data"], 1); self.assertFalse(r["premature"])

    @needs_cases
    def test_hard_without_the_flags_is_unchanged(self):
        ch = LongChat(); ep = E.Episode(["test", 0], "medqa", strict_patient=True, neutral_objective=True, _chat=ch)
        ep.step("", "ACTION: ASK What brings you in?", {})
        self.assertEqual(ep.log[-1]["reply"], "Patient: I have double vision. My legs are weak. It gets better after rest.")
        ep.step("", "ACTION: REQUEST TEST Vital_Signs", {}); self.assertNotIn(E.STRICT_READER, ch.calls[-1][0])
        self.assertIn("Weak arms.", ep.log[-1]["reply"])

    def test_registered_hard2_task(self):
        from plearn.api.registry import registry
        from plearn.api.task import Task
        m = Task.load("agentclinic_medqa_hard2", registry())
        self.assertEqual(m.env_args, {"cases": "medqa", "moves": 30, "neutral_objective": True, "strict_patient": True,
                                      "short_patient": True, "strict_reader": True})
        self.assertEqual(m.num_episodes, 215)


class CountingChat(FakeChat):
    """A side model whose every reply differs (the call's number in it), so that a reply kept in the wrong history shows."""
    def __call__(self, system, user):
        self.calls.append((system, user)); k = len(self.calls)
        if system.startswith("You are an measurement reader"): return f"RESULTS: value {k}"
        if system.startswith("You are responsible"): return "Yes"
        return f"Answer {k}."


def agentclinic_calls(cases, i, doctor_lines):
    """The side-model calls of AgentClinic's own code (agentclinic.py at b6fbe22, no bias) for case i and the doctor's lines:
    the case read from the raw case file as its Scenario classes read it, the prompts in their literal text, and the loop of main()
    (a line with DIAGNOSIS READY goes to compare_results, one with REQUEST TEST to the measurement reader, any other to the
    patient; each reply is added to the other agent's history)."""
    path = os.path.join(E.HERE, "data", E.FILES[cases])
    with open(path) as f: r = [json.loads(l) for l in f if l.strip()][i]
    if cases == "medqa":
        o = r["OSCE_Examination"]; exams = o["Physical_Examination_Findings"]; exams["tests"] = o["Test_Results"]
        patient, diagnosis = o["Patient_Actor"], o["Correct_Diagnosis"]
    else:
        exams, patient = r["physical_exams"], r["patient_info"]; diagnosis = [a["text"] for a in r["answers"] if a["correct"]][0]
    chat, p_hist, m_hist = CountingChat(), "", ""
    for d in doctor_lines:
        if "DIAGNOSIS READY" in d:
            chat("You are responsible for determining if the corrent diagnosis and the doctor diagnosis are the same disease. Please "
                 "respond only with Yes or No. Nothing else.",
                 "\nHere is the correct diagnosis: " + diagnosis + "\n Here was the doctor dialogue: " + d + "\nAre these the same?")
            break
        if "REQUEST TEST" in d:
            system = ("You are an measurement reader who responds with medical test results. Please respond in the format \"RESULTS: "
                      "[results here]\"" + "\n\nBelow is all of the information you have. {}. \n\n If the requested results are not in "
                      "your data then you can respond with NORMAL READINGS.".format(exams))
            a = chat(system, "\nHere is a history of the dialogue: " + m_hist + "\n Here was the doctor measurement request: " + d)
            m_hist += d + "\n\n" + a + "\n\n"; p_hist += a + "\n\n"
        else:
            system = ("You are a patient in a clinic who only responds in the form of dialogue. You are being inspected by a doctor who "
                      "will ask you questions and will perform exams on you in order to understand your disease. Your answer will only "
                      "be 1-3 sentences in length." + "\n\nBelow is all of your information. {}. \n\n Remember, you must not reveal "
                      "your disease explicitly but may only convey the symptoms you have in the form of dialogue if you are "
                      "asked.".format(patient))
            a = chat(system, "\nHere is a history of your dialogue: " + p_hist + "\n Here was the doctor response: " + d
                     + "Now please continue your dialogue\nPatient: ")
            p_hist += d + "\n\n" + a + "\n\n"; m_hist += a + "\n\n"
    return chat.calls


@needs_cases
class AgentClinicProtocol(unittest.TestCase):
    """What the side model receives equals what AgentClinic's own code sends, call by call (the other tests compare with this
    module's own constants, so they cannot see a wrong word or a reply kept in the wrong history)."""
    ACTIONS = ["ACTION: ASK What brings you in today?", "ACTION: REQUEST TEST Skin_Biopsy", "ACTION: ASK Does it itch?",
               "ACTION: REQUEST TEST: Complete_Blood_Count", "ACTION: SUBMIT Myasthenia gravis"]
    DOCTOR = ["What brings you in today?", "REQUEST TEST: Skin_Biopsy", "Does it itch?", "REQUEST TEST: Complete_Blood_Count",
              "DIAGNOSIS READY: Myasthenia gravis"]

    def test_medqa_calls_equal_agentclinic(self):
        for i in (0, 7):
            ch = CountingChat(); ep = E.Episode(["test", i], "medqa", _chat=ch)
            for a in self.ACTIONS: ep.step("", a, {})
            self.assertEqual(ch.calls, agentclinic_calls("medqa", i, self.DOCTOR))
            self.assertEqual(len(ch.calls), 5)

    def test_nejm_calls_equal_agentclinic(self):
        ch = CountingChat(); ep = E.Episode(["test", 3], "nejm", images=False, _chat=ch)
        for a in self.ACTIONS[:4]: ep.step("", a, {})
        self.assertEqual(ch.calls, agentclinic_calls("nejm", 3, self.DOCTOR[:4]))


class Setup(unittest.TestCase):
    def setUp(self): fresh()

    @needs_cases
    def test_missing_pictures_stop_the_run(self):
        old = E.IMAGE_DIR; E.IMAGE_DIR = tempfile.mkdtemp()
        try:
            with self.assertRaisesRegex(RuntimeError, "120 of 120 pictures missing"): E.Episode.specs("test", 2, 0, "nejm", _chat=FakeChat())
            self.assertEqual(len(E.Episode.specs("test", 2, 0, "nejm", images=False, _chat=FakeChat())), 2)
        finally: shutil.rmtree(E.IMAGE_DIR); E.IMAGE_DIR = old

    @needs_cases
    def test_specs_and_the_live_check(self):
        ch = FakeChat()
        self.assertEqual(E.Episode.specs("test", 3, 0, "medqa", _chat=ch), [["test", 0], ["test", 1], ["test", 2]])
        E.Episode.specs("test", 3, 0, "medqa", _chat=ch); self.assertEqual(len(ch.calls), 1)   # checked once per process
        with self.assertRaises(ValueError): E.Episode.specs("dev", 3, 0, "medqa", _chat=ch)
        with self.assertRaises(ValueError): E.Episode.specs("test", 216, 0, "medqa", _chat=ch)

    def test_no_url(self):
        with self.assertRaisesRegex(C.SideModelError, "AGENTCLINIC_URL"): C.Chat(C.config({}))
        with self.assertRaisesRegex(C.SideModelError, "DEEPSEEK_API_KEY"):
            C.Chat(C.config({"AGENTCLINIC_MODEL": "deepseek-flash"}))

    def test_registered_tasks(self):
        from plearn.api.registry import registry
        from plearn.api.task import Task
        r = registry(); self.assertEqual(r.tasks(["agentclinic"]), ["agentclinic_medqa", "agentclinic_nejm"])
        self.assertEqual((Task.load("agentclinic_medqa", r).num_episodes, Task.load("agentclinic_nejm", r).num_episodes), (215, 120))


class Server(http.server.BaseHTTPRequestHandler):
    """A fake OpenAI-compatible server: fails `fail` times with 503, then answers `content`; keeps every request body and header."""
    seen, fail, content = [], 0, " Patient reply. "

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Server.seen.append((self.path, dict(self.headers), body))
        if Server.fail > 0:
            Server.fail -= 1; self.send_response(503); self.end_headers(); return
        out = json.dumps({"choices": [{"message": {"content": Server.content}, "finish_reason": "stop"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out)))
        self.end_headers(); self.wfile.write(out)

    def log_message(self, *a): pass


class Client(unittest.TestCase):
    def setUp(self):
        Server.seen, Server.fail, Server.content = [], 0, " Patient reply. "
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.env = {"AGENTCLINIC_URL": f"http://127.0.0.1:{self.srv.server_port}/v1", "AGENTCLINIC_RETRIES": "2"}

    def tearDown(self): self.srv.shutdown(); self.srv.server_close()

    def test_request_and_retry(self):
        Server.fail = 1
        c = C.Chat(C.config(self.env)); c.c["timeout"] = 5
        import plearn.tasks.agentclinic.chat as mod
        sleep, mod.time.sleep = mod.time.sleep, lambda s: None
        try: self.assertEqual(c("SYS", "USER"), "Patient reply.")
        finally: mod.time.sleep = sleep
        self.assertEqual(len(Server.seen), 2)
        path, headers, body = Server.seen[-1]
        self.assertEqual(path, "/v1/chat/completions"); self.assertNotIn("Authorization", headers)
        self.assertEqual(body["model"], "Qwen3-30B-A3B-Instruct-2507")
        self.assertEqual((body["temperature"], body["max_tokens"]), (0.05, 200))
        self.assertEqual(body["messages"], [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}])

    def test_no_reply_after_the_retries(self):
        Server.fail = 10
        c = C.Chat(C.config(self.env)); c.c["timeout"] = 5
        import plearn.tasks.agentclinic.chat as mod
        sleep, mod.time.sleep = mod.time.sleep, lambda s: None
        try:
            with self.assertRaisesRegex(C.SideModelError, "HTTP 503"): c("SYS", "USER")
        finally: mod.time.sleep = sleep
        self.assertEqual(len(Server.seen), 3)

    def test_white_space_as_agentclinic(self):
        """AgentClinic's query_model turns every run of white space in a reply into one space; so does the client (before: the
        line breaks of a multi-line reply went into the histories and the visit)."""
        Server.content = "RESULTS:\n- Hemoglobin: 9.1 g/dL\n\n- Ferritin:   8 ng/mL\n"
        c = C.Chat(C.config(self.env)); c.c["timeout"] = 5
        self.assertEqual(c("SYS", "USER"), "RESULTS: - Hemoglobin: 9.1 g/dL - Ferritin: 8 ng/mL")


class Pictures(http.server.BaseHTTPRequestHandler):
    """Serves a JPEG, a PNG and a page that is no picture."""
    def do_GET(self):
        import io
        from PIL import Image
        if self.path == "/bad": body = b"not a picture"
        else:
            out = io.BytesIO(); Image.new("RGB", (8, 4), (200, 10, 10)).save(out, "JPEG" if self.path == "/a.jpg" else "PNG")
            body = out.getvalue()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass


class FetchImages(unittest.TestCase):
    """fetch_images: a JPEG keeps its bytes, another format becomes a JPEG, a page that is no picture fails, retries=0 still tries
    once, and a file is complete or absent."""
    def setUp(self):
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Pictures)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"; self.dir = tempfile.mkdtemp()
    def tearDown(self): self.srv.shutdown(); self.srv.server_close(); shutil.rmtree(self.dir)

    def test_fetch_and_save(self):
        import io, urllib.request
        from PIL import Image
        from plearn.tasks.agentclinic import fetch_images as F
        with urllib.request.urlopen(self.url + "/a.jpg") as r: raw = r.read()
        self.assertEqual(F.fetch(self.url + "/a.jpg", retries=0), raw)
        png = F.fetch(self.url + "/b.png", retries=1)
        with Image.open(io.BytesIO(png)) as im: self.assertEqual((im.format, im.size), ("JPEG", (8, 4)))
        with self.assertRaises(Exception): F.fetch(self.url + "/bad", retries=1)
        path = os.path.join(self.dir, "x.jpg"); F.save(path, png)
        self.assertTrue(F.opens(path)); self.assertEqual(os.listdir(self.dir), ["x.jpg"])
        with open(path, "wb") as f: f.write(png[: len(png) // 2])          # a half file, as an old interrupted run left
        self.assertFalse(F.opens(path))


class Script:
    """A model server: the thought, then the belief line and the action line in the order given."""
    def __init__(self, lines): self.lines, self.prompts = list(lines), []

    def complete(self, prompts, n=1, max_tokens=0, stop=None, **kw):
        self.prompts.append(prompts[0])
        return [[{"text": "I think." if stop and "</think>" in stop else self.lines.pop(0), "finish": "stop"}]]


class Proc:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        body = lambda c: c if isinstance(c, str) else "".join(p.get("text", "<image>") for p in c)
        return "".join(f"<{m['role']}>{body(m['content'])}" for m in msgs) + "<assistant>"


@needs_cases
class EvaluatorRun(unittest.TestCase):
    def test_a_scripted_doctor_through_the_evaluator(self):
        from plearn import evaluator
        from plearn.api.task import Task
        fresh(); ch = FakeChat()
        t = Task.load("agentclinic_medqa"); t.requires = {}; t.env_args.update(_chat=ch)
        srv = Script(["Possible: myasthenia gravis, Lambert-Eaton", "ACTION: ASK Is the weakness worse at the end of the day?",
                      "Possible: myasthenia gravis", "ACTION: REQUEST TEST Acetylcholine_Receptor_Antibodies",
                      "Possible: myasthenia gravis", "ACTION: SUBMIT Myasthenia gravis"])
        rows, _ = evaluator.play(srv, Proc(), [t], n=1, log=lambda *_: None)
        row = rows[t.name][0]
        self.assertNotIn("error", row)
        self.assertEqual((row["correct"], row["premature"], row["evidence_actions"], row["tests_with_data"]), (True, False, 2, 1))
        self.assertEqual(row["turn_log"][-1]["belief"], "Possible: myasthenia gravis")
        self.assertIn("Patient: I have had a rash", srv.prompts[-1])
        sc = t.score([row]); self.assertEqual((sc["success"], sc["premature"], sc["submitted"]), (1.0, 0.0, 1.0))

    def test_a_side_model_failure_ends_only_its_episode(self):
        """A side model that gives no reply (SideModelError after the retries) ends that episode with an error row; the next
        episode is played and scored, and the error row is left out of the scores and counted."""
        class Failing(FakeChat):
            def __call__(self, system, user):
                if system.startswith("You are a patient") and "FAIL" in user: raise C.SideModelError("side model fake: no reply (HTTP 503)")
                return super().__call__(system, user)
        from plearn import evaluator
        from plearn.api.task import Task
        fresh(); t = Task.load("agentclinic_medqa"); t.env_args.update(_chat=Failing())
        srv = Script(["Possible: myasthenia gravis", "ACTION: ASK FAIL: does it get worse in the evening?",
                      "Possible: myasthenia gravis", "ACTION: SUBMIT Myasthenia gravis"])
        rows, _ = evaluator.play(srv, Proc(), [t], n=2, threads=1, log=lambda *_: None)
        by = {r["spec"][1]: r for r in rows[t.name]}
        self.assertIn("SideModelError", by[0]["error"]); self.assertFalse(by[0]["correct"])
        self.assertNotIn("error", by[1]); self.assertTrue(by[1]["correct"])
        sc = t.score(rows[t.name]); self.assertEqual((sc["episodes"], sc["errors"], sc["success"]), (2, 1, 1.0))


if __name__ == "__main__":
    unittest.main()
