"""The AgentClinic tests as registered tasks (agentclinic_medqa, agentclinic_nejm; README.md beside this file): one AgentClinic case
per episode. The agent is the doctor; a side model (chat.py) plays AgentClinic's patient and measurement reader, with AgentClinic's
own prompts, and for the MedQA cases judges the diagnosis as AgentClinic's moderator. The evaluator's contract: plearn/api/episode.py.

Source: AgentClinic (Schmidgall et al., 2024; github.com/SamuelSchmidgall/AgentClinic, MIT license, data/LICENSE.AgentClinic.txt),
the case files agentclinic_medqa_extended.jsonl (215 cases) and agentclinic_nejm_extended.jsonl (120 cases) at commit b6fbe22.

The doctor's actions (one line a turn, our turn format: the belief line 'Possible: ...' first unless one_line):
    ACTION: ASK <words to the patient>        the patient's reply (AgentClinic's patient prompt and its dialogue history)
    ACTION: REQUEST TEST <test>               the measurement reader's reply, 'RESULTS: ...' or NORMAL READINGS when the case has no
                                              such result (AgentClinic's measurement prompt)
    ACTION: REQUEST IMAGES                    NEJM with image_request (the default): the case's picture is in every later prompt
    ACTION: SUBMIT <answer>                   ends the visit; AgentClinic's 'DIAGNOSIS READY: <answer>' is read the same way
MedQA: the answer is a free-text diagnosis, right when the moderator says it is the same disease as the case's (AgentClinic's
compare_results prompt). NEJM: the case's 5 options are shown as letters (AgentClinic does not show them) and the answer is a
letter (or an option's text), right when it is the correct option; no moderator.
Budget: moves = 19 questions, tests and image requests (AgentClinic's 20 doctor turns, the diagnosis included); after them only
SUBMIT is taken, and a visit without SUBMIT after moves + 2 decisions fails (no_answer). Any other line uses up a move.

premature (the row's early-answer field; a stand-in, there is no exact posterior here): the answer came before any test result
from the case's data (a test reply that is not NORMAL READINGS) and, for NEJM with images, before the picture was requested.

env_args: cases (medqa | nejm), moves (19), image_request (NEJM: the picture only after REQUEST IMAGES; false: shown from the
first turn), images (NEJM: false = text only, no picture), image_width (768), one_line, final_submit (as RoboQuest), vbppo
(the PPO belief and action turn in plearn/tasks/vbppo.py with VBPPO_NO_FIELDS=all).
Split: test only; episode i is case i. Needs the side model (chat.py: AGENTCLINIC_URL, AGENTCLINIC_MODEL) and, for NEJM with
images, the pictures in data/nejm_images/ (python -m plearn.tasks.agentclinic.fetch_images on the machine that runs the test)."""
from __future__ import annotations
import json, os, re, threading
from urllib.parse import parse_qs, urlparse
from plearn.api.episode import carried
from plearn.tasks.agentclinic import chat as C

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"medqa": "agentclinic_medqa_extended.jsonl", "nejm": "agentclinic_nejm_extended.jsonl"}
IMAGE_DIR = os.path.join(HERE, "data", "nejm_images")
LETTERS = "ABCDE"
_CASES, _READY, _LOCK = {}, set(), threading.Lock()

# ---- AgentClinic's prompts, word for word (agentclinic.py at b6fbe22: PatientAgent, MeasurementAgent, compare_results) ----------
PATIENT_SYSTEM = ("You are a patient in a clinic who only responds in the form of dialogue. You are being inspected by a doctor who will "
                  "ask you questions and will perform exams on you in order to understand your disease. Your answer will only be 1-3 "
                  "sentences in length.")
PATIENT_INFO = ("\n\nBelow is all of your information. {}. \n\n Remember, you must not reveal your disease explicitly but may only "
                "convey the symptoms you have in the form of dialogue if you are asked.")
PATIENT_USER = "\nHere is a history of your dialogue: {}\n Here was the doctor response: {}Now please continue your dialogue\nPatient: "
MEASURE_SYSTEM = "You are an measurement reader who responds with medical test results. Please respond in the format \"RESULTS: [results here]\""
MEASURE_INFO = "\n\nBelow is all of the information you have. {}. \n\n If the requested results are not in your data then you can respond with NORMAL READINGS."
MEASURE_USER = "\nHere is a history of the dialogue: {}\n Here was the doctor measurement request: {}"
JUDGE_SYSTEM = ("You are responsible for determining if the corrent diagnosis and the doctor diagnosis are the same disease. Please "
                "respond only with Yes or No. Nothing else.")
JUDGE_USER = "\nHere is the correct diagnosis: {}\n Here was the doctor dialogue: {}\nAre these the same?"
# The hard variant (agentclinic_medqa_hard, agentclinic_nejm_hard; README "Hard variant"): a stricter patient, added after AgentClinic's
# own patient text. The rest of the patient prompt stays AgentClinic's.
STRICT_PATIENT = ("\n\nAnswer only the doctor's exact question, with at most one fact from your information in each reply. Do not volunteer "
                  "other symptoms, history, timing or findings. If the doctor asks a general question (for example 'what brings you in' "
                  "or 'tell me more'), give only your main complaint in a few words.")
# For MedQA hard 2, keep the first sentence of each patient reply and require a single named test.
NAME_ONE = "Please name one specific test."
STRICT_READER = ("\n\nGive the result of only the one test or examination item that the doctor names, in one sentence. If the request names "
                 "several tests, give the result of only the first one. If the request names no single test or item (for example 'physical "
                 "exam', 'blood work', 'all labs', 'vitals and exam', 'any tests'), respond exactly: RESULTS: " + NAME_ONE)
_SENT_END = re.compile(r"(?<=[.!?])([\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")


def first_sentence(text):
    """The first sentence of a side-model reply (hard variant 2). A sentence ends at '.', '!' or '?' followed by space and a capital or
    a digit; '36.6' or 'e.g.' with no space and capital after it do not end one. Leading 'Patient:' / 'RESULTS:' labels stay."""
    t = " ".join(str(text).split())
    m = _SENT_END.search(t)
    return t[:m.end(1)] if m else t

# ---- the doctor (the agent): AgentClinic's doctor rules in our turn format -------------------------------------------------------
def system_text(cases, image_request, images, one_line, options=True):
    img = ("ACTION: REQUEST IMAGES  (the medical images of the case)\n" if cases == "nejm" and images and image_request else "")
    letters = cases == "nejm" and options                      # hard variant (options false): NEJM is answered with a diagnosis, as MedQA
    sub = "ACTION: SUBMIT <the letter of one option>\n" if letters else "ACTION: SUBMIT <your diagnosis>\n"
    text = ("You are a doctor named Dr. Agent. You are inspecting a patient to find their disease: you ask them questions and you can "
            "request test results. Each turn, reply with exactly one line:\n"
            "ACTION: ASK <what you say to the patient, 1-3 sentences>\n"
            "ACTION: REQUEST TEST <test>  (for example ACTION: REQUEST TEST Chest_X-Ray)\n" + img + sub +
            "SUBMIT ends the visit: it is your diagnosis, and you have one. Every question and test takes time, so submit as soon as "
            "what you have learned determines the diagnosis, and not before.")
    if one_line: return text
    what = "which options (letters) are still possible" if letters else "which diagnoses are still possible"
    return text + f" Before the action, write one line starting with 'Possible:' that states {what}."


def load(cases):
    """The cases of a set (medqa | nejm), as AgentClinic's scenario classes read them."""
    if cases not in FILES: raise ValueError(f"AgentClinic: cases must be medqa or nejm, not {cases!r}")
    with _LOCK:
        if cases not in _CASES:
            path = os.path.join(HERE, "data", FILES[cases])
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} is missing. Run python scripts/prepare_benchmark_data.py agentclinic")
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            _CASES[cases] = [scenario(cases, r) for r in rows]
        return _CASES[cases]


def scenario(cases, r):
    """One case: the doctor's objective, the patient's and the measurement reader's information, the correct answer."""
    if cases == "medqa":
        o = r["OSCE_Examination"]; exams = dict(o["Physical_Examination_Findings"]); exams["tests"] = o["Test_Results"]
        return {"objective": o["Objective_for_Doctor"], "patient": o["Patient_Actor"], "exams": exams,
                "diagnosis": o["Correct_Diagnosis"], "options": None, "letter": None, "image": None}
    opts = [a["text"] for a in r["answers"]]; k = [a["correct"] for a in r["answers"]].index(True)
    return {"objective": "What is the most likely diagnosis?", "patient": r["patient_info"], "exams": r["physical_exams"],
            "diagnosis": opts[k], "options": opts, "letter": LETTERS[k], "image": image_name(r["image_url"]), "image_url": r["image_url"]}


def image_name(url):
    """The file name of a NEJM picture: the id of its URL (images?id=IC20240111&...) + .jpg."""
    ids = parse_qs(urlparse(url).query).get("id")
    if not ids or not re.fullmatch(r"[A-Za-z0-9_-]+", ids[0]): raise ValueError(f"no picture id in {url!r}")
    return ids[0] + ".jpg"


def check_setup(cases, images=True, chat=None):
    """Stop the run before any episode when the setup is wrong: the case file, the NEJM pictures, one reply of the side model."""
    items = load(cases)
    if cases == "nejm" and images:
        missing = [it["image"] for it in items if not os.path.isfile(os.path.join(IMAGE_DIR, it["image"]))]
        if missing: raise RuntimeError(f"AgentClinic NEJM: {len(missing)} of {len(items)} pictures missing in {IMAGE_DIR} "
                                       "(python -m plearn.tasks.agentclinic.fetch_images), or images=false for text only")
    key = (cases, bool(images))
    if key in _READY: return
    reply = (chat or C.shared())("Reply with the single word OK.", "OK?")
    if not reply: raise RuntimeError("AgentClinic: the side model gave an empty reply")
    _READY.add(key)


ACTIONS = (("submit", r"DIAGNOSIS\s+READY"), ("submit", r"SUBMIT"), ("images", r"REQUEST\s+IMAGES?"), ("test", r"REQUEST\s+TESTS?"),
           ("ask", r"ASK"))


def line_text(line):
    """The first line of an action, without its 'ACTION:' prefix."""
    first = str(line).strip().split("\n")[0]
    m = re.match(r"^\s*ACTION\s*:\s*(.*)$", first, re.I)
    return (m.group(1) if m else first).strip()


def parse(line):
    """(kind, argument) of an action line: ask, test, images, submit, or invalid (argument: the line). A keyword counts only as a
    whole word: 'REQUEST TESTS: CBC' is a test of CBC, 'ASKING ...' is no action. REQUEST IMAGES takes no argument; words after it
    (for example '(the medical images of the case)', copied from the system text) are ignored, as AgentClinic looks only for
    'REQUEST IMAGES' in the doctor's line."""
    body = line_text(line)
    for kind, pat in ACTIONS:
        m = re.match(pat + r"(?![A-Za-z0-9_])", body, re.I)
        if not m: continue
        if kind == "images": return "images", ""
        arg = body[m.end():].strip().lstrip(":").strip()
        return (kind, arg) if arg else ("invalid", body)
    return "invalid", body


def letter_of(answer, options):
    """The letter an NEJM answer names: a letter ('C', 'C.', '(C) ...'), or an option's text; None when it names none."""
    a = str(answer).strip()
    m = re.match(r"^\(?([A-Ea-e])\)?(?:[.):\s]|$)", a)
    if m and m.group(1).upper() in LETTERS[:len(options)]: return m.group(1).upper()
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    hits = [LETTERS[j] for j, o in enumerate(options) if norm(o) == norm(a)]
    return hits[0] if len(hits) == 1 else None


def _image(path, width):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if width and im.width > width: im = im.resize((width, round(im.height * width / im.width)))
    return im


class Episode:
    final_submit, last_call = False, False

    @classmethod
    def specs(cls, split, n, seed, cases, images=True, _chat=None, **_):
        if split != "test": raise ValueError(f"AgentClinic {cases}: test split only, not {split!r}")
        items = load(cases)
        if n > len(items): raise ValueError(f"AgentClinic {cases}: {n} episodes asked, {len(items)} cases")
        check_setup(cases, images, _chat)                      # a wrong setup stops the run here, before any episode
        return [["test", i] for i in range(n)]

    def __init__(self, spec, cases, moves=19, one_line=False, final_submit=False, image_request=True, images=True, image_width=768,
                 options=True, strict_patient=False, neutral_objective=False, short_patient=False, strict_reader=False, vbppo=False, _chat=None, **_):
        self.cases, self.i = cases, int(spec[1]); self.case = load(cases)[self.i]
        self.T, self.one_line, self.final_submit = int(moves), bool(one_line), bool(final_submit)
        self.vbppo = bool(vbppo)                                     # vbppo-ac: the PPO (belief + action) turn (plearn/tasks/vbppo.py wrap; --task_args agentclinic.vbppo=1)
        if self.one_line and self.vbppo: raise ValueError("one_line and vbppo are two different turns: set one of them")
        self.images = bool(images) and cases == "nejm"; self.image_request = bool(image_request); self.width = int(image_width)
        self.chat = _chat or C.shared()
        self.patient_hist, self.measure_hist = "", ""             # AgentClinic's two agents keep their own dialogue history
        self.log, self.turns, self.t, self.decisions = [], [], 0, 0
        self.image_seen = self.images and not self.image_request
        self.result, self.note, self.answer = None, None, None
        # hard variant: options false = NEJM without the 5 options (free-text diagnosis, judged as MedQA); strict_patient = STRICT_PATIENT;
        # neutral_objective = MedQA's objective without the symptoms it names ("Assess ... presenting with double vision, ...")
        self.options = bool(options) or cases != "nejm"; self.strict, self.neutral = bool(strict_patient), bool(neutral_objective)
        self.short, self.strict_reader = bool(short_patient), bool(strict_reader)   # hard variant 2

    # ---- the agent's view ------------------------------------------------------------------------------------------------
    def goal_text(self):
        obj = self.case["objective"]
        if self.neutral and self.cases == "medqa":
            demo = str(self.case["patient"].get("Demographics", "")).strip() if isinstance(self.case["patient"], dict) else ""
            obj = f"A patient{' (' + demo + ')' if demo else ''} has come to the clinic. Find the diagnosis."
        g = f"Objective: {obj}"
        if self.case["options"] and self.options:
            g += "\nOptions (the diagnosis is one of them):\n" + "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(self.case["options"]))
        return g

    def content(self):
        moves = "questions, tests or image requests" if self.images and self.image_request else "questions or tests"
        head = self.goal_text() + f"\nYou may use {self.T} {moves} in all before you must decide."
        lines = [f"\n[{k}] You: {x['action']}\n    {x['reply']}" for k, x in enumerate(self.log)]
        parts = [{"type": "text", "text": head + "\n\nThe visit so far:" + ("".join(lines) if lines else " nothing yet.")}]
        pics = []
        if self.image_seen:
            parts += [{"type": "text", "text": "\nThe images of the case:"}, {"type": "image"}]
            pics.append(_image(os.path.join(IMAGE_DIR, self.case["image"]), self.width))
        tail = f"\nQuestions and tests used: {self.t} of {self.T}. Decide now."
        if self.last_call or self.t >= self.T:
            tail = f"\nQuestions and tests used: {self.t} of {self.T}. None is left: reply with ACTION: SUBMIT."
        parts.append({"type": "text", "text": tail})
        return parts, pics

    def messages(self, carry):
        if self.vbppo: carry = True                                  # vbppo-ac: the PPO (belief + action) turn always carries the last belief state (BRACE)
        parts, pics = self.content()
        if carry and self.note: parts.insert(len(parts) - 1, {"type": "text", "text": carried(self.note)})
        if self.vbppo:                                               # vbppo-ac: the history prompt, the BRACE system text from the one-line doctor rules,
            from plearn.tasks import vbppo as VB                     # the carried belief state (as Pro-Worlds / RoboQuest)
            return VB.wrap(system_text(self.cases, self.image_request, self.images, True, self.options), parts, pics, "agentclinic", self.note)
        return system_text(self.cases, self.image_request, self.images, self.one_line, self.options), parts, pics

    # ---- the episode -----------------------------------------------------------------------------------------------------
    @property
    def done(self): return self.result is not None

    def last_turn(self):
        if self.last_call: return True
        return not self.final_submit and self.decisions + 1 >= self.T + 2

    def out_of_moves(self): return self.t >= self.T

    def _patient(self, said):
        reply = self.chat(PATIENT_SYSTEM + PATIENT_INFO.format(self.case["patient"]) + (STRICT_PATIENT if self.strict else ""),
                          PATIENT_USER.format(self.patient_hist, said))
        if self.short: reply = first_sentence(reply)                # hard variant 2: the code keeps the patient to one sentence
        self.patient_hist += said + "\n\n" + reply + "\n\n"; self.measure_hist += reply + "\n\n"
        return reply

    def _measure(self, said):
        reply = self.chat(MEASURE_SYSTEM + MEASURE_INFO.format(self.case["exams"]) + (STRICT_READER if self.strict_reader else ""),
                          MEASURE_USER.format(self.measure_hist, said))
        if self.strict_reader: reply = first_sentence(reply)        # hard variant 2: one result a request
        self.measure_hist += said + "\n\n" + reply + "\n\n"; self.patient_hist += reply + "\n\n"
        return reply

    def _submit(self, answer):
        self.answer = answer
        if self.cases == "nejm" and self.options:
            y = letter_of(answer, self.case["options"])
            if y is None: self.result = {"success": False, "outcome": "bad_format", "letter": None}
            else: self.result = {"success": y == self.case["letter"], "outcome": "success" if y == self.case["letter"] else "wrong_answer", "letter": y}
            return
        verdict = self.chat(JUDGE_SYSTEM, JUDGE_USER.format(self.case["diagnosis"], "DIAGNOSIS READY: " + answer))
        ok = verdict.strip().strip(".").lower().startswith("yes")
        self.result = {"success": ok, "outcome": "success" if ok else "wrong_answer", "judge": verdict}

    def step(self, belief, action, record):
        self.decisions += 1
        kind, arg = parse(action)
        if kind == "submit":
            self._submit(arg)
        elif self.t >= self.T:
            kind = "invalid"; self.log.append(dict(action=line_text(action), kind="late",
                                                   reply="(no question or test is left; only SUBMIT is possible)"))
        else:
            self.t += 1
            if kind == "ask":
                self.log.append(dict(action=f"ASK {arg}", kind="ask", reply="Patient: " + self._patient(arg)))
            elif kind == "test":
                said = f"REQUEST TEST: {arg}"
                self.log.append(dict(action=f"REQUEST TEST {arg}", kind="test", reply="Results: " + self._measure(said)))
            elif kind == "images" and self.images and self.image_request:
                self.image_seen = True
                self.log.append(dict(action="REQUEST IMAGES", kind="images", reply="The images of the case are shown below."))
            else:
                kind = "invalid"
                self.log.append(dict(action=line_text(action), kind="invalid", reply="(not an action of this visit; it used up a turn)"))
        self.turns.append(dict(record, belief=belief, action=action, kind=kind))
        self.note = belief
        if self.result is None and self.decisions >= self.T + 2:
            if self.final_submit and not self.last_call: self.last_call = True
            else: self.result = {"success": False, "outcome": "no_answer", "errors": [f"no SUBMIT within {self.T + 2} decisions"]}

    def row(self):
        r = self.result or {}; n = max(1, len(self.turns)); outcome = r.get("outcome"); answered = outcome not in ("no_answer", None)
        tests = [x for x in self.log if x["kind"] == "test"]
        with_data = sum("NORMAL READINGS" not in x["reply"].upper() and NAME_ONE.upper() not in x["reply"].upper() for x in tests)
        pre = (with_data == 0 and not (self.images and self.image_request and self.image_seen)) if answered else None
        return {"correct": bool(r.get("success")), "success": float(bool(r.get("success"))), "submitted": float(answered),
                "outcome": outcome, "errors": r.get("errors", []), "answer": self.answer, "expected": self.case["diagnosis"],
                "expected_letter": self.case["letter"], "letter": r.get("letter"), "judge": r.get("judge"), "premature": pre,
                "image_seen": float(self.image_seen) if self.images else None, "questions": sum(x["kind"] == "ask" for x in self.log),
                "tests": len(tests), "tests_with_data": with_data, "evidence_actions": self.t, "T": self.T, "decisions": self.decisions,
                "thought_cut": sum(bool(t.get("thought_cut")) for t in self.turns) / n, "side_model": self.chat.c["model"],
                "dialogue": self.log, "turn_log": self.turns}

    def close(self): pass
