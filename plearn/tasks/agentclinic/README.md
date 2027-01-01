# AgentClinic

AgentClinic's clinical cases as test-only tasks: the agent is the doctor, asks a simulated patient questions, requests test
results and gives one diagnosis. A side model plays AgentClinic's patient and measurement reader with AgentClinic's own prompts and,
for the MedQA cases, judges the diagnosis as AgentClinic's moderator. No training task uses AgentClinic.

| | |
|---|---|
| Source | AgentClinic (Schmidgall et al., 2024; github.com/SamuelSchmidgall/AgentClinic, MIT license: `data/LICENSE.AgentClinic.txt`), commit b6fbe22 |
| `agentclinic_medqa` | `data/agentclinic_medqa_extended.jsonl`: 215 text cases (OSCE format). The answer is a free-text diagnosis; the side model judges it with AgentClinic's prompt ("Are these the same?"), as AgentClinic does |
| `agentclinic_nejm` | `data/agentclinic_nejm_extended.jsonl`: 120 cases from the NEJM Image Challenge, each with a picture and 5 answer options. The options are shown as letters A-E (AgentClinic does not show them) and the answer is a letter; no judge |
| Group | `agentclinic` = both |
| Episodes | one per case (episode i = case i), test split only |
| Budget | 19 questions, tests or image requests (AgentClinic's 20 doctor turns, the diagnosis included); after them only SUBMIT, and a visit without SUBMIT after 21 decisions fails. `PL_TEST_MOVES` (the 150 moves of the other tests) does not change it |
| Belief line | `Possible: ...`: the diagnoses still possible (MedQA), the letters still possible (NEJM) |

Checksums (sha256): `agentclinic_medqa_extended.jsonl` d35d2764..., `agentclinic_nejm_extended.jsonl` d945305e....

## The visit

Each turn the doctor writes one action line (after the belief line, unless `one_line`):

| Action | What comes back |
|---|---|
| `ACTION: ASK <words to the patient>` | the patient's reply, 1-3 sentences (AgentClinic's patient prompt with the case's patient information and the dialogue so far) |
| `ACTION: REQUEST TEST <test>` | the measurement reader's reply, `RESULTS: ...`, or NORMAL READINGS when the case has no such result (AgentClinic's measurement prompt with the case's examination findings and test results) |
| `ACTION: REQUEST IMAGES` | NEJM only: the case's picture, in every later prompt. Words after it are ignored (AgentClinic also looks only for `REQUEST IMAGES` in the line) |
| `ACTION: SUBMIT <answer>` | ends the visit. AgentClinic's own `DIAGNOSIS READY: <answer>` is read the same way |

A keyword counts only as a whole word (`REQUEST TESTS: CBC` is a test of CBC; `ASKING ...` is no action). Any other line uses up
a turn. The prompt keeps the whole visit: every question and reply, every test and result, and the picture once requested. In each
reply of the side model every run of white space becomes one space, as in AgentClinic's `query_model`.

## How it differs from AgentClinic

- The turn format is ours: a thought, then the belief line and the action line, in the same words as our other tests ("submit as
  soon as what you have learned determines the diagnosis, and not before"). AgentClinic's doctor writes free dialogue with
  `REQUEST TEST:` and `DIAGNOSIS READY:` inside it.
- NEJM: the 5 options are shown and the answer is a letter, so answers come from a fixed list and need no judge. The picture
  comes after `REQUEST IMAGES` (AgentClinic's `--doctor_image_request` mode) and then stays in the prompt. AgentClinic's code
  passes the picture only for its dataset `NEJM`, on the turn after the request (on every turn without `--doctor_image_request`);
  for `NEJM_Ext`, the case file used here, its doctor never gets the picture (`if dataset == "NEJM"` in its main loop).
- `REQUEST IMAGES` answers with the picture alone; in AgentClinic the patient also answers that line.
- The side model is Qwen3-30B-A3B-Instruct-2507 by default; AgentClinic used GPT-4. Its temperature (0.05) and reply cap (200
  tokens) are AgentClinic's.
- No bias prompts (AgentClinic's optional patient and doctor biases are off, as in its default run).
- The moderator's reply: a reply that starts with "yes", in any case, counts as the same disease.
  AgentClinic counts it only when the whole reply, in lower case, is exactly "yes" (so "Yes." counts as a wrong diagnosis there).
- The moderator sees `DIAGNOSIS READY: <answer>`; AgentClinic gives it the doctor's whole line, which may hold more text.

## The early-answer field

There is no exact posterior here, so `premature` is a stand-in: the answer came before any test result from the case's data (a
test reply that is not NORMAL READINGS) and, for NEJM, before the picture was requested. A doctor can be right from the history
alone, so read it next to accuracy. The row also has `questions`, `tests`, `tests_with_data`, `image_seen` and the whole
`dialogue`.

## Run

From the repository root, prepare the case files and images. The two case files are verified against their pinned source revisions. NEJM owns the images, which are downloaded separately.

```bash
python scripts/prepare_benchmark_data.py agentclinic
python -m plearn.tasks.agentclinic.fetch_images
```

Start the side model on a separate GPU in its own shell. The endpoint is local to the host.

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --served-model-name Qwen3-30B-A3B-Instruct-2507 --host 127.0.0.1 --port 8000
```

Once the server is ready, run the evaluated agent on GPU 0.

```bash
export AGENTCLINIC_URL=http://127.0.0.1:8000/v1
METHOD=rlvb BENCH=agentclinic EVAL_GPUS=0 scripts/eval_qwen38_27b.sh
```

Use `METHOD=base` or `METHOD=belief` for the baselines. Before the first episode the evaluator checks the side model and all 120 images. The [client tests](../../../tests/tasks/test_agentclinic.py) use a local mock server. See [chat.py](chat.py) for supported endpoints.

## AgentClinic HARD

Run `METHOD=rlvb BENCH=agentclinic_hard scripts/eval_qwen38_27b.sh` with the same side model and pictures.
Each case allows 30 moves. MedQA uses `agentclinic_medqa_hard2` with a neutral opening, one sentence
per patient reply and one named test per measurement request. NEJM uses `agentclinic_nejm_hard`
with a free-text diagnosis and no answer choices. The moderator judges both sets.

Files: `ac_env.py` (the episode), `chat.py` (the side model), `fetch_images.py` (the NEJM pictures), `_ac.yaml` and the task files. `data/` includes the AgentClinic license. The downloaded cases and images stay local.
