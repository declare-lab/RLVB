# AndroidWorld

This extension adds a Desk app to [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84).
The agent follows clues in Desk to identify a work order, reads the underlying task and uses the phone to carry it out. AndroidWorld evaluates the resulting state. Each method covers 116 tasks for each of five seeds. [Turn limits](turn-limits.csv) range from 50 to 150.

The three methods receive the same task, current screenshot pair, UI description and visible action history.
Base (w/ belief) and RLVB also produce a belief line and carry the latest belief forward.
Generation uses temperature 0, up to 8,192 thinking tokens and 512 response tokens.
Full credit means a native score of 1. Premature completion means declaring completion before the limit without full credit.

The results table reports selected runs. The task seed controls the phone state and Desk assignment. All methods use greedy decoding and the same action parser.

## Phone host

Use Linux x86-64, KVM, local storage and Docker with support for isolated IPv6-only bridges. Each phone has a limit of three CPUs and 11 GiB of RAM. No host ports are exposed.
Supply an Android SDK container with a root user, Python 3.12, JDK 17, Bash, coreutils, flock, adb on PATH, and SDK tools under `/opt/android-sdk`. The setup uses emulator 36.2.12, command-line tools, platform 34 and build-tools 34.0.0. The reference image ID is `sha256:aa743a95daef5cd25c54fc37626c2521c03b9c9d8d1aac4cc287f3643a3e23f3`.

Prepare a local directory outside the repository. Place the AndroidWorld apps, AndroidEnv accessibility forwarder and offline map at the relative paths in [assets.sha256](assets.sha256). Extract the Google APIs Android 33 system image `x86_64-33_r17.zip` into this directory so `x86_64/system.img` exists. The ZIP SHA-256 is `0455f853dcaf23e89b44f810e4b6391e8ef356326ec0e6c25b7f3f9de9ff5659`. The SDK, image and app binaries are separate dependencies.

Run from the repository root with a Python environment matching the container.

```bash
export AW_DATA=/local/androidworld AW_IMAGE=android-sdk:local
git clone https://github.com/google-research/android_world.git "$AW_DATA/source"
git -C "$AW_DATA/source" checkout --detach 55ddaf5edc6f6c25673aed343907d5b9dca66f84
python3.12 -m pip install --target "$AW_DATA/python" -r benchmarks/androidworld_exploration/requirements-phone.txt
bash scripts/androidworld_phone.sh build
AW_SLOT=0 bash scripts/androidworld_phone.sh start
```

Build Desk once per data directory. Startup verifies the app hashes, offline network, display, virtual SIM, app state and seeded Desk content. When the worker is finished, use `AW_SLOT=0 bash scripts/androidworld_phone.sh stop` on the phone host.

## GPU host

Use the repository's Qwen3.8-27B evaluation environment and the same checkout on both hosts. Point each variable at a local full model directory with the tokenizer and processor. Set `AW_HOST` to the phone host's SSH alias for remote Docker access or leave it unset for local Docker.

```bash
export QWEN38_27B_PATH=/models/Qwen3.8-27B
export RLVB_27B_PATH=/models/Qwen3.8-27B-RLVB
export AW_HOST=phone-host
export AW_OUT="$PWD/runs/androidworld_exploration"
for method in base belief rlvb; do
    METHOD="$method" AW_SLOT=0 EVAL_GPUS=0 bash scripts/eval_androidworld_exploration.sh || exit 1
done
```

For a distributed run, start phone slots 0–29, then launch each unit 0–9 once, each on its own GPU. Use a common output directory and identical model paths. Choose one layout per output directory. `DRY=1` prints the assignment without contacting a phone or loading a model. To limit the seeds, set e.g. `SEEDS="1"`.

```bash
for i in {0..9}; do DRY=1 AW_UNIT="$i" bash scripts/eval_androidworld_exploration.sh; done
AW_UNIT=0 EVAL_GPUS=0 bash scripts/eval_androidworld_exploration.sh
```

## Verify

Run with Python assertions enabled. The scorer requires all 1,740 grades. It verifies the complete task grid, matched inputs, action parsing and recorded outcomes. For exported logs it reconstructs the visible prompt history and checks its hashes. No GPU is required. The protocol scorer also provides a sign-flip analysis by task family. The paper reports the paired t-test on per-task accuracy averaged over seeds.

```bash
d=benchmarks/androidworld_exploration
python3 "$d/test_protocol.py"
python3 "$d/test_budget.py"
python3 "$d/test_dispatch.py"
python3 "$d/score.py" runs/androidworld_exploration
```
