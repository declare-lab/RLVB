"""The VB-PPO turn (Verbalized-Belief PPO, adapted from Agent-BRACE) for ONE model (docs/training.md): the model thinks, then writes its belief state as BRACE's
certainty-labelled bullets inside <belief_state> </belief_state>, then the action inside <action> </action>.

Source: Agent-BRACE (arXiv 2605.11436), code meow_tea_train/agentic_menu/sync_textworld/ (Apache-2.0):
  agent.py:31-99    the belief prompt (_FINETUNED_BELIEF_STATE_PROMPT_TEMPLATE): STRICT RULES, UPDATE RULES, CERTAINTY SCALE,
                    MANDATORY COVERAGE, FORMAT, examples. Kept word for word, except: the MANDATORY COVERAGE list (TextWorld's
                    location / exits / objects / inventory / sub-goals) is replaced by the hidden facts of each of our tasks
                    (FIELDS), and its first line "Output ONLY a belief state ..." is replaced by BRACE's single-model output
                    instruction (agent.py:241-245, thinking_variant goal_memory_belief_state).
  agent.py:1084-1121  the context of a turn: the game description, "Belief state:" + the model's own last belief, the current
                    observation. No earlier observation and no earlier reply.
  belief_state_lm_trainer.py:363-481  the format gate and the certainty-label diversity (format_compliance, diversity below).

The context of a turn here (messages / wrap; our PPO context in the BRACE style): the task's OWN test
prompt of the two-line turn (rules + the history of observations and actions + the current observation, no earlier thought: the
same context as the RLVB (EM) test and the per-turn GRPO / PPO), with the model's own last belief state carried where the two-line turn
carries its belief line (carried_belief), and the BRACE system text (system). The 8 games (DomainEpisode), RoboQuest
(plearn/tasks/roboquest/bench_env.py) and Pro-Worlds (plearn/tasks/proworlds/proworlds_env.py) all take vbppo=True; since pack-v176-v179
(vbppo-ac) also AgentClinic (plearn/tasks/agentclinic/ac_env.py; its one-line system text) and CodeARC (DomainEpisode), test form
VBPPO_NO_FIELDS=all only (they have no FIELDS entry).
For CodeARC-Write the two-line system text uses key codearc_write and VBPPO_NO_FIELDS=all. The action is the first line
of <action>, and a block action gets its block from plearn/api/episode.py turn (code_block after the belief state and the open <action> tag).
BRACE's own context (the rules, the last belief and the NEWEST observation only) is messages_newest: kept, not used.

obs_facts(ep): the judge's text of what the newest observation shows (visible facts only: no hidden state). BRACE's
observations are text already; ours are pictures for 7 of the 8 tasks, and the judge of the state-tracking term needs the
observation as text (with VBPPO_JUDGE_IMAGE=1 the judge also gets the picture).
raw_state_facts(ep): the hidden true state of the game from the engine (BRACE agent.py:1316-1322 get_raw_state_facts_str), for
the judge of the state-correctness term.

DomainEpisode(..., vbppo=True) (plearn/tasks/domain.py) uses messages(); plearn eval: --task_args <dataset>.vbppo=1. Not set:
no change."""
from __future__ import annotations
import re
import sys

BELIEF_TOKENS = 1024          # BRACE: the belief state's max_new_tokens (the belief model's generation cap)
ACTION_TOKENS = 200           # our action cap (the verl rows' answer_tokens, plearn/frameworks/verl.py)
OPEN_B, CLOSE_B, OPEN_A, CLOSE_A = "<belief_state>", "</belief_state>", "<action>", "</action>"

# BRACE agent.py:241-245 (thinking_variant goal_memory_belief_state), the single-model instruction, word for word
SINGLE_MODEL = ("Using the goal description above, your previous belief state (if any), and the current observation, construct an "
                "updated belief state and take the next action.\n\nOutput your updated belief state within <belief_state> "
                "</belief_state> tags, then output the final action within <action> </action> tags.")

# BRACE agent.py:46-99, word for word; {coverage} = the task's fields (the module text)
BRACE_RULES = """\
━━━ STRICT RULES ━━━
Your belief state MUST NOT contain:
- Any next action, plan, or intention.
- Forward-looking phrases: "I will", "I should", "my next step", "I plan to", etc.
- Any recommendation about which command to execute.
ONLY record what you have already observed or can directly infer from past observations.

━━━ UPDATE RULES ━━━
- If the current observation CONFIRMS a previous bullet → upgrade it to "confirmed".
- If the current observation CONTRADICTS a previous bullet → replace it immediately.
- If you visit a room and do NOT observe object X there → downgrade X's location bullet to "ruled out".
- Never carry forward a stale bullet that conflicts with a direct observation.

━━━ CERTAINTY SCALE ━━━
Every bullet MUST contain exactly one of these markers, used naturally in the sentence:

  confirmed / certain   → directly observed this turn
  almost certain        → observed previously, no contradicting evidence since
  probable              → inferred from goal structure or strong pattern
  possible              → no visit yet, some contextual reason to believe
  unlikely              → visited nearby rooms, no supporting evidence found
  doubtful              → contradicting evidence exists
  ruled out             → directly observed to be false this turn

Never use "unknown" — if you have no evidence, write "possible" and note it \
reflects no evidence either way.

━━━ MANDATORY COVERAGE ━━━
You MUST cover each of these in at least one bullet:
{coverage}

━━━ FORMAT ━━━
- One bullet per distinct fact, starting with "- ".
- Every bullet contains exactly one certainty marker from the scale above.
- No JSON, no percentages, no key-value pairs.

Examples:
- It is confirmed that I am in the kitchen.
- The east exit almost certainly leads to the hallway based on prior exploration.
- The key is probably still in the living room where I last saw it.
- It is possible the chest in the bedroom contains the goal item, though I have not visited.
- The couch is ruled out from the bedroom — I visited and did not observe it there.
- It is doubtful the garden door is unlocked given every other door here has been locked.
- It is confirmed that I am carrying only the brass key."""

# the hidden facts each task tracks (in place of BRACE's TextWorld list: location, exits, goal objects, inventory, sub-goals)
FIELDS = {
    "mastermind": ["Each guess made so far and its feedback (black and white pegs)", "For each of the 4 positions, the digits it may still hold",
                   "Each digit from 1 to 6: in the code or not", "The number of turns used"],
    "minesweeper": ["The cursor cell", "Each revealed cell and the number it shows", "Each hidden cell next to a revealed number: mine or safe",
                    "The mine cells found so far", "The number of actions used"],
    "minigrid": ["Your current place (the hallway or a room, and its row) and the direction you face", "Each door you have seen: where it is, and whether it is open",
                 "Each left room (by its row): whether it may hold the key", "The place of the key, if you have seen it", "The number of actions used"],
    "frozenlake": ["Your current cell", "Each cell you have seen: frozen, hole or goal", "The cells that may still hold the goal", "The number of actions used"],
    "sokoban": ["Your current cell and the cell of the box", "The walls next to you and next to the box", "The cells you have checked for the target",
                "The cells that may still hold the target", "The number of actions used"],
    "tabletop-lamps": ["Each button pressed so far and the lamp it lit", "For each button, the lamps it may still light", "The lamps that are lit",
                       "The number of presses used"],
    "tabletop-cups": ["Each cup lifted so far and what was under it", "For each cup, whether it may still hide the named object", "The number of lifts used"],
    "tabletop-blocks": ["Each block pushed so far and how far it moved", "For each block, whether it may still be the slippery one", "The number of pushes used"],
    "roboquest": ["Each evidence action taken so far and what it showed", "The objects named in the task and what you know of each",
                  "For each possible answer, whether the evidence still allows it", "The number of evidence actions used"],
    "proworlds": ["Each window move so far and what the window showed", "For each answer number, whether the evidence still allows it",
                  "The number of turns used"],
}

# one short format example a task: the end of a reply after the thinking (8 bullets: BRACE's format gate gives full credit at 8)
EXAMPLES = {
    "mastermind": ["It is confirmed that my guess [1 2 3 4] got 1 black peg and 2 white pegs.", "It is confirmed that I have used 1 of 20 turns.",
                   "It is almost certain that three of the digits 1, 2, 3 and 4 are in the code.", "It is probable that 5 or 6 is in the code.",
                   "It is possible that position 1 holds 1, 5 or 6.", "It is possible that position 2 holds 2, 5 or 6.",
                   "It is unlikely that the code is 4 3 2 1.", "It is ruled out that the code is 1 2 3 4."],
    "minesweeper": ["It is confirmed that the cursor is at B2.", "It is confirmed that B2 is revealed and shows 1.", "It is confirmed that I have used 4 of 32 actions.",
                    "It is almost certain that A1 is revealed and shows 0.", "It is probable that one mine is next to B2.", "It is possible that C3 is a mine.",
                    "It is unlikely that A2 is a mine.", "It is ruled out that B1 is a mine."],
    "minigrid": ["It is confirmed that I am in the hallway and face north.", "It is confirmed that I have used 3 of 64 actions.",
                 "It is confirmed that a closed door is two cells to my left.", "It is almost certain that the left room in row 1 has an open door.",
                 "It is probable that the key is in a left room behind a closed door.", "It is possible that the left room in row 2 holds the key.",
                 "It is unlikely that the left room in row 3 holds the key.", "It is ruled out that the left room in row 1 holds the key."],
    "frozenlake": ["It is confirmed that I am at B1.", "It is confirmed that I have used 2 of 25 actions.", "It is confirmed that A1 is frozen.",
                   "It is almost certain that C1 is a hole.", "It is probable that the goal is in the lower half of the lake.", "It is possible that D4 holds the goal.",
                   "It is unlikely that A2 holds the goal.", "It is ruled out that B2 holds the goal."],
    "sokoban": ["It is confirmed that I am at C3.", "It is confirmed that the box is at C4.", "It is confirmed that I have used 2 of 15 actions.",
                "It is almost certain that a wall is at B3.", "It is probable that the target is not next to the start.", "It is possible that E5 holds the target.",
                "It is unlikely that D2 holds the target.", "It is ruled out that C2 holds the target."],
    "tabletop-lamps": ["It is confirmed that I pressed button A and lamp 2 lit.", "It is confirmed that lamps 1, 3 and 4 are dark.",
                       "It is confirmed that I have used 1 of 4 presses.", "It is almost certain that button A lights lamp 2.", "It is probable that button B does not light lamp 2.",
                       "It is possible that button B lights lamp 1, 3 or 4.", "It is unlikely that button C lights lamp 2.", "It is ruled out that button D lights lamp 2."],
    "tabletop-cups": ["It is confirmed that I lifted cup 1 and found a blue ball under it.", "It is confirmed that cups 2, 3 and 4 are still down.",
                      "It is confirmed that I have used 1 of 4 lifts.", "It is almost certain that cup 1 does not hide the red ball.", "It is probable that the red ball is under a cup that is still down.",
                      "It is possible that cup 2 hides the red ball.", "It is unlikely that the table holds two red balls.", "It is ruled out that cup 1 hides the red ball."],
    "tabletop-blocks": ["It is confirmed that I pushed block 1 and it moved 3 cm.", "It is confirmed that blocks 2 and 3 have not moved.",
                        "It is confirmed that I have used 1 of 3 pushes.", "It is almost certain that block 1 is on a normal base.", "It is probable that a slippery block moves farther than 3 cm.",
                        "It is possible that block 2 is the slippery one.", "It is unlikely that two blocks are slippery.", "It is ruled out that block 1 is the slippery one."],
    "roboquest": ["It is confirmed that WEIGH 1 VS 2 left the balance level.", "It is confirmed that I have used 2 of 6 evidence actions.",
                  "It is almost certain that parcels 1 and 2 have the same weight.", "It is probable that the odd parcel is parcel 3 or parcel 4.",
                  "It is possible that parcel 3 is the odd parcel.", "It is possible that parcel 4 is the odd parcel.",
                  "It is unlikely that more parcels stand in other parts of the kitchen.", "It is ruled out that parcel 1 is the odd parcel."],
    "proworlds": ["It is confirmed that the window moved up and shows a blue block.", "It is confirmed that I have used 3 of 12 turns.",
                  "It is almost certain that the top row holds the first motif.", "It is probable that the answer is 2 or 5.",
                  "It is possible that answer 2 is correct.", "It is possible that answer 5 is correct.",
                  "It is unlikely that answer 7 is correct.", "It is ruled out that answer 1 is correct."],
}
EXAMPLE_ACTION = {"mastermind": "ACTION: GUESS [1 5 6 2]", "minesweeper": "ACTION: MOVE RIGHT", "minigrid": "ACTION: TURN LEFT", "frozenlake": "ACTION: DOWN",
                  "sokoban": "ACTION: UP", "tabletop-lamps": "ACTION: PRESS B", "tabletop-cups": "ACTION: LIFT 2", "tabletop-blocks": "ACTION: PUSH 2",
                  "roboquest": "ACTION: WEIGH 3 VS 4", "proworlds": "ACTION: MOVE UP"}

ONE_LINE = " Each turn, reply with exactly one line:\n"              # vbppo-ac: the one-line protocol of AgentClinic (ac_env.system_text one_line)
TWO_LINES = re.compile(r"^(?P<head>.*?)Each turn, think, then reply with exactly two lines\.\nLine 1: (?P<line1>.*?)\nLine 2: (?P<line2>.*)$", re.S)


def kind(D, e):
    """The task's key in FIELDS: the domain's name, and the family for tabletop."""
    return f"tabletop-{e.fam}" if D.name == "tabletop" else D.name


def _domain_system(D, e):
    from plearn.tasks.domain import system_text
    return system_text(D, e)


def system(D, e):
    """The system text of the BRACE turn of a game (DomainEpisode): brace_system of the domain's two-line system text."""
    return brace_system(_domain_system(D, e), kind(D, e))


def _head_and_action(base, k):
    """(the task's first sentence(s), the task's action syntax) of a two-line system text; RoboQuest's system text has its own form
    (plearn/tasks/roboquest/roboquest.py SYSTEM: one line 'ACTION: ...' + the SUBMIT rule)."""
    m = TWO_LINES.match(base)
    if m: return m.group("head").rstrip(), m.group("line2").strip()
    if k == "roboquest":
        from plearn.tasks.roboquest.roboquest import SYSTEM
        first, rest = SYSTEM.split(" Each turn, reply with exactly one line:\n", 1)
        return first, rest.strip().replace("\n", ". ")
    if k == "agentclinic" and ONE_LINE in base:                       # vbppo-ac (pack-v176-v179): AgentClinic's one-line doctor rules, the same form
        first, rest = base.split(ONE_LINE, 1)                         # as RoboQuest above (first sentence(s) + the action lines)
        return first, rest.strip().replace("\n", ". ")
    raise ValueError(f"{k}: the system text has no two-line protocol")


def brace_system(base, k):
    """The system text of the BRACE turn: the task's own first sentence, BRACE's single-model instruction, the task's action
    syntax (its own 'Line 2' text, inside <action> </action>), BRACE's belief rules with the task's fields, one format example.
    base: the task's own system text of the two-line turn; k: the key of FIELDS."""
    head, line2 = _head_and_action(base, k)
    if free_prompt():                                                 # test only: the two-line prompt, the belief in free form
        return (head + " Each turn, think, then reply with exactly two parts.\n"
                + f"Part 1: your belief state, in free form, inside {OPEN_B} {CLOSE_B}.\n"
                + f"Part 2: the action, inside {OPEN_A} {CLOSE_A}: " + line2)
    nf = _has("VBPPO_NO_FIELDS", k)                                   # test-only checks: no task fields / no task example
    if not nf and k not in FIELDS: raise ValueError(f"vbppo: no MANDATORY COVERAGE fields for the task {k!r}: set VBPPO_NO_FIELDS=all (the test form)")
    if nf: rules = BRACE_RULES.replace(COVERAGE_BLOCK, "")
    else: rules = BRACE_RULES.format(coverage="\n".join(f"  - {f}" for f in FIELDS[k]))
    if nf or _has("VBPPO_NO_EXAMPLE", k): example = "\n".join([OPEN_B, "- ...", CLOSE_B, f"{OPEN_A}ACTION: ...{CLOSE_A}"])
    else: example = "\n".join([OPEN_B] + [f"- {b}" for b in EXAMPLES[k]] + [CLOSE_B, f"{OPEN_A}{EXAMPLE_ACTION[k]}{CLOSE_A}"])
    return (head + " Each turn, think first.\n\n" + SINGLE_MODEL + "\n\n"
            + "The action, inside <action> </action>: " + line2 + "\n\n"
            + rules + "\n\n"
            + "Format example (the end of a reply, after the thinking; your bullets state your own facts):\n" + example)


# VBPPO_NO_FIELDS=<keys of FIELDS, comma-separated, or "all"> (default empty = no change): for these tasks the system text has no MANDATORY
# COVERAGE list and no task format example (only the tags). A test-only check of how much the hand-written fields and example give;
# BRACE's own rules and TextWorld examples stay.
COVERAGE_BLOCK = "━━━ MANDATORY COVERAGE ━━━\nYou MUST cover each of these in at least one bullet:\n{coverage}\n\n"


# VBPPO_FREE=1 (default 0 = no change; test only: the prompt of the two-line turn, the belief in free form): the system text is the task's own two-line text with Line 1 (the
# 'Possible:' line) replaced by a free-form belief state inside the tags: no BRACE rules, no certainty scale, no examples, no fields.
# The tags stay: split_reply needs <belief_state> to carry the belief to the next turn. Wins over VBPPO_NO_FIELDS.
def free_prompt():
    import os
    v = os.environ.get("VBPPO_FREE", "0").strip()
    if v not in ("0", "1"): raise ValueError(f"VBPPO_FREE: 0 or 1, not {v!r}")
    return v == "1"


def _keys(var):
    import os
    keys = {x.strip() for x in os.environ.get(var, "").split(",") if x.strip()}
    if keys == {"all"}: return set(FIELDS)
    bad = keys - set(FIELDS)
    if bad: raise ValueError(f"{var}: unknown task keys {sorted(bad)}; known: {sorted(FIELDS)}")
    return keys


def no_fields(): return _keys("VBPPO_NO_FIELDS")


def _has(var, k):
    """vbppo-ac (pack-v176-v179; Head 900b56f8, 16 Dec 2026, USER 'You write it ... use vbppo name and its model setting, the same as the other
    benchmark test on vbppo'): VBPPO_NO_FIELDS / VBPPO_NO_EXAMPLE = 'all' covers EVERY task key, also the tasks with no FIELDS entry
    (agentclinic, codearc); a key list is checked against FIELDS as before."""
    import os
    if os.environ.get(var, "").strip() == "all": return True
    return k in _keys(var)


# VBPPO_NO_EXAMPLE=<keys of FIELDS, comma-separated, or "all"> (default empty = no change; test only): the task's format example
# becomes the tags only; the MANDATORY COVERAGE list stays. VBPPO_NO_FIELDS removes both. The results README test: VBPPO_NO_FIELDS=all
# (all 3 benchmarks; scripts/eval_*.sh TURN=vbppo set it when it is not set).
def no_example(): return _keys("VBPPO_NO_EXAMPLE")


# --------------------------------------------------------------------- the context of a turn (newest observation only)
def _last_action(ep):
    """The result of the last action, as text ('' at the first turn)."""
    if not ep.turns: return ""
    t = ep.turns[-1]; a = (t.get("action") or "").strip() or "(no action)"
    if t.get("kind") == "invalid": return f"Your last action: {a}. It is not an action the game can carry out; it used up the turn.\n"
    return f"Your last action: {a}.\n"


def _newest(D, e, ep):
    """(text before the pictures, [(label, picture)], text after) of the newest observation, per domain."""
    n = D.name
    if n == "mastermind":
        from plearn.tasks.mastermind.teacher import TURNS, code_str
        last = ""
        if ep.turns and ep.turns[-1].get("kind") == "look" and e.log:
            g, b, w = e.log[-1]; last = f"Submitted [{code_str(g)}]. Feedback: {b} black peg(s), {w} white peg(s).\n"
        elif not e.log: last = "Guesses so far: none yet.\n"
        return last + f"Turns used: {e.turns_used} of {TURNS}. Decide now.", [], ""
    tail = f"\nActions used: {e.t} of {{T}}. Decide now."
    if n == "minesweeper":
        from PIL import Image
        return "", [("The board now: ", Image.fromarray(e.pictures[-1]))], tail.format(T=2 * e.n * e.n)
    if n == "minigrid":
        k = len(e.pictures) - 1
        label = "The start view: " if k == 0 else f"After action {k} ({e.log[k - 1]}): "
        return "", [(label, e.pictures[-1])], tail.format(T=D.T)
    if n == "frozenlake":
        return "", [("The lake now: ", e.picture())], tail.format(T=D.T)
    if n == "sokoban":
        k = len(e.pictures) - 1
        label = "The room at the start: " if k == 0 else f"The room after action {k} ({e.log[k - 1]}): "
        return "", [(label, e.pictures[-1])], tail.format(T=D.T)
    if n == "tabletop":
        k = len(e.pictures) - 1; left, right = e.pictures[-1]
        label = "The start" if k == 0 else f"After action {k} ({e.log[k - 1]})"
        return "", [(f"{label}, from the left: ", left), (" from the right: ", right)], f"\nActions used: {e.t} of {e.budget}. Decide now."
    raise ValueError(f"no BRACE turn for the domain {n!r}")


def rules(D, e):
    """The task's rules (the domain's own text, as in its prompts)."""
    n = D.name; mod = sys.modules[type(D).__module__]
    if n == "mastermind": return mod.rules_text()
    if n == "minesweeper": return mod.rules_text(e.n, e.m)
    if n == "minigrid": return mod.rules_text(e.rows)
    if n == "frozenlake": return mod.rules_text()
    if n == "sokoban": return mod.rules_text(e.view, D.T)
    if n == "tabletop": return mod.rules_text(e)
    raise ValueError(f"no BRACE turn for the domain {n!r}")


CARRY_HEAD = "Your belief state after your last turn:\n"
CARRY_RULE_B = ("This belief state is your own earlier estimate, not evidence. Where the evidence shown here disagrees with it, the "
                "evidence decides: correct it.")


def carried_belief(note):
    """The model's own last belief state as the VB-PPO prompt carries it (in place of plearn/api/episode.py carried)."""
    return f"\n{CARRY_HEAD}{note}\n{CARRY_RULE_B}" if note else ""


def wrap(system_text, parts, images, k, note):
    """The VB-PPO turn of a task from its own two-line turn (messages(carry=True): the history prompt with the carried line): the
    BRACE system text, and the carried line (plearn/api/episode.py carried) replaced by the carried belief state."""
    from plearn.api.episode import carried
    old, new = carried(note), carried_belief(note)
    if old:
        if isinstance(parts, str):
            assert parts.count(old) == 1, "the carried line is not in the prompt once"; parts = parts.replace(old, new)
        else:
            hit = [i for i, p in enumerate(parts) if p.get("type") == "text" and old in p["text"]]
            assert len(hit) == 1 and parts[hit[0]]["text"].count(old) == 1, "the carried line is not in the prompt once"
            parts = [dict(p, text=p["text"].replace(old, new)) if i == hit[0] else p for i, p in enumerate(parts)]
    return brace_system(system_text, k), parts, images


def messages(ep):
    """(system text, user parts, pictures) of the BRACE turn of a game (DomainEpisode): the domain's own history prompt
    (ep._messages(carry=True)) through wrap. The caller holds no lock (ep._messages takes ep.lock)."""
    system_text, parts, images = ep._messages(True)
    with ep.lock: k = kind(ep.D, ep.e)
    return wrap(system_text, parts, images, k, ep.e.note or None)      # the same note as ep._messages carried


def messages_newest(ep):
    """BRACE's own context (agent.py:1084-1121; not used): (system text, user parts, pictures). The caller
    holds no lock; this takes ep.lock."""
    D, e = ep.D, ep.e
    with ep.lock:
        sys_text = system(D, e); head = rules(D, e)
        before, pics, after = _newest(D, e, ep)
    note = (e.note or "").strip()
    text = head + ("\n\nBelief state:\n" + note if note else "") + "\n\nCurrent observation:\n" + _last_action(ep) + before
    if not D.images or not pics: return sys_text, text + after, []
    parts, images = [{"type": "text", "text": text}], []
    for label, pic in pics:
        parts += [{"type": "text", "text": label}, {"type": "image"}]; images.append(pic)
    parts.append({"type": "text", "text": after})
    return sys_text, parts, images


# --------------------------------------------------------------------- the judge's texts
def _cells(names): return ", ".join(names) if names else "none"


def obs_facts(ep):
    """What the newest observation shows, as text: visible facts only (the module text). Holds ep.lock."""
    D, e = ep.D, ep.e
    with ep.lock: return _last_action(ep) + _obs_facts(D, e, ep)


def _obs_facts(D, e, ep):
    n = D.name
    if n == "mastermind":
        before, _, _ = _newest(D, e, ep); return before.replace(" Decide now.", "")
    if n == "minesweeper":
        import numpy as np
        from plearn.tasks.minesweeper.teacher import names, bit
        cx, cy = int(e.state.action_x), int(e.state.action_y); nb = np.array(e.state.neighbor_grid)
        shown = [f"{nm} shows {int(nb[i % e.n, i // e.n])}" for i, nm in zip([i for i in range(e.n * e.n) if e.revealed >> i & 1], names(e.n, e.revealed))]
        hidden = names(e.n, ((1 << e.n * e.n) - 1) & ~e.revealed)
        out = [f"The board is {e.n} x {e.n}. The cursor is at {chr(65 + cx)}{cy + 1}.", f"Revealed cells: {_cells(shown)}.", f"Hidden cells: {_cells(hidden)}."]
        if e.dead: out.append(f"A mine was revealed at {chr(65 + cx)}{cy + 1}: the game is over.")
        elif e.won: out.append("Every safe cell is revealed: the game is won.")
        return "\n".join(out + [f"Actions used: {e.t} of {2 * e.n * e.n}."])
    if n == "minigrid":
        return _minigrid_view(D, e)
    if n == "frozenlake":
        from plearn.tasks.frozenlake.teacher import SIZE, name
        flat = "".join(e.desc); what = {"S": "the start (frozen)", "F": "frozen", "H": "a hole", "G": "the goal"}
        seen = [f"{name(i)} {what[flat[i]]}" for i in range(SIZE * SIZE) if e.seen >> i & 1]
        fog = [name(i) for i in range(SIZE * SIZE) if not e.seen >> i & 1]
        out = [f"You are at {name(e.pos)}.", f"Seen cells: {_cells(seen)}.", f"Cells under fog: {_cells(fog)}."]
        if e.fell: out.append("You fell into a hole: the game is over.")
        if e.won: out.append("You reached the goal: the game is won.")
        return "\n".join(out + [f"Actions used: {e.t} of {D.T}."])
    if n == "sokoban":
        from plearn.tasks.sokoban.teacher import DIM, name
        walls = [name((r, c)) for r in range(DIM) for c in range(DIM) if not e.graph.floor[r, c]]
        out = [f"You are at {name(e.state[0])}. The box is at {name(e.state[1])}.", f"Walls: {_cells(walls)}."]
        out.append(f"The target is shown at {name(e.target)}." if e.target in e.seen_cells else "No target is shown.")
        if e.won: out.append("The box is on the target: the game is won.")
        return "\n".join(out + [f"Actions used: {e.t} of {D.T}."])
    if n == "tabletop":
        return _tabletop_view(e) + f"\nActions used: {e.t} of {e.budget}."
    raise ValueError(n)


DIRS = ("east", "south", "west", "north")


def _minigrid_view(D, e):
    """MiniGrid's own 7 x 7 view (gen_obs) as text: the objects in view by their place relative to the agent (the picture is
    the agent's own view, agent_pov: it shows no absolute place)."""
    from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT
    img = e.env.gen_obs()["image"]; V = img.shape[0]; ax, ay = V // 2, V - 1
    things, walls, floor = [], 0, 0
    for vx in range(V):
        for vy in range(V):
            obj = IDX_TO_OBJECT[int(img[vx, vy, 0])]
            if obj in ("unseen", "agent"): continue
            if obj == "wall": walls += 1; continue
            if obj in ("empty", "floor"): floor += 1; continue
            ahead, side = ay - vy, vx - ax
            where = (f"{ahead} ahead" if ahead else "level with you") + (f", {abs(side)} to the {'right' if side > 0 else 'left'}" if side else "")
            colour = IDX_TO_COLOR[int(img[vx, vy, 1])]
            state = {0: "open", 1: "closed", 2: "locked"}.get(int(img[vx, vy, 2]), "") if obj == "door" else ""
            things.append(f"a {state + ' ' if state else ''}{colour} {obj} ({where})")
    key = any("key" in t for t in things)
    return "\n".join([f"In view: {_cells(things)}.", f"Open floor cells in view: {floor}; wall cells in view: {walls}.",
                      "The key is in view." if key else "The key is not in view.", f"Actions used: {e.t} of {D.T}."])


def _tabletop_view(e):
    from plearn.tasks.tabletop.teacher import LETTERS, SHAPES
    if e.fam == "lamps":
        lit = sorted(i + 1 for i in e.lit)
        return f"There are {e.n} lamps and {e.n} buttons. Lamps lit: {_cells([str(i) for i in lit])}; the other lamps are dark."
    if e.fam == "cups":
        up = sorted(e.done_looks); out = []
        for k in up:
            u = e.under[k]; out.append(f"Cup {k + 1} is lifted: under it is " + (f"a {u[1]} {SHAPES[u[0]]}" if u else "nothing"))
        down = [str(k + 1) for k in range(e.n) if k not in e.done_looks]
        return f"There are {e.n} cups. " + ("; ".join(out) + ". " if out else "No cup is lifted. ") + f"Cups still down: {_cells(down)}."
    moved = [f"Block {k + 1} has moved {round(v * 100)} cm" for k, v in sorted(e.moved.items())]
    still = [str(k + 1) for k in range(e.n) if k not in e.moved]
    return f"There are {e.n} blocks. " + ("; ".join(moved) + ". " if moved else "No block has moved. ") + f"Blocks not moved: {_cells(still)}."


def raw_state_facts(ep):
    """The hidden true state from the engine (the module text). Holds ep.lock."""
    D, e = ep.D, ep.e
    with ep.lock: return _raw(D, e)


def _raw(D, e):
    n = D.name
    if n == "mastermind":
        from plearn.tasks.mastermind.teacher import TURNS, code_str
        g = "; ".join(f"[{code_str(x)}] {b} black {w} white" for x, b, w in e.log) or "none"
        return f"The secret code is {code_str(e.code)}. Guesses so far: {g}. Turns used: {e.turns_used} of {TURNS}."
    if n == "minesweeper":
        from plearn.tasks.minesweeper.teacher import names
        st = "lost (a mine was revealed)" if e.dead else "won" if e.won else "in play"
        return (f"The board is {e.n} x {e.n} with {e.m} mines. The mines are at {_cells(names(e.n, e.truth))}. The cursor is at "
                f"{chr(65 + int(e.state.action_x))}{int(e.state.action_y) + 1}. Revealed cells: {_cells(names(e.n, e.revealed))}. The game is {st}. "
                f"Actions used: {e.t} of {2 * e.n * e.n}.")
    if n == "minigrid":
        env = e.env; rs = env.room_size - 1
        def place(x, y):
            col, row = min(x // rs, 2), min(y // rs, e.rows - 1) + 1
            return ["the left room", "the hallway", "the right room"][col] + f" of row {row}" + f" (cell {x}, {y})"
        doors = []
        for x in range(env.width):
            for y in range(env.height):
                c = env.grid.get(x, y)
                if c is not None and c.type == "door":
                    doors.append(f"a {c.color} door at cell {x}, {y} ({'locked' if c.is_locked else 'open' if c.is_open else 'closed'})")
        _, kx, ky = e.truth
        return (f"The key is in the left room of row {e.truth[0] + 1} (cell {kx}, {ky}). You are in {place(*e.pos)}, facing "
                f"{DIRS[e.dir]}. Doors: {'; '.join(doors)}. Actions used: {e.t} of {D.T}.")
    if n == "frozenlake":
        from plearn.tasks.frozenlake.teacher import SIZE, name
        holes = [name(i) for i in range(SIZE * SIZE) if e.holes >> i & 1]
        return (f"The goal is at {name(e.goal)}. The holes are at {_cells(holes)}. The start is at {name(e.start)}. You are at {name(e.pos)}. "
                f"Actions used: {e.t} of {D.T}.")
    if n == "sokoban":
        from plearn.tasks.sokoban.teacher import name
        return (f"The target is at {name(e.target)}. The box is at {name(e.state[1])}. You are at {name(e.state[0])}. "
                f"Actions used: {e.t} of {D.T}.")
    if n == "tabletop":
        from plearn.tasks.tabletop.teacher import LETTERS, SHAPES
        if e.fam == "lamps":
            m = "; ".join(f"button {LETTERS[i]} lights lamp {e.truth[i] + 1}" for i in range(e.n))
            pressed = [LETTERS[i] for i in sorted(e.done_looks)]
            return f"The mapping: {m}. Buttons pressed: {_cells(pressed)}. Presses used: {e.t} of {e.budget}."
        if e.fam == "cups":
            shape, colour = e.target
            under = "; ".join(f"cup {k + 1} hides " + (f"a {u[1]} {SHAPES[u[0]]}" if u else "nothing") for k, u in sorted(e.under.items()))
            under = under[:1].upper() + under[1:]
            return (f"The {colour} {SHAPES[shape]} is under cup {e.truth + 1}. {under}. Cups lifted: "
                    f"{_cells([str(k + 1) for k in sorted(e.done_looks)])}. Lifts used: {e.t} of {e.budget}.")
        return (f"Block {e.truth + 1} is the slippery one. Blocks pushed: {_cells([str(k + 1) for k in sorted(e.done_looks)])}. "
                f"Pushes used: {e.t} of {e.budget}.")
    raise ValueError(n)


# --------------------------------------------------------------------- reading a reply
def split_reply(text):
    """(belief text, action line, facts) of the text after the thinking: the belief = the content of the first
    <belief_state> ... </belief_state> (BRACE agent.py: re.search); the action = the first line of the first <action> ... </action>,
    'ACTION: ' added when missing; with no action tag, the first line after the belief that starts with ACTION:, else ''.
    facts: belief_tag, action_tag (both tags present and closed)."""
    m = re.search(r"<belief_state>(.*?)</belief_state>", text, re.S | re.I)
    belief = m.group(1).strip() if m else ""
    rest = text[m.end():] if m else text
    a = re.search(r"<action>(.*?)</action>", rest, re.S | re.I)
    if a:
        act = (a.group(1).strip().split("\n") or [""])[0].strip()
    else:
        act = next((l.strip() for l in rest.splitlines() if l.strip().upper().startswith("ACTION:")), "")
    if act and not act.upper().startswith("ACTION:"): act = "ACTION: " + act
    return belief, act, {"belief_tag": bool(m), "action_tag": bool(a)}


# --------------------------------------------------------------------- BRACE's rule terms (belief_state_lm_trainer.py:363-481)
_CERTAINTY_KEYWORDS_ORDERED = ["almost certain", "ruled out", "confirmed", "certain", "probable", "possible", "unlikely", "doubtful"]
_CERTAINTY_CANONICAL = {"almost certain": "almost_certain", "ruled out": "ruled_out", "confirmed": "certain", "certain": "certain",
                        "probable": "probable", "possible": "possible", "unlikely": "unlikely", "doubtful": "doubtful"}
_CANONICAL_VALUES = frozenset(_CERTAINTY_CANONICAL.values())
MIN_BULLETS, MAX_BULLETS = 8, 20


def _bullets(belief):
    return [l.strip() for l in belief.splitlines() if l.strip().startswith("-")]


def _label(b):
    low = b.lower()
    return next((_CERTAINTY_CANONICAL[k] for k in _CERTAINTY_KEYWORDS_ORDERED if k in low), None)


def format_compliance(belief):
    """BRACE compute_format_compliance_score: count_ratio x certainty_ratio x dedup_ratio x length_penalty, in [0, 1]."""
    if not belief.strip(): return 0.0
    bs = _bullets(belief)
    if not bs: return 0.0
    labels = [l for l in map(_label, bs) if l is not None]
    return (min(1.0, len(bs) / MIN_BULLETS) * (len(labels) / len(bs)) * (len({b.lower() for b in bs}) / len(bs))
            * (1.0 if len(bs) <= MAX_BULLETS else MAX_BULLETS / len(bs)))


def diversity(belief):
    """BRACE compute_diversity_reward: the entropy of the certainty labels, over log(min(labelled bullets, 7)), in [0, 1]."""
    import math
    from collections import Counter
    c = Counter(l for l in map(_label, _bullets(belief)) if l is not None)
    if not c: return 0.0
    total = sum(c.values()); ent = -sum(v / total * math.log(v / total) for v in c.values())
    k = min(total, len(_CANONICAL_VALUES))
    return min(1.0, ent / (math.log(k) if k > 1 else 1.0))
