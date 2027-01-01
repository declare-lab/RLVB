"""The episode contract and the agent's turn.

An environment class (a task's 'env') implements:

    @classmethod specs(split, n, seed, **env_args)    the first n episode specs of a split (JSON values, the env's own order)
    __init__(spec, **env_args)                         one episode
    done                                               True once the episode has ended
    messages(carry)                                    (system text, user parts, pictures) of the next turn: the parts are a
                                                       string, or a list of {"type": "text", "text": ...} and {"type": "image"};
                                                       carry: show the agent's belief line of its last turn
    step(belief, action, record)                       apply the agent's two lines; record: the turn's facts to keep
    row()                                              the episode's result: 'correct' and the task's metric fields
    close()                                            free the episode's processes

The agent's turn (RLVB (EM)'s turn format, the same in training and evaluation): its reasoning (stopped at
</think>, at most max_think tokens; a cut reasoning gets the closing </think>), then the belief line, then the action line,
each the first line of its own completion. The one-line turn (one_line, the action-only test of a model, for example
the base model's "Base" row): the reasoning, then the action line alone (action_line of one completion); the belief line is empty.
"""
from __future__ import annotations
import os
import re

CLOSE, TERM = "\n</think>\n\n", "\n"                                 # the trainer's turn protocol (plearn/method/trainer.py)
CARRY_MARK = "Your belief line after your last turn: "         # the carried line's prefix (the analysis scripts read the line after it)
CARRY_RULE = ("This line is your own earlier estimate, not evidence. Where the evidence shown here disagrees with it, the evidence "
              "decides: correct the line.")


def carried(note):
    """The agent's own belief line of its last turn, as every prompt of the agent's turn format carries it, in training and in
    the evaluations: the line, then the rule that the evidence overrules it (beliefs can be updated and must be
    subject to correction; observed evidence has greater authority than the beliefs the model wrote before). '' with no line."""
    return f"\n{CARRY_MARK}{note}\n{CARRY_RULE}" if note else ""


def first_line(t): return t.strip().split("\n")[0].strip()


def ordered(belief, action):
    """The two lines as the trainer reads them: an ACTION line first and a non-ACTION line second are swapped."""
    return (action, belief) if belief.upper().startswith("ACTION:") and not action.upper().startswith("ACTION:") else (belief, action)


def action_line(reply):
    """The action of a one-line reply: its first line that starts with ACTION:, else its first line."""
    for x in reply.splitlines():
        if x.strip().upper().startswith("ACTION:"): return x.strip()
    return first_line(reply)


def shell_line(reply):
    """action_line for a shell task (tbench): its first line that starts with ACTION:, else its first line. A line that is only a label
    ('Action:', 'The action:') is not an action: when the next line is the action ('ACTION: RUN', or RUN / SUBMIT alone),
    that line is read; with anything else after the label the turn stays invalid, as before."""
    L = [x.strip() for x in reply.splitlines() if x.strip()]
    for i, x in enumerate(L):
        if x.strip("*_`# ").upper() in ("ACTION:", "ACTION", "THE ACTION:"):
            n = L[i + 1] if i + 1 < len(L) else ""
            if n.upper().startswith("ACTION:") and n[len("ACTION:"):].strip(): return n
            if n.upper() in ("RUN", "SUBMIT"): return "ACTION: " + n.upper()
        if x.upper().startswith("ACTION:"): return x
    return first_line(reply)


def read_verb(action, verbs):
    """The verb of an action line when it is one of verbs; 'RUN:' or 'SUBMIT.' count as the verb. Else None."""
    t = (action or "").strip(); t = t[len("ACTION:"):].strip() if t.upper().startswith("ACTION:") else t
    w = t.split(None, 1)[0].upper().rstrip(":.,;") if t else ""
    return w if w in tuple(verbs) else None


SHELL_FENCE = ("```BASH", "```SH", "```SHELL", "```")


def clear_action(action, reply, run="RUN"):
    """The two-line turn of a task with one block action (tbench's RUN): an action line that is not valid, in a reply
    that is clear all the same. Returns the action line and how it was read, or (action, None): a valid action line never changes.
    'verb': 'ACTION: RUN:' is RUN. 'next line': an 'Action: ...' line that names no action, then the action line. 'block': the
    reply is a shell block, or an 'Action: ...' line and then the block, with no RUN: only RUN takes a block. A sentence and then a
    block stays invalid, and so does an empty block."""
    if (action or "").strip().upper() in ("ACTION: RUN", "ACTION: SUBMIT", "RUN", "SUBMIT"): return action, None
    v = read_verb(action, (run, "SUBMIT")); t = (action or "").strip(); t = t[len("ACTION:"):].strip() if t.upper().startswith("ACTION:") else t
    if v: return (action, None) if t.split(None, 1)[0].upper() == v else ("ACTION: " + v, "verb")
    L = [x.strip() for x in (reply or "").splitlines() if x.strip()]
    if L and L[0].strip("*_`# ").upper().startswith(("ACTION:", "THE ACTION:")): L = L[1:]
    if not L: return action, None
    if L[0].upper().startswith("ACTION:") and read_verb(L[0], (run, "SUBMIT")): return "ACTION: " + read_verb(L[0], (run, "SUBMIT")), "next line"
    if L[0].upper() in SHELL_FENCE and len(L) > 1 and not L[1].startswith("```"): return "ACTION: " + run, "block"
    return action, None


def shell_action(reply, belief=None):
    """The one reading rule of a shell task's action reply (tbench: only RUN takes a block), for every method:
    shell_line, then clear_action. belief: the two-line turn's belief line, None in the one-line
    turn; the belief line is the only difference. Returns (belief line, action line, record): action_reply is the raw reply, action_read
    says how it was read: 'line' (a valid action line), 'verb', 'next line', 'block' (clear_action), or 'invalid' (no action);
    action_swapped: the action stood in the belief line's place."""
    a, b, rec = shell_line(reply), belief or "", {"action_reply": reply}
    if belief is not None:
        b, a = ordered(b, a)
        if b != belief: rec["action_swapped"] = True
    a, how = clear_action(a, reply)
    if how and (b.startswith("```") or b.strip("*_`# ").upper().startswith(("ACTION:", "THE ACTION:"))): b = ""   # not a belief line
    rec["action_read"] = how or ("line" if read_verb(a, ("RUN", "SUBMIT")) else "invalid")
    return b, a, rec


TOOL_CALL = re.compile(r"<tool_call>|</?function\b|</?parameter\b|</?invoke\b", re.I)
TOOL_SUBMIT = re.compile(r"<function[=>\s]*[\"']?SUBMIT\b|<parameter[^>]*>\s*(?:ACTION:\s*)?SUBMIT\s*(?:<|$)", re.I)
TOOL_RUN = re.compile(r"\bRUN\b|```|<parameter=[\"']?(?:command|cmd|code|bash|script)\b|\"(?:command|cmd|code)\"\s*:", re.I)
TEXT_BLOCK = re.compile(r"^[ \t]*```(?:bash|sh|shell|console)?[ \t]*\n\s*(?!```)\S", re.I | re.M)


def tolerant_action(action, reply):
    """The tolerant reading of the ONE-LINE turn (Base), only for a
    reply that shell_action reads as invalid. The shell is the only tool, so a reply that calls a command in another form than the
    line 'ACTION: RUN' is a RUN: 'tool call' (the model's own tool-call form, whole, broken or empty) or 'text block' (sentences, then
    a shell block, also one cut at max_action). A tool call that names SUBMIT and no command is SUBMIT ('tool submit'). Text alone and
    an empty reply stay invalid. As after every 'ACTION: RUN' line, the command itself is then written in code_block."""
    r = reply or ""
    if TOOL_CALL.search(r):
        if TOOL_SUBMIT.search(r) and not TOOL_RUN.search(r): return "ACTION: SUBMIT", "tool submit"
        return "ACTION: RUN", "tool call"
    if TEXT_BLOCK.search(r): return "ACTION: RUN", "text block"
    return action, None


FORCED_READ = {"action_reply": None, "action_read": "forced"}         # the last turn: SUBMIT is set by the harness, no reply is sampled


def thought_rec(z):
    """The turn record of a thought: its length and whether the cap cut it. PL_SAVE_THOUGHTS=1 (to check the thinking
    content, for example for repeated sentences): also the thought text itself (key "thought"), for a thought sample; off by default (the rows
    stay small)."""
    rec = {"thought_chars": len(z["text"]), "thought_cut": z["finish"] != "stop"}
    if os.environ.get("PL_SAVE_THOUGHTS") == "1": rec["thought"] = z["text"]
    return rec


CODE_ACTIONS, FENCE = ("SUBMIT", "CHECK"), "```"                    # a task with max_code: these actions take a code block
# A task's generation_kwargs may name its own: code_actions (the verbs that take a block, default CODE_ACTIONS) and code_lang (the
# block's language, default python); tbench: RUN and a bash block, its SUBMIT takes none.


def code_verb(action, verbs=CODE_ACTIONS):
    """The action line's verb when it is one of verbs (default CODE_ACTIONS: SUBMIT, CHECK), else None."""
    t = (action or "").strip(); t = t[len("ACTION:"):].strip() if t.upper().startswith("ACTION:") else t
    w = t.split(None, 1)[0].upper() if t else ""
    return w if w in tuple(verbs) else None


def code_block(srv, pre, verb, g, use_adapter=True, priority=0):
    """The code of an action that takes a block (a task whose generation_kwargs set max_code: codearc_write's SUBMIT and CHECK): the action line is 'ACTION: <verb>', a ```<code_lang> line follows (python unless the task sets code_lang),
    and the model writes the code to the closing ``` (at most max_code tokens, at line_temperature). Returns (the action: the
    line and the block, the record's fields)."""
    head = f"ACTION: {verb}\n{FENCE}{g.get('code_lang') or 'python'}\n"
    c = srv.complete([pre + head], n=1, max_tokens=g["max_code"], temperature=g["line_temperature"], top_p=1.0, top_k=-1,
                     stop=[FENCE], use_adapter=use_adapter, priority=priority)[0][0]
    return head + c["text"].rstrip("\n") + f"\n{FENCE}", {"code_cut": c["finish"] != "stop", "code_chars": len(c["text"])}


def turn(srv, prompt, g, use_adapter=True, priority=0, one_line=False, vbppo=False, force_submit=False):
    """One turn of the agent at a tagged prompt: (reasoning, belief line, action line, record). one_line: the one-line turn
    (the module text), with an empty belief line. vbppo: the turn of the PPO (belief + action) baseline (vbppo_turn), the belief
    state in place of the line. A task with max_code (generation_kwargs): after an action line SUBMIT or CHECK the model writes
    its code (code_block), and the action is the line and the block; force_submit (the task's last turn, ep.force_submit): the
    action line is SUBMIT, not sampled."""
    z = srv.complete([prompt], n=1, max_tokens=g["max_think"], temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"],
                     stop=["</think>"], use_adapter=use_adapter, priority=priority)[0][0]
    pre = prompt + z["text"] + CLOSE
    if vbppo:
        zt, b, a, rec = vbppo_turn(srv, pre, z, g, use_adapter, priority)
        if g.get("max_code"):                                        # a task with code blocks (codearc_write): the action is the
            from plearn.tasks import vbppo as VB                     # first line of <action>; SUBMIT on the last turn; a block action gets its block
            verbs = tuple(v.upper() for v in (g.get("code_actions") or CODE_ACTIONS))   # sampled after the belief state and the open <action> tag
            if force_submit: a = "ACTION: SUBMIT"
            if code_verb(a, verbs):
                a, cr = code_block(srv, pre + VB.OPEN_B + "\n" + b + "\n" + VB.CLOSE_B + "\n" + VB.OPEN_A, code_verb(a, verbs), g,
                                   use_adapter, priority); rec.update(cr)
        return zt, b, a, rec
    code, rec = bool(g.get("max_code")), thought_rec(z)
    verbs = tuple(v.upper() for v in (g.get("code_actions") or CODE_ACTIONS))
    if one_line:
        if code and force_submit:
            a = "ACTION: SUBMIT"
            if verbs == ("RUN",): rec.update(FORCED_READ)
        else:
            r = srv.complete([pre], n=1, max_tokens=g["max_action"], temperature=g["line_temperature"], top_p=1.0,
                             top_k=-1, use_adapter=use_adapter, priority=priority)[0][0]["text"]
            if code and verbs == ("RUN",):                        # tbench: the same rule as the two-line turn, then the tolerant one
                _, a, rd = shell_action(r)
                if rd["action_read"] == "invalid":
                    a, how = tolerant_action(a, r)
                    if how: rd["action_read"] = how
                rec.update(rd)
            else: a = action_line(r)
        if code and code_verb(a, verbs):
            a, cr = code_block(srv, pre, code_verb(a, verbs), g, use_adapter, priority); rec.update(cr)
        return z["text"], "", a, rec
    b = first_line(srv.complete([pre], n=1, max_tokens=g["max_belief"], temperature=g["line_temperature"], top_p=1.0, top_k=-1,
                                use_adapter=use_adapter, priority=priority)[0][0]["text"])
    if code and force_submit:
        a = "ACTION: SUBMIT"
        if b.upper().startswith("ACTION:"): b = ""                    # the line slot held an action: no belief line this turn
        if verbs == ("RUN",): rec.update(FORCED_READ)
    elif g.get("action_search"):                                     # tbench: the two-line turn reads its reply as the one-line turn does
        r = srv.complete([pre + b + TERM], n=1, max_tokens=g["max_action"], temperature=g["line_temperature"], top_p=1.0,
                         top_k=-1, use_adapter=use_adapter, priority=priority)[0][0]["text"]
        if code and verbs == ("RUN",): b, a, rd = shell_action(r, b); rec.update(rd)   # tbench: the same rule as the one-line turn
        else:
            if os.environ.get("PL_SAVE_THOUGHTS") == "1": rec["action_reply"] = r   # the full reply, to check what the parser read
            b, a = ordered(b, action_line(r))
    else:
        a = first_line(srv.complete([pre + b + TERM], n=1, max_tokens=g["max_action"], temperature=g["line_temperature"], top_p=1.0,
                                    top_k=-1, use_adapter=use_adapter, priority=priority)[0][0]["text"])
        b, a = ordered(b, a)
    if code and code_verb(a, verbs):
        a, cr = code_block(srv, pre + (b + TERM if b else ""), code_verb(a, verbs), g, use_adapter, priority); rec.update(cr)
    return z["text"], b, a, rec


def vbppo_turn(srv, pre, z, g, use_adapter=True, priority=0):
    """The turn of the PPO (belief + action) baseline after the thought: ONE completion to the model's end, at most
    plearn/tasks/vbppo.py BELIEF_TOKENS + ACTION_TOKENS tokens, at line_temperature, top-p 1, top-k -1, read by plearn/tasks/vbppo.py
    split_reply. The training loop samples the same text in two requests with the same sampler
    (the belief to its closing tag, then the action), only to know the belief's tokens; the text differs only when a belief passes
    BELIEF_TOKENS or an action passes ACTION_TOKENS. Returns (reasoning, belief text, action line, record)."""
    from plearn.tasks import vbppo as VB
    c = srv.complete([pre], n=1, max_tokens=VB.BELIEF_TOKENS + VB.ACTION_TOKENS, temperature=g["line_temperature"], top_p=1.0, top_k=-1,
                     use_adapter=use_adapter, priority=priority)[0][0]
    belief, action, fx = VB.split_reply(c["text"])
    return z["text"], belief, action, {**thought_rec(z), "reply_cut": c["finish"] != "stop", **fx}


def submit_turn(srv, prompt, g, belief, use_adapter=True, priority=0):
    """The turn for the SUBMIT alone, with no new thought (RoboQuest final_submit=prefill: the SUBMIT needs no
    new thinking, it only follows the last turn): the thought is empty, the belief line is the agent's own last one (as
    carried), and the action line is started as 'ACTION: SUBMIT'; the model writes only the answer after it. Returns the same
    four values as turn()."""
    b = first_line(belief) if belief else ""
    head = "ACTION: SUBMIT"
    txt = srv.complete([prompt + CLOSE + (b + TERM if b else "") + head], n=1, max_tokens=g["max_action"], temperature=g["line_temperature"],
                       top_p=1.0, top_k=-1, use_adapter=use_adapter, priority=priority)[0][0]["text"]
    rest = txt.strip("\n").split("\n")[0].strip() if txt.strip() else ""
    return "", b, (head + " " + rest).strip(), {"thought_chars": 0, "thought_cut": False, "submit_prefill": True}

