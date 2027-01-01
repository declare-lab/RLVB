"""Parse the action separately from the model's belief and reason, with no execution."""
import re,json,hashlib
METHODS=('base','belief','rlvb')
ROLE="You are a phone agent gathering evidence before you act."
BELIEF="Line 1 starts with 'Possible:' and states what is still possible."
CARRY_MARK="Your belief line after your last turn: "
CARRY_RULE=("This line is your own earlier estimate, not evidence. Where the evidence shown here disagrees with it, the evidence "
            "decides: correct the line.")
def digest(data):return hashlib.sha256(data).hexdigest()
def fingerprint(o):return digest(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def unique(pairs):
    d={}
    for k,v in pairs:
        if k in d:raise ValueError('duplicate_key')
        d[k]=v
    return d
def finite(k):raise ValueError('non_finite')
def parse(text):
    if type(text)!=str or len(text)>40000:raise ValueError('reply_length')
    header=r'(?im)^[ \t]*(?:\*\*)?(Possible|Belief|Reason|Action)(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*'
    parts=list(re.finditer(header,text))
    names=[q[1].lower() for q in parts]
    if names.count('action')>1:raise ValueError('multiple_actions')
    if names.count('possible')+names.count('belief')>1:raise ValueError('multiple_beliefs')
    belief=''
    for k,m in enumerate(parts):
        if names[k] in ('possible','belief'):
            belief=text[m.end():].split('\n',1)[0].strip()
    if 'action' in names:
        a=parts[names.index('action')]
        if names[-1]!='action':raise ValueError('trailing_field')
        if re.search(r'(?m)^[ \t]*\{',text[:a.start()]):raise ValueError('multiple_candidates')
        body=text[a.end():].strip()
        # Use the first complete JSON on the labelled action line even when
        # the model appends a fenced list (e.g. a copy of the UI or history).
        # Never read action-like text from the belief or a second action line.
        line,sep,tail=body.partition('\n')
        if sep and line.strip().startswith('{') and tail.lstrip().startswith((chr(96)*3,'[')):
            candidate=json.JSONDecoder(object_pairs_hook=unique,parse_constant=finite).raw_decode
            try:first,end=candidate(line)
            except (ValueError,OverflowError,RecursionError):pass
            else:
                if type(first)==dict and not line[end:].strip():
                    body=line.strip()
    else:
        # A bare literal is valid on its own line. Never take JSON out of a belief.
        body=text.strip()
        if names:
            first=body.splitlines()
            while first and re.match(header,first[0]):
                first.pop(0)
            body='\n'.join(first).strip()
    fenced=re.fullmatch(r'\x60{3}(?:json)?\s*(.*?)\s*\x60{3}',body,flags=re.S|re.I)
    if fenced:body=fenced[1]
    elif body.startswith(chr(96)) and body.endswith(chr(96)):body=body[1:-1].strip()
    try:
        value=json.loads(body,object_pairs_hook=unique,parse_constant=finite)
        json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
    except (ValueError,RecursionError,OverflowError):raise ValueError('invalid_json') from None
    if type(value)!=dict:raise ValueError('expected_object')
    return belief,value
SCHEMA={'click':'index','long_press':'index','input_text':'index text','keyboard_enter':'',
        'navigate_home':'','navigate_back':'','scroll':'direction','open_app':'app_name',
        'wait':'','status':'goal_status','answer':'text'}
def decode(reply,n):
    b,a=parse(reply)
    kind=a.get('action_type')
    if type(kind)!=str or kind not in SCHEMA:raise ValueError('action_type')
    fields={'action_type',*SCHEMA[kind].split()}
    if kind=='scroll' and 'index' in a:
        if a['index'] is None:del a['index']
        else:fields.add('index')
    if set(a)!=fields:raise ValueError('fields')
    if 'index' in a:
        i=a['index']
        if type(i)==str and re.fullmatch('[0-9]{1,6}',i):a['index']=i=int(i)
        if type(i)!=int or not 0<=i<n:raise ValueError('index')
    for k in fields-{'index'}:
        if type(a[k])!=str or '\x00' in a[k]:raise ValueError('type')
    if kind=='status' and a['goal_status'] not in ('complete','infeasible'):raise ValueError('status')
    if kind=='scroll' and a['direction'] not in ('up','down','right','left'):raise ValueError('direction')
    return b,a
def parsed(reply,n):
    try:
        b,a=decode(reply,n)
        return dict(action=a,belief=b,invalid=None)
    except ValueError as ex:return dict(action=None,belief='',invalid=str(ex))

ACTION=('ACTION: <one JSON phone action named in the task>  or  ACTION: {"action_type":"status","goal_status":"complete"}\n'
        'Status ends the task. Every action costs time, so finish as soon as the evidence shows the task is complete, '
        'and not before.')
def system(method):
    assert method in METHODS
    if method=='base':return f"{ROLE} Each turn, reply with exactly one line:\n{ACTION}"
    return f"{ROLE} Each turn, reply with exactly two lines.\n{BELIEF}\nLine 2: {ACTION}"
def carried(note):
    return f"\n{CARRY_MARK}{note}\n{CARRY_RULE}" if note else ""
GUIDE="""The images show the current Android screen and the same screen with indexed controls. Use only the phone UI. A prior screen's indices do not apply to the current screen.
Actions:
{"action_type":"click","index":0} taps the current element at index 0. Use long_press to hold it.
{"action_type":"input_text","index":0,"text":"example"} types in an editable field. {"action_type":"keyboard_enter"} presses Enter.
{"action_type":"scroll","direction":"down"} scrolls down, up, left or right. An optional index restricts the scroll to a control.
{"action_type":"open_app","app_name":"Desk"} reopens Desk. Use an installed app's name to open it.
{"action_type":"navigate_home"} goes to Android Home. {"action_type":"navigate_back"} goes back. {"action_type":"wait"} waits.
{"action_type":"answer","text":"example"} answers a question. When an answer is requested, send it before completing.
{"action_type":"status","goal_status":"complete"} finishes. Use infeasible only if the task cannot be done."""
def prompt(goal,history,ui,method,last,budget):
    assert method in METHODS and len(history)<budget
    note=last.get('belief','') if last and method!='base' else ''
    prior=('\nEvidence so far:\n'+'\n'.join(history)) if history else '\nEvidence so far: none yet'
    carry=carried('Possible: '+note) if note else ''
    return (f'Task: {goal}\n'+GUIDE+prior+'\nCurrent screen:\n'+ui+carry+
        f'\nActions used: {len(history)} of {budget}. Decide now.')
def remembered(i,view,action):
    # The record is captured from this visible screen, never from an unopened file.
    data=view['visible']
    act=json.dumps(action['action'],separators=(',',':'),ensure_ascii=False) if action['action'] else '(invalid)'
    error=' Rejected. Use one valid action with current fields and indices.' if action['invalid'] else ''
    return f'[{i}] Saw: {data}\nAction: {act}.{error}'
