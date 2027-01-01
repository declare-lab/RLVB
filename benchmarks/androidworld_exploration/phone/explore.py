"""Observable job records and a private, method-independent answer key.

The APK receives only the page graph. It displays one page at a time. The
agent sees the screen and GUI labels. No action, including a guess or a
shortcut, is blocked. No evidence visit earns or withholds a point.
"""
import hashlib, json, random, itertools
if __package__:
    from .groups import FAMILY,FAMILIES
else:
    from groups import FAMILY,FAMILIES

LAYOUT = "androidworld-exploration-v2"
VERSION = "androidworld-exploration-v2-clarified"
PACKAGE = "org.rlvb.desk"
APK = "8b55e76b0973b2c9575e5ac15f70cf171c45d2b69ad712f24b5252b1c1a51b92"
NAMES="Priya Mateo Nora Felix Zoe Arjun Maya Diego Chloe Oliver Hana Pavel Elias Iris Ruby Theo Uma Amir Sofia Marc".split()
PROJECTS="Oak Haven River Fox Alder North Cedar Grove Summit Birch Delta Elm Pine Lotus Summit Ridge Park Brook Lake Reed Orchard Bay Fern Globe Gate Park Forest Rise Star Cloud Bridge Moss Sand Wind Valley Hill Maple Coast Glen Mill".split()
PROJECTS=sorted(set(PROJECTS))
EXTRA=30
MINIMUM=50
def dig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def goal(project):
    return (f"Find today’s assignment for project {project} in Desk, then do the work it requests on this phone. "
            "The assignment is written inside a document in Desk’s own Files section. "
            "Reading an order card only tells you where to find the document. The job is complete when you have performed the document’s request.\n"
            "Desk records:\n"
            "• Shift schedule lists the regular coordinator, the cover and today’s swap reference. "
            "A decision of Accepted in Swap requests puts the cover on duty. Otherwise the regular coordinator is on duty.\n"
            "• Messages contains the coordinators’ orders. Only the on-duty coordinator’s message applies. "
            "Only an Approved entry in the Change register replaces the original order with the proposed one.\n"
            "• Work orders gives the folder and revision. Desk home takes you back to Desk’s sections, including Files. "
            "Use only the assigned revision. If the document asks a question, answer it.")
def budget(db,k):
    # Identical visible deadline within each matched set. The timer must not identify the order.
    return max(MINIMUM,EXTRA+max(db[name]['budget'] for name in FAMILIES[FAMILY[k]]))
def params(seed,k):
    assert type(seed)==int and 0<=seed<5
    group=FAMILY[k]
    r=random.Random(int(dig([LAYOUT,seed,group]),16))
    files=list(FAMILIES[group])
    r.shuffle(files)
    i=files.index(k)
    owner,swap=divmod(i,2)
    people=r.sample(NAMES,2)
    projects=list(PROJECTS)
    random.Random(int(dig([LAYOUT,seed,'projects']),16)).shuffle(projects)
    project=projects[sorted(FAMILIES).index(group)]
    refs=['W'+str(n) for n in r.sample(range(100,1000),4)]
    forms=['C'+str(n) for n in r.sample(range(100,1000),2)]
    state=[r.randrange(2),r.randrange(2)]
    state[owner]=swap
    fallback=[r.choice(('Pending','Declined')) for _ in range(2)]
    status=['Approved' if ok else status for ok,status in zip(state,fallback)]
    normal=r.randrange(2)
    shifts=['S'+str(n) for n in r.sample(range(100,1000),2)]
    tomorrow=r.choice(('Accepted','Pending','Declined'))
    declined=r.choice(('Pending','Declined'))
    cabinets=r.sample(['Harbor','Orchid','Vista','Breeze','Quartz','Ash','Clover','Frost'],2)
    revisions=['R'+str(n) for n in r.sample(range(10,99),2)]
    pair=list(itertools.product(cabinets,revisions))
    r.shuffle(pair)
    return dict(shifts=shifts,swap_menu=r.sample(shifts,2),tomorrow=tomorrow,rota_order=r.sample([0,1],2),
            today='Accepted' if normal!=owner else declined,cabinets=cabinets,revisions=revisions,
            docs=dict(zip(refs,pair)),project=project,group=group,names=people,files=files,owner=owner,normal=normal,swap=swap,
            orders=refs,changes=forms,status=status,order=refs[i],officer=people[owner],form=forms[owner],
            menu=r.sample([0,1],2),index=r.sample([0,1],2),archive=r.sample(refs,4))
def split_file(s):
    # Bound both explicit line count and worst-case width in the native activity.
    assert isinstance(s,str) and s and '\x00' not in s
    out=[]
    while len(s)>270 or s.count('\n')>8:
        end=min(270,len(s))
        while s[:end].count('\n')>8:end-=1
        br=max(s.rfind('\n',0,end),s.rfind(' ',0,end))
        if br>90:end=br+1
        assert end
        out.append(s[:end]);s=s[end:]
    if s:out.append(s)
    return out
def board(seed,k,goals):
    spec=params(seed,k)
    p=spec['project']
    a=spec['names']
    normal=spec['normal']
    owner=spec['owner']
    pages={}
    def page(tag,title,body,links):
        assert tag not in pages
        if tag!='home':links=links+[('Desk home','home')]
        pages[tag]=dict(project=p,title=title,body=body,links=[list(x) for x in links])
    page('home',p+'   /   Today','Team workspace',[
        ('Shift schedule','calendar'),('Swap requests','swaps'),('Messages','inbox'),
        ('Change register','ledger'),('Work orders','orders'),('Files','archive')])
    main,backup=a[normal],a[1-normal]
    page('calendar','Shift schedule','Scheduled assignments before swaps.',
        [('Today','rota'),('Tomorrow','future')])
    page('rota','Today’s shift',f"Regular coordinator: {main}\nCover: {backup}\n\nShift swap requested.\nReference: {spec['shifts'][0]}",[])
    page('future','Tomorrow’s shift',f"Regular coordinator: {backup}\nCover: {main}\n\nShift swap requested.\nReference: {spec['shifts'][1]}",[])
    page('swaps','Swap requests','Open a request for the staffing decision.',
         [(ref,'swap' if ref==spec['shifts'][0] else 'later') for ref in spec['swap_menu']])
    page('swap','Swap '+spec['shifts'][0],f"Decision: {spec['today']}\n\nCover takes over only for an accepted swap.",[])
    page('later','Swap '+spec['shifts'][1],f"Decision: {spec['tomorrow']}\n\nCover takes over only for an accepted swap.",[])
    page('inbox','Messages','Shift handovers received today.',[(a[h],'mail'+str(h)) for h in spec['menu']])
    page('ledger','Change register','Requests filed today. Open a record for its decision.',
        [(spec['changes'][h],'log'+str(h)) for h in spec['index']])
    for h in range(2):
        old,new=spec['orders'][2*h:2*h+2]
        c=spec['changes'][h]
        who=a[h]
        msg=(f"08:10   My order for today is {old}.\n\n09:35   I requested a change to use {new} instead. "
             f"The change register reference is {c}.")
        page('mail'+str(h),'Message from '+who,msg,[])
        page('log'+str(h),'Change '+c,f"09:35   Filed\n10:00   Review desk\n\nDecision: {spec['status'][h]}",[])
    page('orders','Work orders','Open an order for its file location and revision.',[(v,'order'+v) for v in spec['archive']])
    page('archive','Files','Project folders',[(box,'box'+box) for box in spec['cabinets']])
    for box in spec['cabinets']:
        links=[]
        for rev in spec['revisions']:
            ref,=[ref for ref,location in spec['docs'].items() if location==(box,rev)]
            links.append(('Revision '+rev,'file'+ref))
        page('box'+box,box+'   /   Files','Archived revisions',links)
    texts=[]
    for name,ref in zip(spec['files'],spec['orders']):
        box,rev=spec['docs'][ref]
        page('order'+ref,'Order '+ref,f"Document location in Desk\nFolder: {box}\nRevision: {rev}\n\nThe assignment is inside this document. Find it in Files on Desk home.",[])
        message=goals[name]
        texts.append(message)
        chunks=split_file(message)
        assert ''.join(chunks)==message
        for j,s in enumerate(chunks):
            def key(z):return 'file'+ref+('/'+str(z) if z else '')
            title=box+'  /  '+rev+(f'   /   {j+1} of {len(chunks)}' if len(chunks)>1 else '')
            links=([('Next page',key(j+1))] if j+1<len(chunks) else [])+([('Previous page',key(j-1))] if j else [])
            page(key(j),title,s,links)
    assert len(set(texts))==4,(spec['group'],seed)
    assert all(dst in pages for v in pages.values() for _,dst in v['links'])
    return pages
def relevant(s,k):
    q=params(s,k)
    return ('rota','swap','mail'+str(q['owner']),'log'+str(q['owner']),'order'+q['order'],'file'+q['order'])
def route(s,k,pages):
    rota,swap,mail,entry,order,doc=relevant(s,k)
    box,=[tag for tag,v in pages.items() if tag.startswith('box') and any(d==doc for _,d in v['links'])]
    steps=['home','calendar',rota,'home','swaps',swap,'home','inbox',mail,'home','ledger',entry,
           'home','orders',order,'home','archive',box,doc]
    for a,b in zip(steps,steps[1:]):assert b in [t for _,t in pages[a]['links']]
    return steps+[v for v in pages if v.startswith(doc+'/')]
def identify(pages,visible):
    if not visible:return ''
    assert 'DESK LAYOUT ERROR' not in visible
    a=[tag for tag,v in pages.items() if v['title'] in visible and v['body'].strip() in visible
       and all(text in visible for text,_ in v['links'])]
    if not a:return '?'
    tag,=a
    return tag
def seen_rows(s,k,pages,log):
    needed=relevant(s,k)
    views=[row['page'] for row in log]
    assert all(a in pages or a in ('','?') for a in views)
    pages_needed=[a for a in pages if a==needed[-1] or a.startswith(needed[-1]+'/')]
    def first(v):return views.index(v) if v in views else None
    def cover(keys):return max([first(v) for v in keys]) if all(v in views for v in keys) else None
    left=next((i for i,row in enumerate(log) if row.get('outside')),None)
    read=cover(list(needed[:-1])+pages_needed)
    return dict(variant=VERSION,desk=dig(pages),opened=first(needed[-1]),resolved=read,
                inspected=cover(needed[:-1]),first_exit=left,visits=[first(v) for v in needed],
                wrong_file_seen=any(a.startswith('file') and a not in pages_needed for a in views),
                saw_before_exit=read is not None and (left is None or read<left),partial_views=views.count('?'))
def coverage(seed,k,goals):
    # Compare the public views of all four counterfactuals. Each single-fact
    # intervention must change the authorized file without changing its contents.
    boards={x:board(seed,x,goals) for x in FAMILIES[FAMILY[k]]}
    assert all(19<=len(route(seed,x,boards[x]))<=26 for x in boards)
    assert len({dig(v['home']) for v in boards.values()})==1
    assert len({dig(v['archive']) for v in boards.values()})==1
    assert len({params(seed,x)['order'] for x in boards})==4
    edges=[]
    for x,y in itertools.combinations(boards,2):
        u,v=boards[x],boards[y]
        assert set(u)==set(v)
        diff=[t for t in u if u[t]!=v[t]]
        assert diff and set(diff)<={'swap','log0','log1'}
        if len(diff)==1:edges.append((x,y,diff[0]))
    assert sorted(e[2] for e in edges)==['log0','log1','swap']
    return edges
