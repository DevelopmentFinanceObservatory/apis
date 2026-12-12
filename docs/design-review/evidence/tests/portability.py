import csv,re,collections,json
rows=[x for x in csv.DictReader(open('classified_v3.csv')) if x['kind']=='test']
SHAPE=re.compile(r'^(search\.models|datasets_api\.(manifest|mint_models|.*_models|schema|warnings|errors)|graph_api\.(schema_models|.*models)|presentation_api\.(.*models|schemas?)|dfo_platform\.(problem|refusal|envelope|trace)|search\.engine\.(envelope|schema|errors|codes|openapi_examples|capabilities))')
CONTRACT=re.compile(r'(^|\.)(app|routes?|router|studio_router|doors?(\..*)?)$')
ORCH={'search':('search.engine',),'search_pipeline_only':('search.engine.core','search.engine.entry','search.engine.region','search.engine.retrieval','search.engine.fanout','search.engine.concurrency','search.engine.deadline','search.engine.response_cache','search.engine.resolve_trace','search.engine.leg_phase','search.engine.degraded_reads','search.engine.deps','search.engine.app','search.engine.events','search.engine.parser_replay','search.engine.extraction_store'),'datasets':('datasets_api',),'graph':('graph_api',),'presentation':('presentation_api',),'skills':('skills_api',)}
import ast
from pathlib import Path
RESP_NAMES={'ResolveResponse','Resolution','DefinitePart','CandidatesPart','NoDataPart','UnsupportedPart','CatalogueAnswer','DeclinedAnswer','Warning','Scope','PartSource','Unsupported','SpecObservations','ResolvedFacet'}
RESP_MODS=re.compile(r'^(search\.models\.(response|outcomes|envelope|observations|options|options_door|asked|trace|departure|assumption|stated_scope_door)|datasets_api\.(manifest|manifest_models|mint_models|schema|warnings)|dfo_platform\.(problem|refusal|envelope)|graph_api\.(schema_models|.*_models)|presentation_api\..*models)')
_names={}
def resp_coupled(x):
    p=x['path']
    if p in _names: return _names[p]
    t=ast.parse(Path('/home/user/apis/'+p).read_text(errors='replace'))
    r=False
    for n in ast.walk(t):
        if isinstance(n,ast.ImportFrom) and n.module and n.level==0:
            if RESP_MODS.search(n.module): r=True
            if n.module=='search.models' and any(a.name in RESP_NAMES for a in n.names): r=True
    _names[p]=r; return r
def mods(x): return [m for m in x['mods'].split(';') if m]
def in_orch(x,S): return any(m==p or m.startswith(p+'.') for m in mods(x) for p in ORCH[S])
def split_a(x, high):
    T=int(x['tests']); W=min(int(x['wire_funcs']),T); ms=mods(x)
    b={'unchanged':0,'adapter':0,'die':0}
    path=x['path']
    if path.startswith('tests/conformance/') and 'skills_coverage' not in path:
        b['die']=T; return b
    b['adapter']+=W; rest=T-W
    if rest==0: return b
    if x['surface']=='search-eval': b['adapter']+=rest; return b
    if x['level']=='golden' and x['golden_type']=='wire body': b['adapter']+=rest; return b
    contract=any(CONTRACT.search(m) and m.split('.')[0] in ('search','datasets_api','graph_api','presentation_api','skills_api','dfo_platform') for m in ms)
    if x['internals_flag']=='1' and contract and W<0.5*T: b['die']+=rest; return b
    if high==2 and any(SHAPE.search(m) for m in ms): b['adapter']+=rest; return b
    if high==1 and resp_coupled(x): b['adapter']+=rest; return b
    b['unchanged']+=rest; return b
def split_b(x,S,seam=True):
    T=int(x['tests']); W=min(int(x['wire_funcs']),T)
    b={'unchanged':0,'adapter':0,'die':0}
    if not in_orch(x,S) : b['unchanged']=T; return b
    intl = x['internals_flag']=='1'
    pr = int(x['priv_names'])+int(x['priv_mods'])+int(x['mp_src'])+int(x['patch_src'])+int(x['mock_asserts'])>0
    if W:
        if seam and not pr: b['unchanged']+=W
        else: b['adapter']+=W
    rest=T-W
    if rest:
        if intl or x['level']=='internals': b['die']+=rest
        elif x['level']=='golden' and x['golden_type']!='wire body': b['die']+=rest
        elif x['level']=='golden': b['adapter']+=rest
        else: b['adapter']+=rest
    return b
def tot(fn):
    r={'unchanged':[0,0],'adapter':[0,0],'die':[0,0]}
    for x in rows:
        b=fn(x); T=max(int(x['tests']),1); L=int(x['lines'])
        for k,v in b.items(): r[k][0]+=v; r[k][1]+=L*v/T
    return r
def pct(r):
    T=sum(v[0] for v in r.values()); L=sum(v[1] for v in r.values())
    return {k:(round(100*v[0]/T,1),round(100*v[1]/L,1)) for k,v in r.items()}, T, round(L)
out=[]
for name,high in [('(a) LOW adapter (wire fns + wire goldens + eval + conformance route tests)',0),('(a) MID adapter (+ non-wire tests importing response/envelope models)',1),('(a) HIGH adapter (+ non-wire tests importing any wire model or error/schema module)',2)]:
    r=tot(lambda x:split_a(x,high)); p,T,L=pct(r)
    out.append(f'{name}: tests={T} lines={L} -> (tests%,lines%) {p}')
# per surface a
out.append('')
out.append('(a) by surface [MID]: surface tests | unchanged% adapter% die%')
by=collections.defaultdict(lambda:{'unchanged':0,'adapter':0,'die':0})
for x in rows:
    for k,v in split_a(x,1).items(): by[x['surface']][k]+=v
for s,v in sorted(by.items(), key=lambda kv:-sum(kv[1].values())):
    T=sum(v.values()); out.append(f"{s} {T} | "+' '.join(f"{k}={100*v[k]/T:.0f}" for k in v))
out.append('')
for seam in (True,False):
    out.append(f'(b) rewrite of one surface orchestration; DI seams kept={seam}: scope tests | unchanged% adapter% die%  (scope = test files in surface or importing its orchestration modules)')
    for S in ORCH:
        base=S.split('_')[0]
        inscope=[x for x in rows if x['surface']==base or in_orch(x,S)]
        r={'unchanged':0,'adapter':0,'die':0}; Ls={'unchanged':0,'adapter':0,'die':0}
        for x in inscope:
            b=split_b(x,S,seam); T=max(int(x['tests']),1)
            for k,v in b.items(): r[k]+=v; Ls[k]+=int(x['lines'])*v/T
        TT=sum(r.values()); LL=sum(Ls.values())
        allT=sum(int(x['tests']) for x in rows)
        out.append(f"{S}: files={len(inscope)} tests={TT} ({100*TT/allT:.1f}% of estate) | tests% "+' '.join(f"{k}={100*r[k]/TT:.0f}" for k in r)+" | lines% "+' '.join(f"{k}={100*Ls[k]/LL:.0f}" for k in Ls)+f" | tests that die={r['die']}")
open('portability.txt','w').write('\n'.join(out)+'\n'); print('\n'.join(out))
