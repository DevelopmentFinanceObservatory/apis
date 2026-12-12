import csv,re,collections
from pathlib import Path
R=Path('/home/user/apis')
rows=[x for x in csv.DictReader(open('classified_v3.csv')) if x['kind']=='test']
pat={'FakeLLM':r'\bFakeLLM\b','FakeGraph':r'\bFakeGraph\b','FakeSdmxClient':r'\bFakeSdmxClient\b','search_app/set_search_deps':r'\bsearch_app\b|\bset_search_deps\b','recorded fixtures (tests/fixtures json)':r'fixtures[/"\']|llm_responses|FIXTURES'}
out=[]
for k,rx in pat.items():
    c=collections.Counter(); ct=collections.Counter(); n=0; t=0
    for x in rows:
        s=(R/x['path']).read_text(errors='replace')
        if re.search(rx,s):
            n+=1; t+=int(x['tests']); c[x['level']]+=1
    out.append(f"{k}: files={n} tests={t} by level={dict(c)}")
open('doubles_usage.txt','w').write('\n'.join(out)+'\n'); print('\n'.join(out))
