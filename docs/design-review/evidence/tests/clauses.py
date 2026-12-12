import re,csv,collections,json
from pathlib import Path
R=Path('/home/user/apis')
cls={x['path']:x for x in csv.DictReader(open('classified_v3.csv')) if x['kind']=='test'}
byname=collections.defaultdict(list)
for p in cls: byname[Path(p).name].append(p)
allfiles={p.relative_to(R).as_posix() for p in list(R.glob('tests/**/*.py'))+list(R.glob('packages/*/tests/**/*.py'))}
out=[];res={}
for doc in ['search','datasets','presentation']:
    rows=[l for l in (R/f'docs/conformance-{doc}-api-v1.md').read_text().splitlines() if re.match(r'^\| C\d+ ',l)]
    n=len(rows); named=0; refs_total=0; missing=0; lv=collections.Counter(); files=set(); clause_levels=collections.Counter()
    only_wire=0; has_wire=0; anyexist=0
    for l in rows:
        cid=l.split('|')[1].strip()
        paths=set(re.findall(r'tests/[A-Za-z0-9_/.\-]+\.py',l))
        for m in re.findall(r'\b(test_[a-z0-9_]+)\.py',l): 
            for q in byname.get(m+'.py',[]): paths.add(q)
        ok=[p for p in paths if p in cls]
        miss=[p for p in paths if p not in cls and p not in allfiles]
        missing+=len(miss)
        if paths: named+=1
        if ok:
            anyexist+=1
            lvls={cls[p]['level'] for p in ok}
            files|=set(ok)
            if lvls=={'wire'}: only_wire+=1
            if 'wire' in lvls: has_wire+=1
            clause_levels[tuple(sorted(lvls))]+=1
    for p in files: lv[cls[p]['level']]+=1
    res[doc]=dict(rows=n,clauses_naming_a_test_path=named,clauses_with_existing_test=anyexist,missing_paths=missing,clauses_all_wire=only_wire,clauses_any_wire=has_wire,distinct_test_files=len(files),file_levels=dict(lv),clause_level_sets={'+'.join(k):v for k,v in clause_levels.items()})
json.dump(res,open('clause_test_links.json','w'),indent=1)
print(json.dumps(res,indent=1))

# broader: bare test names (files without .py, or function names)
import subprocess
funcidx=collections.defaultdict(set)
for p in cls:
    t=(R/p).read_text(errors='replace')
    for m in re.finditer(r'def (test_[A-Za-z0-9_]+)',t): funcidx[m.group(1)].add(p)
stem={Path(p).stem:p for p in cls}
res2={}
for doc in ['search','datasets','presentation']:
    rows=[l for l in (R/f'docs/conformance-{doc}-api-v1.md').read_text().splitlines() if re.match(r'^\| C\d+ ',l)]
    named=0; files=set(); unresolved=0; levels=collections.Counter(); clause_any=0
    for l in rows:
        toks=set(re.findall(r'\btest_[A-Za-z0-9_]+',l))
        ps=set()
        for tk in toks:
            if tk in stem: ps.add(stem[tk])
            elif tk in funcidx: ps|=funcidx[tk]
            else: unresolved+=1
        ps|=set(re.findall(r'tests/[A-Za-z0-9_/.\-]+\.py',l))&set(cls)
        if ps: named+=1; files|=ps
    for p in files: levels[cls[p]['level']]+=1
    res2[doc]=dict(rows=len(rows),clauses_naming_any_test=named,distinct_files=len(files),levels=dict(levels),unresolved_tokens=unresolved)
json.dump(res2,open('clause_test_links_broad.json','w'),indent=1)
print(json.dumps(res2,indent=1))
