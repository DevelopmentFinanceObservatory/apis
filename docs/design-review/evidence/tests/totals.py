import csv,collections,sys
rows=[x for x in csv.DictReader(open('classified_v3.csv')) if x['kind']=='test']
levels=['wire','public','internals','golden','meta']
out=[]
def agg(key):
    d=collections.defaultdict(lambda: {l:[0,0,0] for l in levels})
    for x in rows:
        k=key(x); l=x['level']
        d[k][l][0]+=1; d[k][l][1]+=int(x['tests']); d[k][l][2]+=int(x['lines'])
    return d
d=agg(lambda x:x['surface'])
lines=[]
lines.append('surface | files | tests | lines | '+' | '.join(f'{l} f/t/L' for l in levels))
tot={l:[0,0,0] for l in levels}
for k,v in sorted(d.items(), key=lambda kv:-sum(a[2] for a in kv[1].values())):
    f=sum(a[0] for a in v.values()); t=sum(a[1] for a in v.values()); L=sum(a[2] for a in v.values())
    lines.append(f'{k} | {f} | {t} | {L} | '+' | '.join('/'.join(map(str,v[l])) for l in levels))
    for l in levels:
        for i in range(3): tot[l][i]+=v[l][i]
F=sum(a[0] for a in tot.values()); T=sum(a[1] for a in tot.values()); L=sum(a[2] for a in tot.values())
lines.append(f'TOTAL | {F} | {T} | {L} | '+' | '.join('/'.join(map(str,tot[l])) for l in levels))
lines.append('PCT files | '+' | '.join(f'{100*tot[l][0]/F:.1f}' for l in levels))
lines.append('PCT tests | '+' | '.join(f'{100*tot[l][1]/T:.1f}' for l in levels))
lines.append('PCT lines | '+' | '.join(f'{100*tot[l][2]/L:.1f}' for l in levels))
open('totals_by_surface.txt','w').write('\n'.join(lines)+'\n')
print('\n'.join(lines))
top=sorted(rows,key=lambda x:-int(x['lines']))[:20]
t=['rank | path | lines | tests | level | surface']
for i,x in enumerate(top,1): t.append(f"{i} | {x['path']} | {x['lines']} | {x['tests']} | {x['level']} | {x['surface']}")
open('top20_largest.txt','w').write('\n'.join(t)+'\n'); print('\n'.join(t))
# support files
sup=[x for x in csv.DictReader(open('classified_v3.csv')) if x['kind']=='support']
print('support files',len(sup),sum(int(x['lines']) for x in sup))
