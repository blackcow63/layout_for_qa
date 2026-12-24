from pathlib import Path
import csv, json, statistics as st
from collections import defaultdict, Counter
root=Path(__file__).resolve().parents[3]/'data/benchmark_all/_openpanel/pvldb'
by=defaultdict(dict)
with (root/'ratings_long.csv').open(encoding='utf8') as f:
 for r in csv.DictReader(f):
  by[r['pipeline']][(r['sheet_id'],r['query_id'])]=round(float(r['panel_mean'])*5)
out={}
for a,b in [('GAT','Rules roles'),('GAT','STC-multirow'),('GAT','STC'),('STC-multirow','STC')]:
 x,y=by[a],by[b]
 assert x.keys()==y.keys() and len(x)==480
 sheets=defaultdict(list)
 for k in x:sheets[k[0]].append(x[k]-y[k])
 assert len(sheets)==80
 def stats(v):
  z=[st.mean(row)/5 for row in v]
  return dict(wins=sum(i>0 for i in z),ties=z.count(0),losses=sum(i<0 for i in z),mean=round(st.mean(z),4))
 out[a+' vs '+b]=dict(all=stats(sheets.values()),at_least_5=stats([r for r in sheets.values() if len(r)>=5]))
print(json.dumps(out,indent=2))
