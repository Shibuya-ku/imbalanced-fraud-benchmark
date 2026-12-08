"""Validate completed independent experiment outputs before accepting a job."""
import hashlib
import json
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import ParameterGrid

out=Path(sys.argv[1])
m=json.loads((out/'manifest.json').read_text())
c=json.loads((out/'config.json').read_text())
assert m['status']=='complete'
for rel,digest in m['artifacts'].items():
    assert hashlib.sha256((out/rel).read_bytes()).hexdigest()==digest,rel
if 'searches' in c:
    t=pd.read_csv(out/'search_results.csv')
    assert len(t)==sum(len(list(ParameterGrid(s))) for s in c['searches'].values())
    assert not t.duplicated(['model','candidate']).any()
    assert t['mean_ap'].between(0,1).all()
    assert set(json.loads((out/'selected_params.json').read_text()))==set(c['searches'])
else:
    t=pd.read_csv(out/'metrics.csv')
    expected=len(c['model_seeds'])*len(c['weight_strategies'])
    assert len(t)==expected and not t.duplicated(['strategy','seed']).any()
    assert set(t['split'])=={'train_oof'}
    assert set(t['seed'])==set(c['model_seeds'])
    assert set(t['strategy'])==set(c['weight_strategies'])
    assert t[['ap','roc_auc','precision','recall','f1']].notna().all().all()
    if not m['identity']['smoke']:
        assert (t[['tn','fp','fn','tp']].sum(axis=1)==181584).all()
    assert len(pd.read_csv(out/'costs.csv'))==expected*len(c['fn_costs'])
print('Validated:',out)
