"""Freeze a final protocol from verified training experiments."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',required=True)
p.add_argument('--output',required=True)
args=p.parse_args()
root=Path(args.evidence)
tuned=json.loads((root/'tuning_325416/selected_params.json').read_text())
neural=json.loads((root/'neural_325417/selected_params.json').read_text())
review=json.loads((root/'parallel_review.json').read_text())
assert all(r['status']=='verified' and not r['warnings'] for r in review.values())
neural_training=json.loads((root/'neural_325417/config.json').read_text())
evidence_files=['parallel_review.json','tuning_325416/selected_params.json',
 'neural_325417/selected_params.json','neural_325417/config.json',
 'weighted_325408_attempt1/manifest.json','tuning_325416/manifest.json','neural_325417/manifest.json']
config={'protocol_version':'0.3-frozen-final','split_seed':20261203,
 'model_seeds':[42,2026,2027],'weight_strategies':['none','balanced','cost5','cost10'],
 'fn_costs':[1,5,10],'sklearn_params':{name:r['params'] for name,r in tuned.items()},
 'neural_params':neural['params'],'neural_training':neural_training,
 'bootstrap_repeats':2000,'bootstrap_seed':20261208,
 'selection_evidence_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest()
    for name in evidence_files},
 'primary_comparisons':[]}
for family in ['decision_tree','linear_svm','random_forest','mlp']:
 config['primary_comparisons'].append([f'tuned_{family}_cost5',f'tuned_{family}_none'])
for family in ['decision_tree','linear_svm','mlp','adaboost']:
 config['primary_comparisons'].append(['tuned_random_forest_none',f'tuned_{family}_none'])
for family in ['decision_tree','linear_svm','random_forest','adaboost']:
 config['primary_comparisons'].append([f'tuned_{family}_none',f'initial_{family}'])
target=Path(args.output)
text=json.dumps(config,indent=2,ensure_ascii=False)+'\n'
if target.exists() and target.read_text()!=text:
 raise ValueError('Frozen config already exists with different contents')
target.write_text(text,encoding='utf-8')
print('Frozen config:',target)
print('SHA-256:',hashlib.sha256(target.read_bytes()).hexdigest())
