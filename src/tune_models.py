"""Equal candidate budgets on saved training rows. No holdout scoring."""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold

import benchmark
import experiment_io as io


def main():
    args=io.common_parser(__doc__).parse_args()
    config=json.loads(Path(args.config).read_text())
    out, metadata, done=io.start_run(args,config,[__file__,io.__file__,benchmark.__file__])
    if done:
        print('Already complete:',out)
        return
    try:
        x,y,ids,data=io.training_data(args,config)
        metadata.update(data=data, sklearn_version=sklearn.__version__)
        cv=StratifiedKFold(n_splits=config['cv_folds'],shuffle=True,random_state=config['cv_seed'])
        folds=list(cv.split(x,y))
        fold_labels=np.empty(len(y),dtype=int)
        for i,(_,valid) in enumerate(folds):
            fold_labels[valid]=i
        pd.DataFrame({'source_row':ids,'fold':fold_labels}).to_csv(out/'training_folds.csv',index=False)
        base=benchmark.model_bank(config['model_seed'])
        all_rows=[]
        selected={}
        for name,search in config['searches'].items():
            grid=list(ParameterGrid(search))
            for i,params in enumerate(grid):
                record=out/f'{name}_candidate_{i:02d}.json'
                if record.exists():
                    row=json.loads(record.read_text())
                    assert row['params']==params and row['model']==name
                    all_rows.append(row)
                    continue
                print(f'{name} candidate {i+1}/{len(grid)} {params}',flush=True)
                begin=time.perf_counter()
                scores=[]
                messages=[]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    for train,valid in folds:
                        model=clone(base[name]).set_params(**params)
                        model.fit(x[train],y[train])
                        score,_=benchmark.get_scores(model,x[valid])
                        scores.append(float(average_precision_score(y[valid],score)))
                    messages=[str(w.message) for w in caught]
                row={'model':name,'candidate':i,'params':params,'fold_ap':scores,
                    'mean_ap':float(np.mean(scores)),'std_ap':float(np.std(scores,ddof=1)),
                    'elapsed_seconds':time.perf_counter()-begin,'warnings':messages}
                benchmark.save_json(record,row)
                all_rows.append(row)
                pd.DataFrame(all_rows).to_csv(out/'search_results.csv',index=False)
            candidates=[r for r in all_rows if r['model']==name]
            # Deterministic tie break follows ParameterGrid order.
            best=max(candidates,key=lambda r:r['mean_ap'])
            selected[name]={'params':best['params'],'cv_ap':best['mean_ap'],
                'candidate':best['candidate'],'selection_only':True}
            benchmark.save_json(out/'selected_params.json',selected)
        assert len(all_rows)==sum(len(list(ParameterGrid(s))) for s in config['searches'].values())
        pd.DataFrame(all_rows).to_csv(out/'search_results.csv',index=False)
        metadata['candidate_count']=len(all_rows)
        metadata['evaluation_scope']='training_cv_for_selection_only'
        io.finish_run(out,metadata)
        print('Search complete:',out,flush=True)
    except Exception as exc:
        io.finish_run(out,metadata,exc)
        raise


if __name__=='__main__':
    main()
