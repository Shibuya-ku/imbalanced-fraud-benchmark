"""Paired stratified test bootstrap, conditional on the fitted models."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import benchmark


def ranked_ap(score,y,counts,prepared=None):
    """Weighted AP with ties grouped, equivalent to resampling rows."""
    if prepared is None:
        order=np.argsort(-score,kind='stable')
        sorted_score=score[order]
        ends=np.r_[np.flatnonzero(np.diff(sorted_score)!=0),len(y)-1]
    else:
        order,ends=prepared
    sorted_counts=counts[:,order]
    tp=np.cumsum(sorted_counts*y[order],axis=1)[:,ends]
    total=np.cumsum(sorted_counts,axis=1)[:,ends]
    increments=np.diff(tp,axis=1,prepend=np.zeros((len(counts),1)))
    precision=np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total>0)
    return np.sum(precision*increments,axis=1)/tp[:,-1]


def read_exact_csv(path):
    return pd.read_csv(path,float_precision='round_trip')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    run,out=Path(args.run),Path(args.output)
    m=json.loads((run/'manifest.json').read_text())
    assert m['status']=='complete' and m['evaluation_scope']=='frozen_holdout'
    inputs={rel:digest for rel,digest in m['artifacts'].items()
        if rel in {'config.json','metrics.csv'} or rel.endswith('_predictions.csv')}
    for rel,digest in inputs.items():
        assert benchmark.sha256(run/rel)==digest,rel
    config=json.loads((run/'config.json').read_text())
    table=read_exact_csv(run/'metrics.csv')
    cases=sorted(table.case.unique())
    seeds=config['model_seeds']
    repeats=config['bootstrap_repeats']
    rng=np.random.default_rng(config['bootstrap_seed'])
    out.mkdir(parents=True,exist_ok=True)
    first=read_exact_csv(run/f'{cases[0]}_{seeds[0]}_predictions.csv')
    y=first.label.to_numpy(dtype=int)
    ids=first.source_row.to_numpy()
    positive=np.flatnonzero(y==1)
    negative=np.flatnonzero(y==0)
    predictions={}
    for case in cases:
        for seed in seeds:
            prediction_file=f'{case}_{seed}_predictions.csv'
            assert prediction_file in inputs,prediction_file
            p=read_exact_csv(run/prediction_file)
            assert np.array_equal(p.source_row.to_numpy(),ids)
            assert np.array_equal(p.label.to_numpy(),y)
            score=p.score.to_numpy()
            decisions=table.loc[(table.case==case)&(table.seed==seed)]
            for row in decisions.itertuples(index=False):
                alerts=score>=row.threshold
                fp=np.count_nonzero(alerts&(y==0))
                fn=np.count_nonzero(~alerts&(y==1))
                if (fp,fn)!=(row.fp,row.fn):
                    raise ValueError(f'Threshold round trip disagrees for {case}, seed {seed}, {row.threshold_policy}')
            threshold=decisions.loc[decisions.threshold_policy=='cost_1_5','threshold'].iloc[0]
            pred=score>=threshold
            losses=(pred&(y==0)).astype(int)+5*((~pred)&(y==1))
            order=np.argsort(-score,kind='stable')
            sorted_score=score[order]
            ends=np.r_[np.flatnonzero(np.diff(sorted_score)!=0),len(y)-1]
            predictions[(case,seed)]=(score,losses,(order,ends))
    # Small blocks keep memory bounded. Every case and seed receives exactly
    # the same bootstrap row multiplicities for paired comparisons.
    ap_boot={case:np.empty(repeats) for case in cases}
    cost_boot={case:np.empty(repeats) for case in cases}
    started=time.perf_counter()
    for start in range(0,repeats,32):
        size=min(32,repeats-start)
        counts=np.zeros((size,len(y)),dtype=np.int32)
        for b in range(size):
            selected=np.r_[rng.choice(positive,len(positive),replace=True),
                rng.choice(negative,len(negative),replace=True)]
            counts[b]=np.bincount(selected,minlength=len(y))
        for case in cases:
            aps=np.zeros(size)
            costs=np.zeros(size)
            for seed in seeds:
                score,losses,prepared=predictions[(case,seed)]
                aps+=ranked_ap(score,y,counts,prepared)/len(seeds)
                costs+=(counts@losses)/len(y)/len(seeds)
            ap_boot[case][start:start+size]=aps
            cost_boot[case][start:start+size]=costs
        print(f'Bootstrap {start+size}/{repeats}',flush=True)
    rows=[]
    points=table.loc[table.threshold_policy=='cost_1_5'].groupby('case')[['ap','mean_cost_5']].mean()
    for case in cases:
        for metric,values in [('ap',ap_boot[case]),('mean_cost_5',cost_boot[case])]:
            low,high=np.quantile(values,[.025,.975])
            rows.append({'case':case,'metric':metric,'estimate':float(points.loc[case,metric]),
                'low95':float(low),'high95':float(high),'resamples':repeats})
    pd.DataFrame(rows).to_csv(out/'confidence_intervals.csv',index=False)
    comparisons=[]
    for left,right in config['primary_comparisons']:
        for metric,arrays in [('ap',ap_boot),('mean_cost_5',cost_boot)]:
            delta=arrays[left]-arrays[right]
            low,high=np.quantile(delta,[.025,.975])
            comparisons.append({'left':left,'right':right,'metric':metric,
                'delta_left_minus_right':float(points.loc[left,metric]-points.loc[right,metric]),
                'low95':float(low),'high95':float(high)})
    pd.DataFrame(comparisons).to_csv(out/'paired_differences.csv',index=False)
    np.savez_compressed(out/'bootstrap_draws.npz',**{
        **{f'ap__{name}':arr for name,arr in ap_boot.items()},
        **{f'cost5__{name}':arr for name,arr in cost_boot.items()}})
    benchmark.save_json(out/'manifest.json',{'status':'complete','seed':config['bootstrap_seed'],
        'resamples':repeats,'source_sha256':benchmark.sha256(__file__),
        'final_manifest_sha256':benchmark.sha256(run/'manifest.json'),
        'packages':{'numpy':np.__version__,'pandas':pd.__version__},
        'test_decisions_verified_against_metrics':True,
        'elapsed_seconds':time.perf_counter()-started,'conditional_on_fixed_fitted_models':True,
        'seed_aggregation':'mean of metric values over fixed training seeds; no score ensemble',
        'interval_method':'pointwise paired stratified percentile bootstrap',
        'cost_thresholds':'chosen on separate validation set for C_FP:C_FN=1:5',
        'multiplicity':'pointwise intervals are exploratory, not familywise significance tests',
        'artifacts':{p.name:benchmark.sha256(p) for p in out.iterdir()
            if p.is_file() and p.name!='manifest.json'}})


if __name__=='__main__':
    main()
