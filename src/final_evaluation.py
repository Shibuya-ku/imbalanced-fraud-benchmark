"""Frozen final evaluation; thresholds are selected before scoring test rows."""
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix

import benchmark
import experiment_io as io


def sweep(y,score):
    order=np.argsort(-score,kind='stable')
    s,labels=np.asarray(score)[order],np.asarray(y)[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    tp=np.r_[0,np.cumsum(labels)[ends]]
    fp=np.r_[0,ends+1-tp[1:]]
    return pd.DataFrame({'threshold':np.r_[np.nextafter(s[0],np.inf),s[ends]],
        'tp':tp,'fp':fp,'fn':int(np.sum(y))-tp})


def case_list(config):
    cases=[{'name':'dummy','family':'dummy','strategy':'none','tuned':False}]
    for family in ['decision_tree','linear_svm','random_forest','adaboost']:
        cases.append({'name':f'initial_{family}','family':family,'strategy':'none','tuned':False})
        strategies=config['weight_strategies'] if family!='adaboost' else ['none']
        for strategy in strategies:
            cases.append({'name':f'tuned_{family}_{strategy}','family':family,
                'strategy':strategy,'tuned':True})
    for strategy in config['weight_strategies']:
        cases.append({'name':f'tuned_mlp_{strategy}','family':'mlp',
            'strategy':strategy,'tuned':True})
    return cases


def summarize(out,rows,config):
    table=pd.DataFrame(rows)
    table.to_csv(out/'metrics.csv',index=False)
    columns=['ap','roc_auc','precision','recall','f1','balanced_accuracy','mcc',
        'mean_cost_1','mean_cost_5','mean_cost_10','elapsed_seconds']
    table.groupby(['case','threshold_policy'])[columns].agg(['mean','std']).to_csv(out/'summary.csv')
    seed=config['model_seeds'][0]
    plotted=[f'tuned_{family}_none' for family in
        ['decision_tree','linear_svm','random_forest','mlp','adaboost']]
    plotted=[name for name in plotted if name in set(table.case)]
    for kind in ['pr','roc']:
        fig,ax=plt.subplots(figsize=(7,5))
        for name in plotted:
            p=pd.read_csv(out/f'{name}_{seed}_predictions.csv')
            if kind=='pr':
                a,b,_=precision_recall_curve(p.label,p.score)
                ax.plot(b,a,label=name.removeprefix('tuned_').removesuffix('_none'))
            else:
                a,b,_=roc_curve(p.label,p.score)
                ax.plot(a,b,label=name.removeprefix('tuned_').removesuffix('_none'))
        if kind=='pr':
            ax.axhline(float(p.label.mean()),linestyle='--',color='gray',label='prevalence')
            ax.set(xlabel='Recall',ylabel='Precision')
        else:
            ax.plot([0,1],[0,1],linestyle='--',color='gray')
            ax.set(xlabel='False positive rate',ylabel='True positive rate')
        ax.set_title(f'Test set, unweighted tuned models, seed {seed}')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/f'{kind}_test_seed{seed}.png',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,len(plotted),figsize=(16,3.3))
    for ax,name in zip(axes,plotted):
        p=pd.read_csv(out/f'{name}_{seed}_predictions.csv')
        cut=table.loc[(table.case==name)&(table.seed==seed)&
            (table.threshold_policy=='cost_1_5'),'threshold'].iloc[0]
        cm=confusion_matrix(p.label,p.score>=cut,labels=[0,1])
        ax.imshow(np.log1p(cm),cmap='Blues')
        for (i,j),value in np.ndenumerate(cm):
            ax.text(j,i,str(value),ha='center',va='center')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual',
            title=name.removeprefix('tuned_').removesuffix('_none'))
    fig.suptitle(f'Test confusion matrices, cost-selected 1:5 thresholds, seed {seed}')
    fig.tight_layout()
    fig.savefig(out/f'confusion_test_seed{seed}.png',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,len(plotted),figsize=(16,3.3))
    for ax,name in zip(axes,plotted):
        validation=pd.read_csv(out/f'{name}_{seed}_validation_sweep.csv')
        # Log score axes would be invalid for signed SVM/AdaBoost scores.
        # Keep native score units in separate panels.
        ax.plot(validation.threshold,validation.mean_cost_5)
        selected=table.loc[(table.case==name)&(table.seed==seed)&
            (table.threshold_policy=='cost_1_5'),'threshold'].iloc[0]
        ax.axvline(selected,color='red',linestyle='--')
        ax.set(xlabel='Score threshold',ylabel='Validation mean cost',
            title=name.removeprefix('tuned_').removesuffix('_none'))
    fig.suptitle(f'Validation cost at 1:5, unweighted tuned models, seed {seed}')
    fig.tight_layout()
    fig.savefig(out/f'validation_cost_seed{seed}.png',dpi=180)
    plt.close(fig)


def main():
    parser=io.common_parser(__doc__)
    parser.add_argument('--confirm-frozen',action='store_true')
    args=parser.parse_args()
    if not args.confirm_frozen:
        raise ValueError('Requires frozen protocol')
    config=json.loads(Path(args.config).read_text())
    sources=[__file__,io.__file__,benchmark.__file__]
    use_neural=not args.smoke or config.get('include_neural_smoke',False)
    neural=None
    if use_neural:
        import neural_oof as neural
        sources.append(neural.__file__)
    out,metadata,done=io.start_run(args,config,sources)
    if done:
        print('Already complete:',out)
        return
    try:
        if args.smoke:
            from sklearn.model_selection import train_test_split
            raw,provenance=benchmark.load_data(args)
            development,test=train_test_split(np.arange(len(raw)),test_size=.2,
                stratify=raw.Class,random_state=config['split_seed'])
            train,threshold=train_test_split(development,test_size=.2,
                stratify=raw.Class.to_numpy()[development],random_state=config['split_seed']+1)
            x=raw.drop(columns='Class').to_numpy()
            y=raw.Class.to_numpy(dtype=int)
            xtrain,ytrain=x[train],y[train]
            xval,yval=x[threshold],y[threshold]
            xtest,ytest=x[test],y[test]
            test_ids=test
            metadata['data']=provenance
        else:
            xtrain,ytrain,_,provenance=io.training_data(args,config)
            splits=pd.read_csv(Path(args.audit)/'splits.csv')
            raw=pd.read_csv(args.data)
            val_ids=splits.loc[splits.partition=='threshold','source_row'].to_numpy()
            test_ids=splits.loc[splits.partition=='test','source_row'].to_numpy()
            val_data,test_data=raw.loc[val_ids],raw.loc[test_ids]
            xval,yval=val_data.drop(columns='Class').to_numpy(),val_data.Class.to_numpy(dtype=int)
            xtest,ytest=test_data.drop(columns='Class').to_numpy(),test_data.Class.to_numpy(dtype=int)
            assert len(yval)==45396 and yval.sum()==76
            assert len(ytest)==56746 and ytest.sum()==95
            metadata['data']=provenance
            review=json.loads((Path(args.audit).parent/'parallel_review.json').read_text())
            assert all(item['status']=='verified' for item in review.values())
            for rel,digest in config['selection_evidence_sha256'].items():
                if benchmark.sha256(Path(args.audit).parent/rel)!=digest:
                    raise ValueError(f'Selection evidence changed: {rel}')
        if neural:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('Final neural fits require CUDA')
            device=torch.device('cuda')
            metadata['torch_version']=torch.__version__
            metadata['gpu_name']=torch.cuda.get_device_name(0)
            neural_config=config['neural_training']
        cases=case_list(config)
        if not use_neural:
            cases=[c for c in cases if c['family']!='mlp']
        rows=[]
        for seed in config['model_seeds']:
            bank=benchmark.model_bank(seed)
            for case in cases:
                name,family,strategy=case['name'],case['family'],case['strategy']
                key=f'{name}_{seed}'
                cache=out/f'{key}_record.json'
                if cache.exists():
                    cached=json.loads(cache.read_text())
                    p=pd.read_csv(out/f'{key}_predictions.csv')
                    assert np.array_equal(p.source_row.to_numpy(),test_ids)
                    rows.extend(cached['metrics'])
                    continue
                print(f'Final fit {key}',flush=True)
                begin=time.perf_counter()
                messages=[]
                if family=='mlp':
                    model,scaler,history=neural.fit_fold(xtrain,ytrain,
                        config['neural_params'],strategy,seed,neural_config,device)
                    val_score=neural.predict(model,scaler.transform(xval),device,neural_config['batch_size'])
                    default=.5
                    benchmark.save_json(out/f'{key}_training.json',history)
                else:
                    model=clone(bank[family])
                    params=config['sklearn_params'][family] if case['tuned'] else {}
                    model.set_params(**params)
                    if strategy!='none':
                        weights='balanced' if strategy=='balanced' else {0:1,1:int(strategy.removeprefix('cost'))}
                        param='linearsvc__class_weight' if family=='linear_svm' else 'class_weight'
                        model.set_params(**{param:weights})
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        model.fit(xtrain,ytrain)
                        val_score,default=benchmark.get_scores(model,xval)
                        messages=[str(w.message) for w in caught]
                cutoffs={'default':float(default)}
                for ratio in config['fn_costs']:
                    cutoffs[f'cost_1_{ratio}']=benchmark.choose_threshold(yval,val_score,1,ratio)
                # Save thresholds before obtaining test predictions; do not
                # refit after this point or alter cutoffs using test labels.
                benchmark.save_json(out/f'{key}_thresholds.json',cutoffs)
                validation=sweep(yval,val_score)
                for ratio in config['fn_costs']:
                    validation[f'mean_cost_{ratio}']=(validation.fp+ratio*validation.fn)/len(yval)
                validation.to_csv(out/f'{key}_validation_sweep.csv',index=False)
                if family=='mlp':
                    test_score=neural.predict(model,scaler.transform(xtest),device,neural_config['batch_size'])
                    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
                        'params':config['neural_params'],'epochs':history['best_epoch'],
                        'strategy':strategy,'seed':seed},out/f'{key}.pt')
                else:
                    test_score,_=benchmark.get_scores(model,xtest)
                elapsed=time.perf_counter()-begin
                pd.DataFrame({'source_row':test_ids,'label':ytest,'score':test_score}).to_csv(
                    out/f'{key}_predictions.csv',index=False)
                results=[]
                for policy,threshold in cutoffs.items():
                    row=dict(case=name,family=family,strategy=strategy,tuned=case['tuned'],seed=seed,
                        split='test',threshold_policy=policy,threshold=threshold,elapsed_seconds=elapsed,
                        **benchmark.metrics(ytest,test_score,threshold))
                    for ratio in config['fn_costs']:
                        row[f'mean_cost_{ratio}']=(row['fp']+ratio*row['fn'])/len(ytest)
                    results.append(row)
                benchmark.save_json(cache,{'metrics':results,'warnings':messages})
                rows.extend(results)
                pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
                del model
        assert len(rows)==len(cases)*len(config['model_seeds'])*(len(config['fn_costs'])+1)
        summarize(out,rows,config)
        benchmark.save_json(out/'constant_cost_baselines.json',{
            str(r):{'all_negative_mean':float(ytest.mean())*r,
                'all_positive_mean':float(1-ytest.mean())} for r in config['fn_costs']})
        metadata.update(evaluation_scope='frozen_holdout',cases=len(cases),metric_rows=len(rows),
            test_rows=len(ytest),test_positives=int(ytest.sum()),
            test_used_for_tuning=False,threshold_source='separate_16_percent_partition')
        io.finish_run(out,metadata)
        print('Final evaluation complete:',out,flush=True)
    except Exception as exc:
        io.finish_run(out,metadata,exc)
        raise


if __name__=='__main__':
    main()
