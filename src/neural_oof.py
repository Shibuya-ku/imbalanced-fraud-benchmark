"""MLP paired loss experiments; early stopping uses only inner training rows."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import benchmark
import experiment_io as io


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False


def new_model(features,hidden,device):
    layers=[]
    previous=features
    for size in hidden:
        layers.extend([torch.nn.Linear(previous,size),torch.nn.ReLU()])
        previous=size
    layers.append(torch.nn.Linear(previous,1))
    return torch.nn.Sequential(*layers).to(device)


def positive_weight(y,strategy):
    if strategy=='balanced':
        return float((len(y)-int(y.sum()))/int(y.sum()))
    return {'none':1.,'cost5':5.,'cost10':10.}[strategy]


def train_epoch(model,x,y,optimizer,criterion,batch_size):
    model.train()
    order=torch.randperm(len(y),device=x.device)
    total=0.
    for batch in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss=criterion(model(x[batch]).flatten(),y[batch])
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite neural loss')
        loss.backward()
        optimizer.step()
        total+=float(loss.detach())*len(batch)
    return total/len(y)


def predict(model,scaled_x,device,batch_size):
    model.eval()
    with torch.no_grad():
        chunks=[]
        for offset in range(0,len(scaled_x),batch_size):
            batch=torch.as_tensor(scaled_x[offset:offset+batch_size],dtype=torch.float32,device=device)
            chunks.append(torch.sigmoid(model(batch).flatten()).cpu().numpy())
    score=np.concatenate(chunks)
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite prediction')
    return score


def fit_fold(x,y,params,strategy,seed,config,device):
    # Choose epochs inside the outer training fold, then refit on every row
    # of that fold. Neither the outer validation nor threshold/test rows enter.
    fit,stop=train_test_split(np.arange(len(y)),test_size=config['early_stop_fraction'],
        stratify=y,random_state=seed)
    scaler=StandardScaler().fit(x[fit])
    xs=torch.as_tensor(scaler.transform(x[fit]),dtype=torch.float32,device=device)
    ys=torch.as_tensor(y[fit],dtype=torch.float32,device=device)
    stop_x=scaler.transform(x[stop])
    seed_everything(seed)
    model=new_model(x.shape[1],params['hidden'],device)
    optimizer=torch.optim.Adam(model.parameters(),lr=params['lr'],weight_decay=config['weight_decay'])
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        positive_weight(y[fit],strategy),dtype=torch.float32,device=device))
    best=-1.
    best_epoch=1
    patience_reference=-1.
    stale=0
    history=[]
    for epoch in range(1,config['max_epochs']+1):
        loss=train_epoch(model,xs,ys,optimizer,criterion,config['batch_size'])
        score=predict(model,stop_x,device,config['batch_size'])
        ap=float(average_precision_score(y[stop],score))
        history.append({'epoch':epoch,'loss':loss,'early_stop_ap':ap})
        if ap>best:
            best=ap
            best_epoch=epoch
        if ap>patience_reference+config['min_delta']:
            patience_reference=ap
            stale=0
        else:
            stale+=1
        if stale>=config['patience']:
            break
    del xs,ys,model,optimizer
    seed_everything(seed)
    scaler=StandardScaler().fit(x)
    xs=torch.as_tensor(scaler.transform(x),dtype=torch.float32,device=device)
    ys=torch.as_tensor(y,dtype=torch.float32,device=device)
    model=new_model(x.shape[1],params['hidden'],device)
    optimizer=torch.optim.Adam(model.parameters(),lr=params['lr'],weight_decay=config['weight_decay'])
    weight=positive_weight(y,strategy)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,dtype=torch.float32,device=device))
    for _ in range(best_epoch):
        train_epoch(model,xs,ys,optimizer,criterion,config['batch_size'])
    return model,scaler,{'best_epoch':best_epoch,'early_stop_best_ap':best,
        'inner_fit_rows':len(fit),'inner_stop_rows':len(stop),'refit_rows':len(y),
        'pos_weight_refit':weight,'history':history}


def run_oof(tag,params,strategy,seed,x,y,ids,folds,config,device,out):
    record=out/f'{tag}.json'
    if record.exists():
        cached=json.loads(record.read_text())
        assert cached['params']==params and cached['strategy']==strategy and cached['seed']==seed
        p=pd.read_csv(out/f'{tag}_predictions.csv')
        assert np.array_equal(p.source_row.to_numpy(),ids) and len(p)==len(y)
        return cached
    begin=time.perf_counter()
    scores=np.empty(len(y),dtype=float)
    fold_ids=np.empty(len(y),dtype=int)
    records=[]
    for i,(train,valid) in enumerate(folds):
        print(f'{tag} fold={i+1}/{len(folds)}',flush=True)
        model,scaler,info=fit_fold(x[train],y[train],params,strategy,seed+i,config,device)
        scores[valid]=predict(model,scaler.transform(x[valid]),device,config['batch_size'])
        fold_ids[valid]=i
        info['outer_train_rows']=len(train)
        info['outer_valid_rows']=len(valid)
        info['outer_ap']=float(average_precision_score(y[valid],scores[valid]))
        benchmark.save_json(out/f'{tag}_fold{i}_history.json',info)
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
            'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
            'params':params,'strategy':strategy,'seed':seed+i,
            'epochs':info['best_epoch']},out/f'{tag}_fold{i}.pt')
        records.append({k:v for k,v in info.items() if k!='history'})
        del model
        if device.type=='cuda':
            torch.cuda.empty_cache()
    row={'tag':tag,'params':params,'strategy':strategy,'seed':seed,
        'split':'train_oof','elapsed_seconds':time.perf_counter()-begin,
        'folds':records,'mean_fold_ap':float(np.mean([r['outer_ap'] for r in records])),
        **benchmark.metrics(y,scores,.5)}
    pd.DataFrame({'source_row':ids,'label':y,'fold':fold_ids,'score':scores}).to_csv(
        out/f'{tag}_predictions.csv',index=False)
    benchmark.save_json(record,row)
    return row


def main():
    args=io.common_parser(__doc__).parse_args()
    config=json.loads(Path(args.config).read_text())
    out,metadata,done=io.start_run(args,config,[__file__,io.__file__,benchmark.__file__])
    if done:
        print('Already complete:',out)
        return
    try:
        device=torch.device(config['device'])
        if device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; do not silently change experiment device')
        torch.set_num_threads(8)
        metadata.update(torch_version=torch.__version__,device=str(device),
            gpu_name=torch.cuda.get_device_name(0) if device.type=='cuda' else None)
        x,y,ids,data=io.training_data(args,config)
        metadata['data']=data
        folds=list(StratifiedKFold(n_splits=config['cv_folds'],shuffle=True,
            random_state=config['cv_seed']).split(x,y))
        candidates=[]
        for i,params in enumerate(config['candidates']):
            candidates.append(run_oof(f'tune{i}',params,'none',config['selection_seed'],
                x,y,ids,folds,config,device,out))
        best=max(candidates,key=lambda r:r['mean_fold_ap'])
        benchmark.save_json(out/'selected_params.json',{'params':best['params'],
            'cv_ap':best['mean_fold_ap'],'selection_only':True,
            'early_stop':'inner AP followed by full outer-fold refit at selected epoch'})
        rows=[]
        costs=[]
        for seed in config['model_seeds']:
            for strategy in config['weight_strategies']:
                row=run_oof(f'mlp_{strategy}_{seed}',best['params'],strategy,seed,
                    x,y,ids,folds,config,device,out)
                rows.append(row)
                for ratio in config['fn_costs']:
                    costs.append({'model':'mlp','seed':seed,'strategy':strategy,
                        'fn_cost':ratio,'fp_cost':1,'threshold':.5,'split':'train_oof',
                        'total_cost':row['fp']+ratio*row['fn'],
                        'mean_cost':(row['fp']+ratio*row['fn'])/len(y)})
                pd.DataFrame([{k:v for k,v in r.items() if k not in {'folds','params'}}
                    for r in rows]).to_csv(out/'metrics.csv',index=False)
                pd.DataFrame(costs).to_csv(out/'costs.csv',index=False)
        assert len(rows)==len(config['model_seeds'])*len(config['weight_strategies'])
        metadata.update(evaluation_scope='training_oof_selected_architecture',
            note='Architecture selected on same training CV; final holdout evaluation pending')
        io.finish_run(out,metadata)
        print('Neural comparison complete:',out,flush=True)
    except Exception as exc:
        io.finish_run(out,metadata,exc)
        raise


if __name__=='__main__':
    main()
