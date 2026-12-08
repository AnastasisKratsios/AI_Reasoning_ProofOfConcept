#!/usr/bin/env python3
"""Reproduce the exact-vs-Adam triangle experiment. Run from this directory."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from triangle_nn.models import ExactTriangleMLP, BudgetMatchedMLP
from triangle_nn.data import (make_dataset, graph_to_scores, triangle_counts,
                             topology_keys, diagnostic_graphs)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path,"w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def evaluate_metrics(prediction, counts, task):
    target = (counts>0).astype(float) if task=="detect" else counts.astype(float)
    error = prediction-target
    result = {"n":len(counts), "positive_fraction":float(np.mean(counts>0)),
              "target_mean":float(target.mean()), "mae":float(np.mean(np.abs(error))),
              "rmse":float(np.sqrt(np.mean(error**2))), "max_abs_error":float(np.max(np.abs(error)))}
    predicted_label = prediction >= .5
    true_label = counts>0
    result["classification_error"] = float(np.mean(predicted_label!=true_label))
    recalls = [np.mean(predicted_label[true_label==v]==v) for v in (False,True) if np.any(true_label==v)]
    result["balanced_accuracy"] = float(np.mean(recalls))
    if task=="count":
        result["rounded_count_accuracy"] = float(np.mean(np.rint(prediction)==counts))
        result["negative_prediction_fraction"] = float(np.mean(prediction<0))
    return result


@torch.no_grad()
def predict(model, x, device, task, learned=False):
    model.eval()
    parts = []
    for start in range(0,len(x),1024):
        values = model(torch.from_numpy(x[start:start+1024]).to(device))
        parts.append(values.cpu().numpy())
    return np.concatenate(parts)


@torch.no_grad()
def calibrate_initialization(model, x):
    """Label-free, per-neuron activation calibration on training inputs.

    Center only biases already in the budget, revive a fully inactive row by
    flipping its weight signs, and scale each hidden activation to unit sample
    standard deviation. All coefficients remain independently trainable. No
    exact model coefficient, label, validation input or test input is used.
    """
    stats=[]
    for li,layer in enumerate(model.layers[:-1]):
        pre=layer(x)
        if layer.bias.numel():
            layer.bias.sub_(pre.mean(0)[layer.bias_rows])
            pre=layer(x)
        inactive=pre.amax(0)<=0
        if inactive.any():
            signs=torch.where(inactive,-1.,1.)
            layer.weight.mul_(signs[layer.rows])
            layer.bias.mul_(signs[layer.bias_rows])
            pre=layer(x)
        activations=F.relu(pre)
        std=activations.std(0)
        # Rows receiving constant inputs are left finite, not given uncounted
        # connections or bias coefficients. Their number is reported.
        scale=torch.where(std>1e-6,1/std,torch.ones_like(std)).clamp(max=100)
        layer.weight.mul_(scale[layer.rows])
        layer.bias.mul_(scale[layer.bias_rows])
        x=F.relu(layer(x))
        stats.append({"layer":li,"constant_neurons":int((x.std(0)<=1e-6).sum()),
                      "total_neurons":layer.out_features})
    # Both specified targets are nonnegative. Random positive readout weights
    # avoid killing a final one-neuron ReLU while learning a negative readout.
    last=model.layers[-1]
    last.weight.abs_()
    output=last(x)
    norm=max(1.,float(output.square().mean().sqrt()))
    last.weight.div_(norm); last.bias.div_(norm)
    return stats


def train(exact, multiplier, seed, training, validation, args, checkpoint):
    xtr, ctr = training; xv, cv = validation
    task = exact.task
    ytr = (ctr>0).astype(np.float32) if task=="detect" else ctr.astype(np.float32)
    yv = (cv>0).astype(np.float32) if task=="detect" else cv.astype(np.float32)
    tx, ty = torch.from_numpy(xtr).to(args.device),torch.from_numpy(ytr).to(args.device)
    vx, vy = torch.from_numpy(xv).to(args.device),torch.from_numpy(yv).to(args.device)
    torch.manual_seed(seed)
    # Deep narrow ReLU networks can be constant at initialization. Reject only
    # those globally dead starts, using TRAINING inputs and no labels.
    for attempt in range(100):
        init_seed = seed + 100003*attempt
        model = BudgetMatchedMLP(exact,multiplier,init_seed).to(args.device)
        calibration = calibrate_initialization(model,tx[:min(256,len(tx))]) if args.initialization=="calibrated" else []
        with torch.no_grad():
            std = float(model(tx[:min(256,len(tx))]).std().item())
        if np.isfinite(std) and std>1e-6:
            break
    else:
        raise RuntimeError("Could not find a nonconstant initialization")
    optimizer = torch.optim.Adam(model.parameters(),lr=args.lr)
    # Normalize count MSE by a training-only constant, preserving its minimizer.
    scale = max(1.,float(np.std(ytr))) if task=="count" else 1.
    def loss_fn(pred,target):
        # Both networks approximate the stated scalar target directly. In
        # particular, no sigmoid is added to the ordinary ReLU MLP. Detection
        # decisions use the same 1/2 cutoff as a fitted 0/1-valued regressor.
        return F.mse_loss(pred/scale,target/scale)
    generator = torch.Generator().manual_seed(seed+23)
    history, best_loss, best_epoch, best_state = [],float("inf"),0,None
    started = time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train()
        permutation = torch.randperm(len(tx),generator=generator).to(args.device)
        total = 0.
        for ids in permutation.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(tx[ids]),ty[ids])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: k={exact.k}, task={task}, seed={seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            total += float(loss.item())*len(ids)
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(model(vx),vy).item())
        history.append({"epoch":epoch,"train_loss":total/len(tx),"validation_loss":validation_loss})
        if validation_loss < best_loss - 1e-7:
            best_loss,best_epoch = validation_loss,epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    meta = {"k":exact.k,"q":exact.q,"task":task,"multiplier":multiplier,"seed":seed,
            "initialization_seed":init_seed,"initialization_attempts":attempt+1,
            "initialization":args.initialization,"activation_calibration":calibration,
            "initial_output_std":std,"parameter_count":model.parameter_count,
            "final_nonzero_count":model.nonzero_count,"hidden_widths":model.hidden_widths,
            "best_epoch":best_epoch,"epochs_run":len(history),"best_validation_loss":best_loss,
            "training_seconds":time.perf_counter()-started,"count_loss_scale":scale}
    torch.save({"metadata":meta,"state_dict":best_state},checkpoint)
    return model,meta,history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks",nargs="+",type=int,default=[6,8,10,12,14,16])
    parser.add_argument("--q",type=int,default=4)
    parser.add_argument("--seeds",nargs="+",type=int,default=[17,29,43])
    parser.add_argument("--multipliers",nargs="+",type=float,default=[1,5])
    parser.add_argument("--tasks",nargs="+",choices=["detect","count"],default=["detect","count"])
    parser.add_argument("--train-size",type=int,default=4096)
    parser.add_argument("--validation-size",type=int,default=1024)
    parser.add_argument("--test-size",type=int,default=2048)
    parser.add_argument("--epochs",type=int,default=80)
    parser.add_argument("--patience",type=int,default=15)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--lr",type=float,default=1e-3)
    parser.add_argument("--initialization",choices=["calibrated","kaiming"],default="calibrated")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--out",type=Path,default=Path("results"))
    args = parser.parse_args()
    if min(args.ks)<6:
        parser.error("Benchmark defaults require k>=6 (5x may not fit smaller architectures); exact models support k>=3")
    if min(args.train_size,args.validation_size,args.test_size,args.epochs,args.patience,args.batch_size)<1:
        parser.error("Dataset sizes and training iteration arguments must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"config.json").exists():
        parser.error("Output already contains a run. Choose a new --out directory to preserve existing results.")
    for name in ("checkpoints","datasets","predictions"):
        (args.out/name).mkdir(exist_ok=True)
    config = vars(args).copy(); config["out"] = str(args.out)
    config["environment"] = {"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
                              "platform":platform.platform(),"cuda_available":torch.cuda.is_available()}
    config["data_seed"] = 20261208
    config["split"] = "labeled-topology hash: 70% train / 15% validation / 15% test"
    (args.out/"config.json").write_text(json.dumps(config,indent=2))
    all_metrics,all_history,architectures,split_audits,examples,run_metadata = [],[],[],[],[],[]
    started = time.perf_counter()
    for k in args.ks:
        datasets = [make_dataset(k,args.q,n,20261208+k*101+split,split) for split,n in enumerate(
            [args.train_size,args.validation_size,args.test_size])]
        sets = [topology_keys(x) for x,c in datasets]
        intersections = [len(sets[a]&sets[b]) for a,b in [(0,1),(0,2),(1,2)]]
        assert intersections == [0,0,0]
        split_audits.append({"k":k,"unique_topologies":[len(s) for s in sets],"pairwise_topology_overlaps":intersections})
        saved = {}
        for name,(x,c) in zip(["train","validation","test"],datasets):
            saved[f"{name}_x"],saved[f"{name}_count"] = x,c
        np.savez_compressed(args.out/"datasets"/f"k{k}_q{args.q}.npz",**saved)
        tx,tc = datasets[2]
        rng = np.random.default_rng(311+k)
        named,bits = diagnostic_graphs(k)
        ex = graph_to_scores(bits,args.q,rng)
        ec = triangle_counts(ex,k)
        er_bits = np.concatenate([rng.random((256,k*(k-1)//2))<p for p in [.05,.15,.3,.5,.8]])
        er_x = graph_to_scores(er_bits,args.q,rng)
        er_c = triangle_counts(er_x,k)
        suites = {"heldout_grid":(tx,tc),
                  "heldout_boolean":(graph_to_scores(tx>=.5,args.q,rng,"boolean"),tc),
                  "heldout_boundary":(graph_to_scores(tx>=.5,args.q,rng,"boundary"),tc),
                  "er_density_shift_diagnostic":(er_x,er_c),"named_graphs_diagnostic":(ex,ec)}
        np.savez_compressed(args.out/"datasets"/f"k{k}_diagnostics.npz",
                            er_x=er_x,er_count=er_c,named_x=ex,named_count=ec,names=np.array(named))
        for task in args.tasks:
            exact = ExactTriangleMLP(k,args.q,task).to(args.device)
            architecture = exact.architecture(); architectures.append(architecture)
            print(json.dumps({"event":"architecture",**architecture}),flush=True)
            for suite,(x,c) in suites.items():
                p = predict(exact,x,args.device,task)
                metric = evaluate_metrics(p,c,task)
                assert metric["max_abs_error"]==0, (k,task,suite,metric)
                all_metrics.append({"k":k,"q":args.q,"task":task,"model":"exact","multiplier":0,"seed":-1,
                                    "suite":suite,"parameters":exact.parameter_count,**metric})
                if suite=="named_graphs_diagnostic":
                    for name,count,value in zip(named,c,p):
                        examples.append({"k":k,"task":task,"graph":name,"count":int(count),"detected":int(count>0),
                                         "model":"exact","multiplier":0,"seed":-1,"prediction":float(value)})
            for multiplier in args.multipliers:
                for seed in args.seeds:
                    tag = f"k{k}_{task}_{multiplier:g}x_seed{seed}"
                    model,meta,history = train(exact,multiplier,seed,datasets[0],datasets[1],args,
                                                args.out/"checkpoints"/f"{tag}.pt")
                    run_metadata.append(meta)
                    all_history.extend({"k":k,"task":task,"multiplier":multiplier,"seed":seed,**h} for h in history)
                    preds = {}
                    for suite,(x,c) in suites.items():
                        p = predict(model,x,args.device,task,learned=True)
                        metric = evaluate_metrics(p,c,task)
                        row = {"k":k,"q":args.q,"task":task,"model":"adam","multiplier":multiplier,"seed":seed,
                               "suite":suite,"parameters":model.parameter_count,**metric,
                               "best_epoch":meta["best_epoch"],"epochs_run":meta["epochs_run"]}
                        all_metrics.append(row)
                        preds[suite]=p
                        if suite=="heldout_grid":
                            print(json.dumps({"event":"run_finished",**row,"seconds":round(meta["training_seconds"],2),
                                              "initializations":meta["initialization_attempts"]}),flush=True)
                        if suite=="named_graphs_diagnostic":
                            for name,count,value in zip(named,c,p):
                                examples.append({"k":k,"task":task,"graph":name,"count":int(count),"detected":int(count>0),
                                    "model":"adam","multiplier":multiplier,"seed":seed,"prediction":float(value)})
                    # Training error at the same selected checkpoint helps diagnose optimization vs generalization.
                    ptrain = predict(model,datasets[0][0],args.device,task,learned=True)
                    all_metrics.append({"k":k,"q":args.q,"task":task,"model":"adam","multiplier":multiplier,"seed":seed,
                                        "suite":"training_grid","parameters":model.parameter_count,
                                        **evaluate_metrics(ptrain,datasets[0][1],task)})
                    np.savez_compressed(args.out/"predictions"/f"{tag}.npz",**preds)
                    # Checkpoint summaries after every run; a completed run never depends on stdout.
                    write_csv(args.out/"metrics.csv",all_metrics)
                    write_csv(args.out/"learning_curves.csv",all_history)
                    write_csv(args.out/"named_graph_predictions.csv",examples)
                    (args.out/"run_metadata.json").write_text(json.dumps(run_metadata,indent=2))
        (args.out/"architectures.json").write_text(json.dumps(architectures,indent=2))
        (args.out/"split_audit.json").write_text(json.dumps(split_audits,indent=2))
    config["total_elapsed_seconds"] = time.perf_counter()-started
    (args.out/"config.json").write_text(json.dumps(config,indent=2))
    print(json.dumps({"event":"completed","elapsed_seconds":config["total_elapsed_seconds"]}),flush=True)


if __name__=="__main__":
    main()
