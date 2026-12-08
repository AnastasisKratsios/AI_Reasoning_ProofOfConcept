#!/usr/bin/env python3
"""Plot/tabulate the three models on exactly 30 unique held-out graphs per k."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from triangle_nn import ExactTriangleMLP, load_trained
from triangle_nn.data import make_dataset, topology_keys, triangle_counts

COLORS={"NAR":"#006400","MLP 1x":"#C65D00","MLP 5x":"#4B0082"}
LABELS={"NAR":"NAR (constructed)","MLP 1x":"MLP (1× parameters)","MLP 5x":"MLP (5× parameters)"}


def unique_graph_sample(k,q,n,seed):
    if n%2: raise ValueError("Use an even sample size for exact class balance")
    x,c=make_dataset(k,q,max(512,16*n),seed,split=2)
    picked=[]; seen=set(); number=[0,0]
    for i in range(len(x)):
        key=np.packbits(x[i]>=.5).tobytes(); label=int(c[i]>0)
        if key not in seen and number[label]<n//2:
            seen.add(key); picked.append(i); number[label]+=1
    if number!=[n//2,n//2]: raise RuntimeError("Insufficient unique sampled graphs")
    rng=np.random.default_rng(seed+1)
    chosen=rng.permutation(picked)
    return x[chosen],c[chosen]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("calibrated_results"))
    p.add_argument("--out",type=Path,default=Path("relative_results"))
    p.add_argument("--n-graphs",type=int,default=30)
    p.add_argument("--sample-seed",type=int,default=817233)
    args=p.parse_args()
    config=json.loads((args.results/"config.json").read_text())
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    records=[]; metrics=[]; graph_rows=[]; audits=[]
    for k in config["ks"]:
        x,counts=unique_graph_sample(k,config["q"],args.n_graphs,args.sample_seed+97*k)
        train_data=np.load(args.results/"datasets"/f"k{k}_q{config['q']}.npz")
        keys=topology_keys(x)
        assert len(keys)==args.n_graphs
        assert not keys & topology_keys(train_data["train_x"])
        assert not keys & topology_keys(train_data["validation_x"])
        np.testing.assert_array_equal(counts,triangle_counts(x,k))
        assert counts.sum()>0
        np.savez_compressed(args.out/f"graphs_k{k}.npz",x=x,triangle_count=counts)
        audits.append({"k":k,"graphs":len(x),"unique_topologies":len(keys),"positives":int((counts>0).sum()),
                       "total_triangles":int(counts.sum()),"train_overlap":0,"validation_overlap":0})
        for i,(row,truth) in enumerate(zip(x,counts)):
            graph_rows.append({"k":k,"graph_id":i,"true_count":int(truth),"true_detection":int(truth>0),
                               "edge_scores":json.dumps(row.tolist()),"edges":int((row>=.5).sum())})
        for task in ["count","detect"]:
            target=counts if task=="count" else (counts>0).astype(int)
            models=[("NAR",-1,ExactTriangleMLP(k,config["q"],task))]
            for multiplier in [1,5]:
                for seed in config["seeds"]:
                    model,meta=load_trained(args.results/"checkpoints"/f"k{k}_{task}_{multiplier}x_seed{seed}.pt")
                    models.append((f"MLP {multiplier}x",seed,model))
            for name,seed,model in models:
                with torch.no_grad(): prediction=model(torch.from_numpy(x)).numpy()
                rel=float(np.abs(prediction-target).sum()/np.abs(target).sum())
                accuracy=float(np.mean((prediction>=.5)==(counts>0))) if task=="detect" else float(np.mean(np.rint(prediction)==counts))
                metrics.append({"k":k,"task":task,"model":name,"seed":seed,"n_graphs":len(x),
                    "true_target_sum":int(target.sum()),"relative_l1_error":rel,"relative_accuracy_percent":100*(1-rel),
                    "relative_error_percent":100*rel,"ordinary_accuracy_percent":100*accuracy,
                    "mae":float(np.abs(prediction-target).mean()),"parameters":model.parameter_count})
                if name=="NAR": assert rel==0
                for i,(truth,estimate) in enumerate(zip(target,prediction)):
                    records.append({"k":k,"graph_id":i,"task":task,"model":name,"seed":seed,
                                    "truth":int(truth),"prediction":float(estimate),"absolute_error":float(abs(estimate-truth))})
    pd.DataFrame(graph_rows).to_csv(args.out/"sampled_graphs.csv",index=False)
    pd.DataFrame(records).to_csv(args.out/"per_graph_predictions.csv",index=False)
    df=pd.DataFrame(metrics); df.to_csv(args.out/"metrics_by_seed.csv",index=False)
    summary=[]
    for (k,task,model),g in df.groupby(["k","task","model"]):
        row={"k":k,"task":task,"model":model,"graphs":int(g.n_graphs.iloc[0]),"true_target_sum":int(g.true_target_sum.iloc[0]),"training_seeds":len(g)}
        for m in ["relative_error_percent","relative_accuracy_percent","ordinary_accuracy_percent","mae"]:
            row[m+"_mean"]=g[m].mean(); row[m+"_std"]=g[m].std(ddof=1) if len(g)>1 else 0.
        summary.append(row)
    summary=pd.DataFrame(summary); summary.to_csv(args.out/"summary.csv",index=False)
    manifest={"ks":config["ks"],"q":config["q"],"n_graphs_per_k":args.n_graphs,"sampling_seed":args.sample_seed,
              "training_seeds":config["seeds"],"initialization":config.get("initialization","kaiming"),
              "colors":COLORS,"relative_error":"sum_i |prediction_i-truth_i| / sum_i |truth_i|",
              "relative_accuracy_percent":"100 * (1-relative_error); not clipped; not exact-count success rate",
              "aggregation":"compute each trained seed separately on identical graphs; average metrics, not predictions",
              "sample_design":"15 triangle-free and 15 containing triangles; 30 unique held-out labeled graph topologies",
              "scope":"exploratory synthetic test; error bars are training-seed SD, not uncertainty from graph sampling",
              "audit":audits}
    (args.out/"protocol.json").write_text(json.dumps(manifest,indent=2))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"white","savefig.facecolor":"white","text.color":"#213126","axes.labelcolor":"#213126"})
    figures=[]
    definitions=[("count","relative_error_percent","Relative triangle-count error","Relative error (%)","relative_errors_30_graphs"),
                 ("count","relative_accuracy_percent","Relative triangle-count accuracy","Relative accuracy (%)","relative_accuracy_30_graphs"),
                 ("detect","ordinary_accuracy_percent","Triangle detection accuracy","Correct detection (%)","detection_accuracy_30_graphs")]
    for task,metric,title,ylabel,basename in definitions:
        fig,ax=plt.subplots(figsize=(8.1,5.0))
        fig.subplots_adjust(left=.12,right=.97,bottom=.23,top=.83)
        for name in COLORS:
            g=summary[(summary.task==task)&(summary.model==name)].sort_values("k")
            ax.errorbar(g.k,g[metric+"_mean"],yerr=g[metric+"_std"],label=LABELS[name],color=COLORS[name],
                        marker={"NAR":"o","MLP 1x":"s","MLP 5x":"^"}[name],lw=2.3,ms=6,capsize=4,elinewidth=1.4)
        ax.set_xlabel("Number of vertices, k"); ax.set_ylabel(ylabel); ax.set_xticks(config["ks"])
        ax.grid(axis="y",color="#e0e5e0"); ax.set_axisbelow(True)
        if metric=="relative_error_percent": ax.set_ylim(bottom=-2)
        if metric=="ordinary_accuracy_percent": ax.set_ylim(-2,104)
        if metric=="relative_accuracy_percent":
            lower=min(0,float((summary[(summary.task==task)][metric+"_mean"]-summary[(summary.task==task)][metric+"_std"]).min())-2)
            ax.set_ylim(lower,104)
        ax.legend(frameon=False,fontsize=10,loc="best")
        fig.suptitle(title,fontsize=18,fontweight="bold",y=.97)
        fig.text(.5,.89,f"{args.n_graphs} graphs per k · q={config['q']}",ha="center",fontsize=11,color="#617064")
        foot=(f"Same {args.n_graphs} unique held-out graphs for all models at each k; {args.n_graphs//2} without and {args.n_graphs//2} with triangles.\n"
              f"Mean ± SD across {len(config['seeds'])} training seeds. NAR uses the constructed {'counter' if task=='count' else 'detector'}.")
        fig.text(.5,.055,foot,ha="center",fontsize=8.5,color="#617064",linespacing=1.6)
        fig.savefig(args.out/f"{basename}.png",dpi=220)
        fig.savefig(args.out/f"{basename}.pdf")
        fig.savefig(args.out/f"{basename}.svg")
        figures.append(fig)
    def result(k,name,metric="relative_accuracy_percent",task="count"):
        return summary[(summary.k==k)&(summary.model==name)&(summary.task==task)].iloc[0]
    def formatted(k,name,metric="relative_accuracy_percent",task="count",latex=False):
        r=result(k,name,metric,task)
        if name=="NAR": return f"{r[metric+'_mean']:.1f}"
        pm=" \\pm " if latex else " ± "
        return f"{r[metric+'_mean']:.1f}{pm}{r[metric+'_std']:.1f}"
    table=[]
    for k in config["ks"]:
        row={"k":k,"graphs":args.n_graphs,"total_triangles":next(a["total_triangles"] for a in audits if a["k"]==k)}
        for name in COLORS:
            r=result(k,name)
            row[name+" relative accuracy (%)"]=r.relative_accuracy_percent_mean
            row[name+" relative accuracy SD (%)"]=r.relative_accuracy_percent_std
            row[name+" relative error (%)"]=r.relative_error_percent_mean
            row[name+" detection accuracy (%)"]=result(k,name,task="detect").ordinary_accuracy_percent_mean
        table.append(row)
    pd.DataFrame(table).to_csv(args.out/"relative_accuracy_table.csv",index=False)
    md=["# Comparison on 30 graphs per graph size","",
        "The constructed NAR detector and counter are exact on every sampled finite-grid input. MLP 1× and MLP 5× are independently trained with Adam; the reported curves average three seeds, not an ensemble of predictions.","",
        "For triangle counts, the relative error and the requested relative-accuracy score are", "",
        "$$E_{\\mathrm{rel}}=\\frac{\\sum_{i=1}^{30}|\\widehat C(G_i)-C(G_i)|}{\\sum_{i=1}^{30}C(G_i)},\\qquad A_{\\mathrm{rel}}=100(1-E_{\\mathrm{rel}})\\%. $$","",
        "The denominator is positive because each sample has 15 graphs containing triangles and 15 without. Individual zero-count graphs still contribute their prediction error to the numerator. This is a batch-normalized error, not the mean of undefined per-graph relative errors at zero. The accuracy score is not the proportion of exactly correct counts and is not clipped if negative.","",
        "## Relative triangle-count accuracy (%)","", "| k | Graphs | NAR | MLP 1× | MLP 5× |","|---:|---:|---:|---:|---:|"]
    for k in config["ks"]:
        md.append(f"| {k} | {args.n_graphs} | {formatted(k,'NAR')} | {formatted(k,'MLP 1x')} | {formatted(k,'MLP 5x')} |")
    md += ["","Values are mean ± sample SD across the three training seeds. These error bars do not describe uncertainty from sampling only 30 graphs.","",
           "## Relative triangle-count error (%)","", "| k | NAR | MLP 1× | MLP 5× |","|---:|---:|---:|---:|"]
    for k in config["ks"]:
        md.append(f"| {k} | {formatted(k,'NAR','relative_error_percent')} | {formatted(k,'MLP 1x','relative_error_percent')} | {formatted(k,'MLP 5x','relative_error_percent')} |")
    md += ["","## Detection accuracy (%)","", "Detection is the original corollary's target. Here accuracy means the ordinary fraction of correct 0/1 decisions, using output ≥1/2.","",
           "| k | NAR | MLP 1× | MLP 5× |","|---:|---:|---:|---:|"]
    for k in config["ks"]:
        md.append(f"| {k} | {formatted(k,'NAR','ordinary_accuracy_percent','detect')} | {formatted(k,'MLP 1x','ordinary_accuracy_percent','detect')} | {formatted(k,'MLP 5x','ordinary_accuracy_percent','detect')} |")
    md += ["","## Protocol","",
           f"Graph sizes: {config['ks']}; precision q={config['q']}; training seeds {config['seeds']}. Each size uses 30 distinct labeled graph topologies, drawn with a fixed recorded seed and excluded from training and validation by topology. All three model types and seeds receive identical score vectors. Score assignment and balanced density-mixture sampling match the main benchmark.","",
           "Counting uses the four-hidden-layer sum-readout extension of the construction. Detector/counter baselines match their respective constructed model's hidden shapes, with exactly 1× or 5× as many trainable scalars. The calibrated initialization uses training inputs only; no models are selected using these 30-graph results. The original Kaiming pilot is retained separately.","",
           "Colors: NAR dark green (#006400), MLP 1× dark orange (#C65D00), MLP 5× dark purple (#4B0082).", "",
           "See per_graph_predictions.csv for every target and prediction, sampled_graphs.csv/graphs_k*.npz for the actual inputs, metrics_by_seed.csv for each fitted model, and protocol.json for the sampling and split audit.","",
           "```bash","python relative_comparison.py --results calibrated_results --out relative_rerun","```","",
           "The samples are small and synthetic; this is an exploratory comparison, not a lower bound for Adam or a claim of an optimal baseline."]
    (args.out/"relative_results.md").write_text("\n".join(md)+"\n")
    tex=[r"% Requires \usepackage{booktabs}",r"\begin{table}[t]",r"\centering\small",r"\begin{tabular}{rccc}",r"\toprule",r"$k$ & NAR & MLP ($1\times$) & MLP ($5\times$) \\",r"\midrule"]
    for k in config["ks"]:
        tex.append(str(k)+" & $"+formatted(k,"NAR",latex=True)+"$ & $"+formatted(k,"MLP 1x",latex=True)+"$ & $"+formatted(k,"MLP 5x",latex=True)+r"$ \\")
    tex += [r"\bottomrule",r"\end{tabular}",r"\caption{Relative triangle-count accuracy $100(1-E_{\mathrm{rel}})$, in percent, on 30 distinct held-out graphs per $k$, where $E_{\mathrm{rel}}=\sum_i|\widehat C_i-C_i|/\sum_i C_i$. Each sample contains 15 triangle-free graphs and 15 graphs containing triangles. Learned-model entries are means $\pm$ standard deviations over three training seeds, evaluated on identical inputs. The constructed NAR counter uses the sum-readout extension; $q=4$.}",r"\label{tab:triangle_relative_accuracy}",r"\end{table}"]
    (args.out/"relative_accuracy_table.tex").write_text("\n".join(tex)+"\n")
    page=plt.figure(figsize=(11.7,8.3))
    page.text(.07,.91,"Relative accuracy on 30 graphs per k",fontsize=22,fontweight="bold")
    page.text(.07,.84,"NAR: exact constructed counter. MLP baselines: Adam, 1× and 5× coefficient budgets.",fontsize=11)
    page.text(.07,.79,r"Relative accuracy = $100\left(1-\frac{\sum_i|\widehat C_i-C_i|}{\sum_i C_i}\right)$%",fontsize=15)
    ax=page.add_axes([.08,.32,.84,.40]);ax.axis("off")
    rows=[[str(k),str(args.n_graphs),formatted(k,"NAR"),formatted(k,"MLP 1x"),formatted(k,"MLP 5x")] for k in config["ks"]]
    tab=ax.table(cellText=rows,colLabels=["k","Graphs","NAR (%)","MLP 1× (%)","MLP 5× (%)"],loc="center",cellLoc="center")
    tab.auto_set_font_size(False);tab.set_fontsize(12);tab.scale(1,2.2)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#dfe5df");cell.set_facecolor("#f0f4ef" if r==0 else "white")
        if c>=2:cell.get_text().set_color(list(COLORS.values())[c-2])
        if r==0:cell.get_text().set_weight("bold")
    page.text(.08,.25,"Mean ± SD across three training seeds; all models see the same 30 graphs at each k.\n"
              "Samples contain 15 triangle-free graphs and 15 graphs with triangles; q=4.\n"
              "This normalized count score differs from exact-count accuracy and can be negative.\n"
              "The following pages show relative count error, relative count accuracy, and detection accuracy.",
              fontsize=11,linespacing=1.6,va="top")
    with PdfPages(args.out/"triangle_relative_comparison.pdf") as pdf:
        pdf.savefig(page)
        for fig in figures:pdf.savefig(fig)
    plt.close("all")
    print(pd.DataFrame(table).to_string(index=False))


if __name__=="__main__":main()
