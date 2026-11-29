#!/usr/bin/env python3
"""Generate the A3.3 figure set from frozen grouped-v2 artifacts only."""
from __future__ import annotations

import hashlib, json, math, os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = Path(os.environ.get("JCAMD_WORK_ROOT", ROOT / "work")).expanduser().resolve()
G = WORK_ROOT / "retraining/grouped_v2"
OUT = G / "final_figure_production/a3_3_2026-11-20"
FIG = OUT / "figures"
SRC = OUT / "source_data"
for p in (OUT, FIG, SRC): p.mkdir(parents=True, exist_ok=True)

SEEDS = [11, 22, 33, 44, 55]
XAI_SEEDS = [11, 22, 33]
DOMAINS = ["metals", "polymers"]
MODELS = ["GIN", "GCN"]
REPS = ["node_only", "edge_aware"]
COL = {"node_only": "#4C78A8", "edge_aware": "#E45756", "GIN": "#277DA1", "GCN": "#F8961E"}
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
                     "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150,
                     "savefig.dpi":400,"pdf.fonttype":42,"ps.fonttype":42})

used_files: set[Path] = set()
verification = []

def sha256(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()

def read_csv(p: Path, **kw): used_files.add(p); return pd.read_csv(p, **kw)
def read_parquet(p: Path, **kw): used_files.add(p); return pd.read_parquet(p, **kw)

def save(fig, stem):
    for ext in ("pdf","png"):
        fig.savefig(FIG/f"{stem}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def panel(ax, letter):
    ax.text(-.10,1.05,letter,transform=ax.transAxes,fontweight="bold",fontsize=11,va="top")

def load_predictions(rep, domain, model, seed):
    base = G/("production_training" if rep=="node_only" else "optional_reviewer_experiments/edge_aware_production")
    p=base/domain/model/f"seed_{seed:03d}/test_predictions.parquet"
    d=read_parquet(p).copy(); d["seed"]=seed; d["representation"]=rep; d["domain"]=domain; d["model"]=model
    return d

def figure1():
    fig,ax=plt.subplots(figsize=(12.4,5.8)); ax.set_xlim(0,12.4); ax.set_ylim(0,5.8); ax.axis("off")
    boxes=[(.25,3.25,1.65,1.35,"Materials data\nmetals + polymers"),(2.25,3.25,1.65,1.35,"Structure-aware\ngrouping & splits"),
           (4.25,3.25,1.75,1.35,"GIN / GCN\nnode-only + edge-aware"),(6.35,3.25,1.75,1.35,"Predictive evaluation\n5 model seeds"),
           (8.45,3.25,1.7,1.35,"Frozen XAI cohort\n240 graphs / domain"),(10.5,3.25,1.65,1.35,"GNNExplainer\n3 model × 3 XAI seeds")]
    for i,(x,y,w,h,t) in enumerate(boxes):
        fc="#EAF2F8" if i<4 else "#FFF3E6"; ec="#1F4E79" if i<4 else "#C96B00"
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.04,rounding_size=.09",fc=fc,ec=ec,lw=1.5))
        ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontweight="bold")
        if i<len(boxes)-1: ax.annotate("",(boxes[i+1][0]-.08,y+h/2),(x+w+.08,y+h/2),arrowprops=dict(arrowstyle="->",lw=1.5,color="#3A506B"))
    ax.text(6.2,5.22,"Grouped-v2 experimental and explainability workflow",ha="center",fontsize=15,fontweight="bold",color="#17324D")
    outputs=[(1.0,1.05,2.2,"Group-disjoint\nevaluation"),(3.65,1.05,2.2,"Error–concentration\nassociations"),(6.3,1.05,2.2,"Concentration, stability\n& deletion fidelity"),(8.95,1.05,2.2,"Frozen graph-level\ncase studies")]
    for x,y,w,t in outputs:
        ax.add_patch(FancyBboxPatch((x,y),w,.95,boxstyle="round,pad=.03,rounding_size=.08",fc="#EDF7ED",ec="#2E7D32",lw=1.2)); ax.text(x+w/2,y+.475,t,ha="center",va="center")
    ax.annotate("",(6.2,2.15),(6.2,3.18),arrowprops=dict(arrowstyle="->",lw=1.2,color="#667"))
    ax.text(6.2,.42,"Sensitivity analyses: leakage control • Integrated Gradients • Representation sensitivity • Tg target",ha="center",va="center",fontsize=9,color="#555")
    save(fig,"figure_01_workflow_a3_3")

def predictive_sources():
    metric_path=G/"optional_reviewer_experiments/five_seed_extension/five_seed_model_metrics.csv"
    metrics=read_csv(metric_path)
    assert set(metrics.seed)==set(SEEDS) and len(metrics)==40
    metrics.to_csv(SRC/"figure_02_five_seed_metrics.csv",index=False)
    summaries=metrics.groupby(["representation","domain","model"])[["mae","rmse","r2"]].agg(["mean","std"]).reset_index()
    summaries.columns=["_".join(x).strip("_") for x in summaries.columns]
    summaries.to_csv(SRC/"figure_02_five_seed_mean_sd.csv",index=False)
    return metrics,summaries

def figure2(metrics):
    fig,axs=plt.subplots(2,3,figsize=(11.3,6.4)); rng=np.random.default_rng(4)
    for r,domain in enumerate(DOMAINS):
      for c,metric in enumerate(["mae","rmse","r2"]):
        ax=axs[r,c]; labels=[]; x=0
        for model in MODELS:
          for rep in REPS:
            v=metrics.query("domain==@domain and model==@model and representation==@rep")[metric].to_numpy()
            ax.scatter(x+rng.normal(0,.025,len(v)),v,s=18,color=COL[rep],alpha=.68,zorder=3)
            ax.errorbar(x,v.mean(),yerr=v.std(ddof=1),fmt="o",ms=6,mfc="white",mec=COL[rep],ecolor=COL[rep],capsize=3,lw=1.4,zorder=4)
            labels.append(f"{model}\n{'Node' if rep=='node_only' else 'Edge'}"); x+=1
        ax.set_xticks(range(4),labels); ax.set_title(f"{domain.title()} — {metric.upper()}"); ax.grid(axis="y",alpha=.18)
        if metric=="r2": ax.set_ylabel("R²")
        else: ax.set_ylabel(metric.upper())
        panel(ax,chr(65+r*3+c))
    handles=[mpl.lines.Line2D([],[],marker='o',ls='',color=COL[x],label=('Node-only' if x=='node_only' else 'Edge-aware')) for x in REPS]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,-.01))
    fig.suptitle("Five-seed predictive performance (mean ± sample SD; dots are individual seeds)",fontweight="bold",y=1.01)
    fig.tight_layout(rect=(0,.04,1,1)); save(fig,"figure_02_model_performance_a3_3")

def bootstrap_and_graph_errors():
    rng=np.random.default_rng(20261120); all_graph=[]; ci_rows=[]; contrast=[]
    for domain in DOMAINS:
      split=read_parquet(G/"splits"/f"{domain}_test.parquet").rename(columns={"material_id":"graph_id","SMILES":"graph_id"})[["graph_id","group"]]
      for model in MODELS:
        rep_graph={}
        for rep in REPS:
          ds=[]
          for seed in SEEDS: ds.append(load_predictions(rep,domain,model,seed)[["graph_id","y_true","y_pred","absolute_error","seed"]])
          d=pd.concat(ds).merge(split,on="graph_id",validate="many_to_one")
          g=d.groupby(["graph_id","group"],as_index=False).agg(y_true=("y_true","first"),mean_prediction=("y_pred","mean"),mean_absolute_error=("absolute_error","mean"))
          g["representation"]=rep; g["domain"]=domain; g["model"]=model; all_graph.append(g); rep_graph[rep]=g
          # Conditional group bootstrap with the five fitted models held fixed.
          per=d.groupby("group").agg(n=("absolute_error","size"),sae=("absolute_error","sum"),sse=("y_pred",lambda x:0.0)).reset_index()
          # MAE CI is the figure-relevant conditional group interval.
          vals=[]; ngrp=len(per)
          for _ in range(10000):
            ix=rng.integers(0,ngrp,ngrp); vals.append(per.sae.to_numpy()[ix].sum()/per.n.to_numpy()[ix].sum())
          ci_rows.append(dict(domain=domain,model=model,representation=rep,metric="mae",estimate=d.absolute_error.mean(),ci95_low=np.quantile(vals,.025),ci95_high=np.quantile(vals,.975),bootstrap_replicates=10000,resampling_unit="leakage_group",model_seeds_fixed=5))
        a=rep_graph["node_only"][["graph_id","group","mean_absolute_error"]].rename(columns={"mean_absolute_error":"node"})
        b=rep_graph["edge_aware"][["graph_id","group","mean_absolute_error"]].rename(columns={"mean_absolute_error":"edge"})
        q=a.merge(b,on=["graph_id","group"],validate="one_to_one"); per=q.assign(diff=q.edge-q.node).groupby("group").agg(n=("diff","size"),sd=("diff","sum")).reset_index()
        vals=[]; ngrp=len(per)
        for _ in range(10000):
          ix=rng.integers(0,ngrp,ngrp); vals.append(per.sd.to_numpy()[ix].sum()/per.n.to_numpy()[ix].sum())
        contrast.append(dict(domain=domain,model=model,contrast="edge_aware_minus_node_only_mae",estimate=q.edge.mean()-q.node.mean(),ci98_75_low=np.quantile(vals,.00625),ci98_75_high=np.quantile(vals,.99375),bootstrap_replicates=10000,resampling_unit="leakage_group",bonferroni_family=4))
    graph=pd.concat(all_graph,ignore_index=True); graph.to_parquet(SRC/"figure_03_five_seed_graph_errors.parquet",index=False)
    pd.DataFrame(ci_rows).to_csv(SRC/"figure_02_conditional_group_bootstrap_mae.csv",index=False)
    pd.DataFrame(contrast).to_csv(SRC/"figure_02_bonferroni_mae_contrasts.csv",index=False)
    return graph

def figure3(graph):
    fig,axs=plt.subplots(1,2,figsize=(10.7,4.4))
    for ax,domain,letter in zip(axs,DOMAINS,"AB"):
      vals=[]; labels=[]; colors=[]
      for model in MODELS:
       for rep in REPS:
        vals.append(graph.query("domain==@domain and model==@model and representation==@rep").mean_absolute_error.to_numpy())
        labels.append(f"{model}\n{'Node' if rep=='node_only' else 'Edge'}"); colors.append(COL[rep])
      bp=ax.boxplot(vals,showfliers=False,patch_artist=True,whis=(5,95),medianprops=dict(color="#222",lw=1.2))
      for b,c in zip(bp["boxes"],colors): b.set_facecolor(c); b.set_alpha(.58)
      ax.set_xticks(range(1,5),labels); ax.set_yscale("log"); ax.set_ylabel("Five-seed mean absolute error (log scale)"); ax.set_title(domain.title()); ax.grid(axis="y",alpha=.18); panel(ax,letter)
    fig.suptitle("Graph-level predictive error distributions",fontweight="bold")
    fig.tight_layout(); save(fig,"figure_03_error_distributions_a3_3")

def figure4():
    p=G/"xai/final_error_xai/final_graph_level_analysis_table.csv"; d=read_csv(p)
    a=read_csv(G/"xai/final_error_xai/error_xai_associations.csv")
    d.to_csv(SRC/"figure_04_graph_level_data.csv",index=False); a.to_csv(SRC/"figure_04_associations.csv",index=False)
    fig,axs=plt.subplots(2,2,figsize=(9.2,7.0))
    for i,(domain,model) in enumerate([(d,m) for d in DOMAINS for m in MODELS]):
      ax=axs.flat[i]; q=d.query("domain==@domain and model==@model")
      ax.scatter(q.mean_seed_absolute_error,q.top10_mass,s=17,alpha=.5,color=COL[model],edgecolors="none")
      # LOWESS-free robust visual guide: binned medians.
      q=q.assign(bin=pd.qcut(q.mean_seed_absolute_error,10,duplicates="drop")); med=q.groupby("bin",observed=True)[["mean_seed_absolute_error","top10_mass"]].median()
      ax.plot(med.mean_seed_absolute_error,med.top10_mass,color="#222",lw=1.6)
      z=a.query("domain==@domain and model==@model and error_metric=='mean_seed_absolute_error' and xai_metric=='top10_mass'").iloc[0]
      ax.text(.04,.96,f"ρ = {z.spearman_rho:.2f}\n95% CI [{z.bootstrap_95_low:.2f}, {z.bootstrap_95_high:.2f}]\nFDR q = {z.fdr_q:.3g}",transform=ax.transAxes,va="top",fontsize=8,bbox=dict(fc="white",ec="none",alpha=.82))
      ax.set_xlabel("Mean absolute error across 3 model seeds"); ax.set_ylabel("Top-10% attribution mass"); ax.set_title(f"{domain.title()} — {model}"); ax.grid(alpha=.15); panel(ax,chr(65+i))
    fig.suptitle("Prediction error versus explanation concentration",fontweight="bold"); fig.tight_layout(); save(fig,"figure_04_error_concentration_a3_3")

def figure5():
    p=G/"xai/stability_concentration/stability_concentration_bootstrap_95ci.csv"; s=read_csv(p)
    f=read_csv(G/"xai/fidelity/fidelity_bootstrap_95ci.csv")
    metrics=[("normalized_entropy","Normalized entropy"),("top10_mass","Top-10% mass"),("explainer_spearman_mean","Explainer-seed Spearman"),("model_spearman_mean","Model-seed Spearman")]
    rows=[]
    for metric,label in metrics:
      q=s.query("analysis=='model_mean' and metric==@metric").copy(); q["panel_metric"]=label; rows.append(q)
    q=f.query("analysis=='model_mean' and metric=='fidelity_advantage' and fraction==0.1").copy(); q["panel_metric"]="10% deletion fidelity advantage"; rows.append(q)
    z=pd.concat(rows,ignore_index=True); z.to_csv(SRC/"figure_05_panel_estimates.csv",index=False)
    fig,axs=plt.subplots(2,3,figsize=(11.4,6.7)); groups=[("metals","GIN"),("metals","GCN"),("polymers","GIN"),("polymers","GCN")]
    labels=[x[1] for x in metrics]+["10% deletion fidelity advantage"]
    for i,(ax,label) in enumerate(zip(axs.flat,labels)):
      q=z[z.panel_metric==label]
      for x,(domain,model) in enumerate(groups):
        r=q.query("domain==@domain and model==@model").iloc[0]
        mean=float(r["mean"]); lo=float(r["ci95_low"]); hi=float(r["ci95_high"])
        ax.errorbar(x,mean,yerr=[[mean-lo],[hi-mean]],fmt="o",color=COL[model],capsize=3,lw=1.3)
      ax.set_xticks(range(4),["M\nGIN","M\nGCN","P\nGIN","P\nGCN"]); ax.set_title(label,fontsize=9); ax.grid(axis="y",alpha=.18); panel(ax,chr(65+i))
      if i==4: ax.axhline(0,color="#777",lw=.8,ls="--")
    axs.flat[-1].axis("off")
    axs.flat[-1].text(.5,.62,"M = metals\nP = polymers",ha="center",va="center",fontsize=11)
    axs.flat[-1].text(.5,.32,"Blue = GIN\nOrange = GCN",ha="center",va="center",fontsize=11)
    fig.suptitle("Explanation concentration, stability, and perturbation fidelity\n(graph-bootstrap 95% CIs)",fontweight="bold")
    fig.tight_layout(); save(fig,"figure_05_concentration_stability_a3_3")

def element_symbol(z):
    syms={0:"*",1:"H",6:"C",7:"N",8:"O",9:"F",11:"Na",12:"Mg",13:"Al",14:"Si",15:"P",16:"S",17:"Cl",19:"K",20:"Ca",22:"Ti",23:"V",24:"Cr",25:"Mn",26:"Fe",27:"Co",28:"Ni",29:"Cu",30:"Zn",31:"Ga",33:"As",35:"Br",47:"Ag",53:"I",59:"Pr",73:"Ta",75:"Re",78:"Pt",92:"U"}
    return syms.get(int(z),str(int(z)))

def figure6():
    order=[("metals","GIN",211,"low"),("metals","GIN",230,"high"),("metals","GCN",21,"low"),("metals","GCN",121,"high"),("polymers","GIN",324,"low"),("polymers","GIN",452,"high"),("polymers","GCN",477,"low"),("polymers","GCN",432,"high")]
    cohort=read_csv(G/"xai/xai_grouped_v2_cohort.csv"); errors=read_csv(G/"xai/final_error_xai/final_graph_level_analysis_table.csv")
    fig,axs=plt.subplots(4,2,figsize=(9.3,13.2)); provenance=[]
    for ax,(domain,model,idx,level),letter in zip(axs.flat,order,"ABCDEFGH"):
      row=cohort.query("cohort_index==@idx and domain==@domain").iloc[0]
      gp=G/"graphs"/domain/"test"/row.shard; used_files.add(gp)
      with gp.open() as fh:
        for j,line in enumerate(fh):
          if j==int(row.local_idx): rec=json.loads(line); record_hash=hashlib.sha256(line.encode()).hexdigest(); break
      record_id=rec.get("material_id",rec.get("SMILES",rec.get("smiles")))
      assert record_hash==row.record_sha256 and record_id==row.graph_id
      masks=[]; mask_hashes=[]
      for ms in XAI_SEEDS:
       for es in XAI_SEEDS:
        mp=G/"xai/full_multilevel/masks"/domain/model/f"model_seed_{ms:03d}"/f"explainer_seed_{es:03d}"/f"cohort_{idx:04d}.npz"; used_files.add(mp)
        z=np.load(mp); assert int(z["cohort_index"])==idx and str(z["record_sha256"])==record_hash
        assert np.array_equal(z["edge_index"],np.asarray(rec["edge_index"])); masks.append(z["edge_mask"].astype(float)); mask_hashes.append(sha256(mp))
      mask=np.mean(masks,axis=0); ei=np.asarray(rec["edge_index"]); x=np.asarray(rec.get("x",rec.get("atom_fea")))
      # Collapse reciprocal directed edges by unordered pair.
      edgevals={}
      for k,(u,v) in enumerate(ei.T): edgevals.setdefault(tuple(sorted((int(u),int(v)))),[]).append(mask[k])
      edges=list(edgevals); weights=np.array([np.mean(edgevals[e]) for e in edges])
      graph=nx.Graph(); graph.add_nodes_from(range(len(x))); graph.add_edges_from(edges)
      pos=nx.spring_layout(graph,seed=idx,k=1.35/math.sqrt(max(len(x),2)),iterations=250)
      node_z=[int(round(float(v[0] if isinstance(v,(list,np.ndarray)) else v))) for v in x]
      palette={6:"#444",7:"#3E63DD",8:"#D64545",9:"#56A64B",14:"#C99B36",15:"#D17C2F",16:"#E0B422",17:"#4DAF4A",26:"#C96B55",0:"#BBB"}
      nx.draw_networkx_nodes(graph,pos,ax=ax,node_color=[palette.get(z,"#8FA3B8") for z in node_z],node_size=170,edgecolors="white",linewidths=.7)
      nx.draw_networkx_labels(graph,pos,ax=ax,labels={i:element_symbol(z) for i,z in enumerate(node_z)},font_size=6,font_color="white")
      nx.draw_networkx_edges(graph,pos,ax=ax,edgelist=edges,edge_color=weights,edge_cmap=plt.cm.magma,edge_vmin=0,edge_vmax=1,width=1+4*weights,alpha=.9)
      er=errors.query("domain==@domain and model==@model and cohort_index==@idx").iloc[0]
      ax.set_title(f"{domain.title()} {model} — {level} error\nID {idx} | MAE={er.mean_seed_absolute_error:.3f} | n={len(x)}",fontsize=9)
      ax.axis("off"); panel(ax,letter)
      provenance.append(dict(cohort_index=idx,domain=domain,model=model,error_level=level,graph_id=row.graph_id,mean_seed_absolute_error=er.mean_seed_absolute_error,node_count=len(x),directed_edges=ei.shape[1],undirected_edges=len(edges),record_sha256=record_hash,masks_averaged=9,model_seeds="11;22;33",explainer_seeds="11;22;33",mask_sha256=";".join(mask_hashes)))
    sm=mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,1),cmap="magma"); fig.colorbar(sm,ax=axs.ravel().tolist(),fraction=.018,pad=.02,label="Consensus attribution (mean of 9 masks)")
    fig.suptitle("Frozen low- and high-error explanation case studies",fontweight="bold",y=.995)
    fig.subplots_adjust(top=.95,bottom=.02,left=.02,right=.90,hspace=.28,wspace=.08); save(fig,"figure_06_frozen_case_studies_a3_3")
    pd.DataFrame(provenance).to_csv(SRC/"figure_06_provenance.csv",index=False)

def documentation():
    inventory=pd.DataFrame([
      [1,"Figures/workflow.pdf","Update","GO","Revised grouped-v2 workflow and seed separation"],
      [2,"Figures/model_performance.png","Update","GO","Five-seed metrics; mean ± sample SD; group-bootstrap source tables"],
      [3,"Figures/error_boxplot.png","Update","GO","Five-seed graph-level error distributions"],
      [4,"Figures/error_vs_explanation.png","Replace","GO","Frozen four-panel error–concentration design"],
      [5,"Figures/attribution_metrics.png","Replace","GO","Approved five-panel concentration/stability/fidelity design"],
      [6,"Figures/case_studies.png","Replace","GO","Exact frozen cohort IDs and nine-mask consensus"],
    ],columns=["figure","current_overleaf_asset","recommendation","status","basis"])
    inventory.to_csv(OUT/"figure_inventory_and_production_matrix.csv",index=False)
    (OUT/"figure_inventory_and_production_matrix.md").write_text(inventory.to_markdown(index=False)+"\n")
    captions="""# Proposed captions (not integrated into Overleaf)\n\n**Figure 1.** Grouped-v2 experimental and explainability workflow. Structure-aware groups define the train/validation/test partitions. Predictive performance is evaluated over five independently trained model seeds, whereas GNNExplainer analyses use the prespecified three model seeds and three explainer seeds on a frozen cohort of 240 test graphs per domain.\n\n**Figure 2.** Five-seed predictive performance of node-only and edge-aware GIN and GCN models. Small filled points are individual model seeds; open markers and error bars show the arithmetic mean and sample standard deviation across the five seeds. Metals and polymers are shown separately and are not pooled.\n\n**Figure 3.** Distribution of graph-level absolute prediction error after averaging the absolute error across five model seeds. Boxes show the interquartile range, the center line is the median, and whiskers span the 5th–95th percentiles; the vertical axis is logarithmic.\n\n**Figure 4.** Association between predictive error and explanation concentration on the frozen XAI cohort. Each panel contains 240 graphs. Error is the mean absolute error over three XAI model seeds and concentration is the mass assigned to the top 10% of undirected edges. Lines connect decile medians for visualization only. Annotations report Spearman's rho, graph-bootstrap 95% confidence intervals, and FDR-adjusted q values.\n\n**Figure 5.** Explanation concentration, stability, and perturbation fidelity. Points are graph-level means and bars are paired graph-bootstrap 95% confidence intervals for metals (M) and polymers (P). Stability is reported separately across three explainer seeds and three model seeds. Fidelity advantage at 10% deletion is the prediction change after deleting the most important reciprocal-edge pairs minus the corresponding random-deletion control.\n\n**Figure 6.** Frozen low- and high-error case studies for each domain–architecture combination (cohort IDs 211, 230, 21, 121, 324, 452, 477, and 432). Edge color and width encode consensus attribution, calculated as the mean of nine verified masks (three model seeds × three explainer seeds) after reciprocal directed edges were collapsed to undirected pairs.\n"""
    (OUT/"proposed_captions.md").write_text(captions)
    integration=pd.DataFrame({"figure":range(1,7),"new_asset":[f"figures/figure_{i:02d}_{s}_a3_3.pdf" for i,s in enumerate(["workflow","model_performance","error_distributions","error_concentration","concentration_stability","frozen_case_studies"],1)],"overleaf_target":["Figures/workflow.pdf","Figures/model_performance.png","Figures/error_boxplot.png","Figures/error_vs_explanation.png","Figures/attribution_metrics.png","Figures/case_studies.png"]})
    integration.to_csv(OUT/"proposed_overleaf_integration_paths.csv",index=False)

def manifest():
    outputs=sorted([p for p in OUT.rglob("*") if p.is_file() and p.name!="verification_manifest.json"])
    m={"created_utc":datetime.now(timezone.utc).isoformat(),"policy":"saved grouped-v2 artifacts only; no training or XAI rerun","predictive_seeds":SEEDS,"xai_model_seeds":XAI_SEEDS,"xai_explainer_seeds":XAI_SEEDS,"bootstrap_seed":20261120,"inputs":[{"path":str(p.relative_to(ROOT)),"sha256":sha256(p)} for p in sorted(used_files)],"outputs":[{"path":str(p.relative_to(ROOT)),"sha256":sha256(p),"bytes":p.stat().st_size} for p in outputs]}
    (OUT/"verification_manifest.json").write_text(json.dumps(m,indent=2)+"\n")

def main():
    figure1(); metrics,_=predictive_sources(); figure2(metrics); graph=bootstrap_and_graph_errors(); figure3(graph); figure4(); figure5(); figure6(); documentation(); manifest()
    print(f"COMPLETE: {OUT}")

if __name__=="__main__": main()
