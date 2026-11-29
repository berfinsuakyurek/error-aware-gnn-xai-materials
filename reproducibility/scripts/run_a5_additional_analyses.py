#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, math, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = Path(os.environ.get('JCAMD_WORK_ROOT', REPO_ROOT / 'work')).expanduser().resolve()
ROOT=WORK_ROOT/'retraining/grouped_v2'
OUT=ROOT/'additional_analyses/a5_2026-11-21'; A51=OUT/'a5_1_perturbation_ood'; A52=OUT/'a5_2_similarity_leakage'
for p in [OUT,A51,A52]: p.mkdir(parents=True,exist_ok=True)
FRACS=[.05,.10,.20]; B=5000; SEED=20261121
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''): h.update(x)
 return h.hexdigest()
def graph_record(domain,split,shard,local_idx):
 p=ROOT/'graphs'/domain/split/shard
 with p.open() as f:
  for i,line in enumerate(f):
   if i==int(local_idx): return json.loads(line),hashlib.sha256(line.encode()).hexdigest()
 raise IndexError((p,local_idx))
def pair_scores(ei,mask):
 d={}
 for i,(u,v) in enumerate(ei.T): d.setdefault(tuple(sorted((int(u),int(v)))),[]).append(abs(float(mask[i])))
 return {k:max(v) for k,v in d.items()}
def topo_base(n,edges):
 g=nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(edges)
 return g,nx.number_connected_components(g),sum(d==0 for _,d in g.degree()),set(nx.bridges(g))
def topo_after(base,n,deleted,bridges):
 g=base.copy(); g.remove_edges_from(deleted); comps=list(nx.connected_components(g)); largest=max(map(len,comps),default=0)/max(n,1)
 return {'component_increase':len(comps)-nx.number_connected_components(base),'fragmented':float(len(comps)>nx.number_connected_components(base)),
 'isolated_increase':sum(d==0 for _,d in g.degree())-sum(d==0 for _,d in base.degree()),'largest_component_retained':largest,
 'deleted_bridge_fraction':sum(e in bridges for e in deleted)/len(deleted),'endpoint_coverage':len({x for e in deleted for x in e})/max(n,1)}
def boot(v,seed):
 v=np.asarray(v,float); r=np.random.default_rng(seed); x=np.empty(B)
 for i in range(B): x[i]=r.choice(v,len(v),replace=True).mean()
 return float(v.mean()),float(np.quantile(x,.025)),float(np.quantile(x,.975))

def a51():
 attr=ROOT/'xai/full_multilevel'; fid=ROOT/'xai/fidelity'; val=pd.read_csv(attr/'attribution_validation_manifest.csv'); cohort=pd.read_csv(ROOT/'xai/xai_grouped_v2_cohort.csv').set_index('cohort_index')
 rows=[]; checks=[]
 for r in val.itertuples(index=False):
  c=cohort.loc[int(r.cohort_index)]; rec,rh=graph_record(r.domain,'test',c.shard,c.local_idx); assert rh==c.record_sha256
  ei=np.asarray(rec['edge_index'],dtype=int); n=len(rec.get('x',rec.get('atom_fea'))); mp=attr/r.relative_path; z=np.load(mp)
  assert int(z['cohort_index'])==int(r.cohort_index) and str(z['record_sha256'])==rh and np.array_equal(z['edge_index'],ei) and sha(mp)==r.sha256
  scores=pair_scores(ei,z['edge_mask']); ordered=sorted(scores,key=scores.get,reverse=True); base,_,_,bridges=topo_base(n,list(scores))
  jp=fid/'jobs'/r.domain/r.model/f'model_seed_{int(r.model_seed):03d}'/f'explainer_seed_{int(r.explainer_seed):03d}'/f'cohort_{int(r.cohort_index):04d}.json'; job=json.loads(jp.read_text()); assert job['attribution_sha256']==r.sha256
  for frac,jr in zip(FRACS,job['rows']):
   k=max(1,math.ceil(len(ordered)*frac)); assert jr['pair_count']==len(ordered) and jr['deleted_pairs']==k
   imp=ordered[:k]; im=topo_after(base,n,imp,bridges)
   rs=10_000_000*int(r.cohort_index)+100_000*int(r.model_seed)+1000*int(r.explainer_seed)+100*int(round(frac*100))+(0 if r.model=='GIN' else 1); rng=np.random.default_rng(rs)
   random=[]
   for control in range(10):
    ids=rng.choice(len(ordered),size=k,replace=False); random.append(topo_after(base,n,[ordered[i] for i in ids],bridges))
   for metric in im:
    rv=float(np.mean([x[metric] for x in random])); rows.append({'domain':r.domain,'model':r.model,'cohort_index':int(r.cohort_index),'model_seed':int(r.model_seed),'explainer_seed':int(r.explainer_seed),'fraction':frac,'metric':metric,'important':im[metric],'random_mean':rv,'difference':im[metric]-rv})
  checks.append({'domain':r.domain,'model':r.model,'cohort_index':int(r.cohort_index),'model_seed':int(r.model_seed),'explainer_seed':int(r.explainer_seed),'mask_sha256':r.sha256,'graph_sha256':rh,'pair_count':len(ordered)})
 d=pd.DataFrame(rows); d.to_csv(A51/'a5_1_mask_level_topology.csv',index=False); pd.DataFrame(checks).to_csv(A51/'a5_1_alignment_manifest.csv',index=False)
 g=d.groupby(['domain','model','cohort_index','fraction','metric'],as_index=False).agg(important=('important','mean'),random_mean=('random_mean','mean'),difference=('difference','mean'))
 g.to_csv(A51/'a5_1_graph_level_topology.csv',index=False); out=[]
 for i,(keys,x) in enumerate(g.groupby(['domain','model','fraction','metric'])):
  m,lo,hi=boot(x.difference,SEED+i); out.append(dict(zip(['domain','model','fraction','metric'],keys))|{'n_graphs':len(x),'important_mean':x.important.mean(),'random_mean':x.random_mean.mean(),'difference_mean':m,'ci95_low':lo,'ci95_high':hi,'positive_fraction':(x.difference>0).mean(),'zero_fraction':np.isclose(x.difference,0).mean(),'negative_fraction':(x.difference<0).mean()})
 s=pd.DataFrame(out); s.to_csv(A51/'a5_1_bootstrap_summary.csv',index=False)
 return {'status':'complete','validated_masks':len(checks),'mask_fraction_metric_rows':len(d),'graph_rows':len(g),'bootstrap_replicates':B,'files':{p.name:sha(p) for p in A51.glob('*.csv')}}

def iter_records(domain,split):
 for p in sorted((ROOT/'graphs'/domain/split).glob('graphs_*.jsonl')):
  with p.open() as f:
   for line in f: yield json.loads(line)
def polymer_vec(s):
 m=Chem.MolFromSmiles(str(s));
 if m is None: return None
 atoms=list(m.GetAtoms()); heavy=max(sum(a.GetAtomicNum()>0 for a in atoms),1); aromatic=sum(a.GetIsAromatic() for a in atoms)/heavy; hetero=sum(a.GetAtomicNum() not in (0,1,6) for a in atoms)/heavy; stars=sum(a.GetAtomicNum()==0 for a in atoms)
 return [Descriptors.MolWt(m),Lipinski.HeavyAtomCount(m),Lipinski.NumHAcceptors(m),Lipinski.NumHDonors(m),Lipinski.RingCount(m),rdMolDescriptors.CalcFractionCSP3(m),rdMolDescriptors.CalcTPSA(m),Crippen.MolLogP(m),aromatic,hetero,stars]
def polymer_matrix(values):
 with Pool(processes=min(8,os.cpu_count() or 1)) as pool:
  return np.asarray(list(pool.imap(polymer_vec,map(str,values),chunksize=1000)),dtype=float)
def metal_matrix(split):
 ids=[]; a=[]
 for r in iter_records('metals',split):
  ids.append(str(r['material_id'])); z=np.asarray(r['x']).reshape(-1).astype(int); v=np.bincount(z,minlength=120).astype(float); v/=max(v.sum(),1); a.append(v)
 return ids,np.asarray(a,np.float32)
def bins(s):
 e=np.array([0,.5,.75,.9,.95,1,1+1e-12]); lab=['[0,.50)','[.50,.75)','[.75,.90)','[.90,.95)','[.95,1)','1.00']; return pd.cut(s,e,right=False,labels=lab,include_lowest=True)
def bh(p):
 p=np.asarray(p); o=np.argsort(p); q=np.empty(len(p)); q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]; return np.clip(q,0,1)
def a52():
 tr=pd.read_parquet(ROOT/'splits/polymers_train.parquet'); te=pd.read_parquet(ROOT/'splits/polymers_test.parquet'); ti_count=len(pd.read_parquet(ROOT/'splits/metals_train.parquet')); qi_count=len(pd.read_parquet(ROOT/'splits/metals_test.parquet'))
 similarity_path=A52/'a5_2_nearest_train_similarity.csv'
 if similarity_path.exists():
  sim=pd.read_csv(similarity_path); assert len(sim)==len(te)+qi_count
 else:
  sim=[]
  # polymers exact nearest in frozen descriptor space
  tv=polymer_matrix(tr.SMILES); qv=polymer_matrix(te.SMILES); assert np.isfinite(tv).all() and np.isfinite(qv).all()
  med=np.median(tv,axis=0); scale=np.subtract(*np.percentile(tv,[75,25],axis=0)); scale=np.where(scale<1e-12,1.,scale); tz=(tv-med)/scale; qz=(qv-med)/scale
  nn=NearestNeighbors(n_neighbors=1,algorithm='auto',metric='euclidean',n_jobs=-1).fit(tz); dist,ix=nn.kneighbors(qz)
  sim.append(pd.DataFrame({'domain':'polymers','graph_id':te.SMILES.astype(str),'nearest_train_id':tr.SMILES.astype(str).to_numpy()[ix[:,0]],'similarity':1/(1+dist[:,0]),'distance':dist[:,0],'measure':'RDKit_descriptor_scaled_euclidean'}))
  # metals exact nearest cosine composition
  ti,tm=metal_matrix('train'); qi,qm=metal_matrix('test'); nn=NearestNeighbors(n_neighbors=1,algorithm='brute',metric='cosine',n_jobs=-1).fit(tm); dist,ix=nn.kneighbors(qm)
  sim.append(pd.DataFrame({'domain':'metals','graph_id':qi,'nearest_train_id':np.asarray(ti)[ix[:,0]],'similarity':1-dist[:,0],'distance':dist[:,0],'measure':'element_fraction_cosine'}))
  sim=pd.concat(sim,ignore_index=True); assert sim.similarity.between(-1e-8,1+1e-8).all(); sim.similarity=sim.similarity.clip(0,1); sim['similarity_range']=bins(sim.similarity).astype(str); sim.to_csv(similarity_path,index=False)
 pred=pd.read_parquet(ROOT/'final_figure_production/a3_3_2026-11-20/source_data/figure_03_five_seed_graph_errors.parquet'); pred.graph_id=pred.graph_id.astype(str); x=pred.merge(sim,on=['domain','graph_id'],validate='many_to_one'); assert len(x)==len(pred)
 labels=['[0,.50)','[.50,.75)','[.75,.90)','[.90,.95)','[.95,1)','1.00']; rows=[]
 for keys,g in x.groupby(['domain','model','representation']):
  for lab in labels:
   z=g[g.similarity_range==lab].mean_absolute_error
   rows.append(dict(zip(['domain','model','representation'],keys))|{'similarity_range':lab,'n_graphs':len(z),'mean_absolute_error':z.mean() if len(z) else np.nan,'median_absolute_error':z.median() if len(z) else np.nan,'q1_absolute_error':z.quantile(.25) if len(z) else np.nan,'q3_absolute_error':z.quantile(.75) if len(z) else np.nan})
 pd.DataFrame(rows).to_csv(A52/'a5_2_error_by_similarity_range.csv',index=False)
 tests=[]
 for i,(keys,g) in enumerate(x.groupby(['domain','model','representation'])):
  z=spearmanr(g.similarity,g.mean_absolute_error); rho=float(z.statistic); n=len(g); rz=np.arctanh(np.clip(rho,-.999999999,.999999999)); se=1/math.sqrt(n-3); lo,hi=np.tanh([rz-1.96*se,rz+1.96*se])
  tests.append(dict(zip(['domain','model','representation'],keys))|{'n_graphs':n,'spearman_rho':rho,'ci95_low':lo,'ci95_high':hi,'ci_method':'fisher_z_approx','spearman_p_two_sided':float(z.pvalue)})
 t=pd.DataFrame(tests); t['bh_q']=bh(t.spearman_p_two_sided); t.to_csv(A52/'a5_2_similarity_error_associations.csv',index=False)
 dist=sim.groupby(['domain','similarity_range'],as_index=False,observed=False).size().rename(columns={'size':'n_graphs'}); dist.to_csv(A52/'a5_2_similarity_distribution.csv',index=False)
 return {'status':'complete','train_counts':{'polymers':len(tr),'metals':ti_count},'test_counts':{'polymers':len(te),'metals':qi_count},'association_ci_method':'fisher_z_approx','files':{p.name:sha(p) for p in A52.glob('*.csv')}}

if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--a52-only',action='store_true'); args=ap.parse_args()
 inv=[ROOT/'graphs/graph_shard_manifest.csv',ROOT/'grouped_split_report.json',ROOT/'xai/full_multilevel/ATTRIBUTION_COMPLETE.json',ROOT/'xai/fidelity/FIDELITY_COMPLETE.json',ROOT/'final_figure_production/a3_3_2026-11-20/source_data/figure_03_five_seed_graph_errors.parquet']
 a51_files=list(A51.glob('*.csv'))
 a51_result={'status':'preserved_from_validated_prior_stage','files':{p.name:sha(p) for p in a51_files}} if args.a52_only else a51()
 result={'protocol':'A5 frozen 2026-11-21','inputs':{str(p.relative_to(ROOT)):sha(p) for p in inv},'a5_1':a51_result,'a5_2':a52()}; (OUT/'A5_COMPLETE.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
