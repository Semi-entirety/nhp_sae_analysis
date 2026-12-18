#!/usr/bin/env python
"""No-PCA anchor-patch cosine maps for Spatial/Baseline Full, G0, and G1 codes.

The anchor is selected only from the ADE20K ground-truth instance mask.  The
same image, instance, anchor patch, and fixed [0, 1] cosine color scale are used
for both SAE variants and all three code partitions.
"""
import argparse,math,os,sys
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO=Path(os.environ.get('T_SAE_SPATIAL_REPO','/n/home12/binxuwang/T-SAE-Spatial'))
sys.path[:0]=[str(REPO/'scripts'),str(REPO/'temporal-saes'/'dictionary_learning')]
from arm_pipeline import pipeline_from_ckpt,assert_same_pipeline
from seg_readout_head import load_sae
from segment_alignment import build_instance_id_map,label_map_to_patch_labels
from class_seg_l1 import _DATASET_CACHE

def runs(root,b):
    if b==2:return root/'dino_b2_postLN_spatial_s0',root/'dino_b2_postLN_baseline_s0'
    return root/f'spatial_block{b}',root/f'spatial_block{b}_baseline'
def anchor(lab,valid,side):
    ids,n=np.unique(lab[valid],return_counts=True);keep=[(int(i),int(q)) for i,q in zip(ids,n) if i>=0 and q>=8]
    if len(keep)<2:return None
    target=max(keep,key=lambda x:x[1])[0];idx=np.where(valid&(lab==target))[0];rc=np.c_[idx//side,idx%side]
    return target,int(idx[np.argmin(((rc-rc.mean(0))**2).sum(1))])
def sim(z,a,lo,hi,side):
    q=F.normalize(z[:,lo:hi].float(),dim=-1);return (q@q[a]).cpu().numpy().reshape(side,side)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--block',type=int,required=True)
    ap.add_argument('--n',type=int,default=12,help='Number of valid ADE20K examples scanned into the reproducible pool.')
    ap.add_argument('--keep-rows',type=int,nargs='*',default=None,
                    help='Optional 1-indexed rows from the valid-example pool to plot, e.g. --keep-rows 2 3.')
    ap.add_argument('--checkpoint-root',type=Path,
                    default=Path(os.environ.get('SPATIAL_SAE_CHECKPOINT_ROOT','/n/holylabs/kempner_alvarez_lab/Lab/binxuwang/Projects/T-SAE-Spatial')))
    ap.add_argument('--dataset-cache',type=Path,default=None)
    ap.add_argument('--out',required=True)
    ap.add_argument('--device',default='cuda')
    a=ap.parse_args()
    sr,br=runs(a.checkpoint_root,a.block)
    P=pipeline_from_ckpt(sr,a.device);BP=pipeline_from_ckpt(br,a.device);assert_same_pipeline(P,BP);sae=load_sae(sr/'ae_latest.pt',a.device);bae=load_sae(br/'ae_latest.pt',a.device)
    os.environ['HF_DATASETS_OFFLINE']='1';from datasets import load_dataset
    cache = str(a.dataset_cache) if a.dataset_cache is not None else _DATASET_CACHE
    ds=load_dataset('1aurent/ADE20K',split='validation',cache_dir=cache);sel=[]
    for i in np.linspace(0,len(ds)-1,len(ds),dtype=int):
        ex=ds[int(i)]
        try:im=ex['image'].convert('RGB')
        except:continue
        seg=build_instance_id_map(ex.get('instances',[]),ex.get('objects',[]),image_size=P.image_size,mask_rule='positive')
        if seg is None:continue
        lab,valid,_=label_map_to_patch_labels(seg,image_size=P.image_size,patch_size=P.patch_size,purity_threshold=.6);side=int(round(math.sqrt(len(lab))));ch=anchor(lab,valid,side)
        if ch:sel.append((int(i),im,lab,ch,side))
        if len(sel)>=a.n:break
    if a.keep_rows:
        requested=[i-1 for i in a.keep_rows]
        if min(requested)<0 or max(requested)>=len(sel):
            raise ValueError(f'--keep-rows must fall in 1..{len(sel)}')
        sel=[sel[i] for i in requested]
    nrows=len(sel)
    fig,ax=plt.subplots(nrows,8,figsize=(17,2.2*nrows),squeeze=False);groups=[('Full',0,16384),('G0',0,3276),('G1',3276,16384)]
    for r,(idx,im,lab,(target,an),side) in enumerate(sel):
        with torch.no_grad():x=P.tokens(im);sz=sae.encode(x,use_threshold=False);bz=bae.encode(x,use_threshold=False)
        ax[r,0].imshow(im.resize((224,224)));ax[r,1].imshow((lab.reshape(side,side)==target),cmap='gray',vmin=0,vmax=1,interpolation='nearest');ar,ac=divmod(an,side)
        sm=[];bm=[]
        for _,lo,hi in groups:sm.append(sim(sz,an,lo,hi,side));bm.append(sim(bz,an,lo,hi,side))
        # Order requested: Spatial Full/G0/G1, then Baseline Full/G0/G1.
        for j,m in enumerate(sm+bm):
            # Same fixed cosine scale makes every panel directly comparable.
            ax[r,2+j].imshow(m,cmap='magma',vmin=0,vmax=1,interpolation='nearest');ax[r,2+j].scatter([ac],[ar],marker='*',s=50,c='lime',edgecolors='black',linewidths=.5)
        ax[r,0].set_ylabel(f'ADE #{idx}',fontsize=7)
        for q in ax[r]:q.set_xticks([]);q.set_yticks([])
    titles=['Original','GT anchor instance','Spatial Full','Spatial G0','Spatial G1','Baseline Full','Baseline G0','Baseline G1']
    for q,t in zip(ax[0],titles):q.set_title(t,fontsize=9)
    fig.suptitle(f'Direct anchor-patch cosine similarity by SAE group — block {a.block}',y=.999);fig.tight_layout();Path(a.out).parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=175,bbox_inches='tight');print(a.out,flush=True)
if __name__=='__main__':main()
