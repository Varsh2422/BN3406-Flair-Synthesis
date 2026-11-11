"""Create matched held-out examples and data-backed plots after frozen inference."""
from pathlib import Path
import sys,json,csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.evaluation import EvaluationSlices,load_generator,export_csv
from src.data import sha256
from src.utils import write_json
torch.set_num_threads(4)
out=ROOT/'reports/held_out_test_20261111';freeze=json.loads((out/'frozen_selection.json').read_text())
models=[i['spec']['name'] for i in freeze['models']];names=['U-Net','Main pix2pix','Pix2pix + SSIM','Pix2pix '+chr(955)+'10'];colors=['#8A7956','#769B9B','#D2A258','#987B9C']
meta=[json.loads((out/n/'run_metadata.json').read_text()) for n in models]
ann=ROOT/'outputs/annotations_test_20261111/annotations.json'
chosen=json.loads((out/'unet/qualitative_selection.json').read_text())
records=[]
with EvaluationSlices(meta[1]['manifest'],'test',meta[1]['data_root'],ann) as ds:
 samples=[]
 for c in chosen:
  pos=0
  for rec in ds.records:
   if rec['case_id']==c['case_id']:
    samples.append(ds[pos+rec['original_z'].index(c['original_z'])]);break
   pos+=rec['num_slices']
 predictions=[]
 for item,m in zip(freeze['models'],meta):
  model,_,_=load_generator(item['spec'],m['manifest_sha256'],m['data_kind'],torch.device('cpu'))
  with torch.inference_mode():predictions.append([model(s['x'][None])[0,0].numpy() for s in samples])
  del model
 for i,(c,sample) in enumerate(zip(chosen,samples)):
  y=sample['y'][0].numpy();seg=sample['seg'][0].numpy();roi=np.isin(seg,[1,2,3]);ed=seg==2
  yy,xx=np.where(roi)
  a,b,d,e=(max(0,int(yy.min())-8),min(y.shape[0],int(yy.max())+9),max(0,int(xx.min())-8),min(y.shape[1],int(xx.max())+9)) if len(yy) else (0,y.shape[0],0,y.shape[1])
  c['crop']=[a,b,d,e];c['tumour_pixels_on_displayed_slice']=int(roi.sum())
  ims=[y]+[pred[i] for pred in predictions]
  fig,axs=plt.subplots(3,5,figsize=(17,11.5),facecolor='white')
  for j,(im,title) in enumerate(zip(ims,['Real FLAIR']+names)):
   error=np.abs(im.astype(np.float64)-y.astype(np.float64))
   if j:
    scores={'full_image_mae':float(error.mean()),'whole_tumour_mae':float(error[roi].mean()) if roi.any() else None,'ed_mae':float(error[ed].mean()) if ed.any() else None}
    records.append(dict(rank=c['rank'],case_id=c['case_id'],original_z=c['original_z'],model=models[j-1],**scores))
   for r in range(3):
    ax=axs[r,j];ax.set_axis_off()
    if r==2 and j==0:
     ax.text(.03,.60,'Absolute error\nSame tumour close-up\n\nMAE below: displayed slice\nFull image / whole tumour / ED\n\nCyan: reference whole tumour\nShared image/error range: 0-1',fontsize=11.5,transform=ax.transAxes,va='center');continue
    view=im if r==0 else im[a:b,d:e]
    if r==2:view=error[a:b,d:e]
    ax.imshow(view,cmap='magma' if r==2 else 'gray',vmin=0,vmax=1)
    mask=roi if r==0 else roi[a:b,d:e]
    if mask.any():ax.contour(mask,levels=[.5],colors=['cyan'],linewidths=.6)
    if r==0:ax.set_title(title,fontsize=14,pad=10)
    if r==2 and j:
     text='\n'.join(label+': '+(f'{v:.4f}' if v is not None else 'N/A') for label,v in zip(['Full-image MAE','Whole-tumour MAE','ED MAE'],scores.values()))
     ax.text(.5,-.07,text,ha='center',va='top',transform=ax.transAxes,fontsize=11.5,color='#352319',linespacing=1.5)
  rank={'good':'Low U-Net error','typical':'Median-ranked U-Net error','poor':'High U-Net error'}[c['rank']]
  fig.suptitle(f"Held-out test: {rank}, {c['case_id']}, z={c['original_z']}",fontsize=16,y=.98,color='#352319')
  fig.text(.5,.025,'Top: full slice. Middle: matched tumour close-up. Bottom: absolute error. Values describe the displayed slice, not the patient/cohort mean.',ha='center',fontsize=10.5,color='#352319')
  fig.subplots_adjust(left=.02,right=.98,top=.92,bottom=.17,hspace=.12,wspace=.12)
  fig.savefig(out/f"{c['rank']}_four_model_comparison.png",dpi=180,facecolor='white');plt.close(fig)
write_json(out/'matched_qualitative_selection.json',chosen)
export_csv(out/'displayed_slice_metrics.csv',records)
with (out/'combined_summary_metrics.csv').open() as f:stats={(r['model'],r['metric']):r for r in csv.DictReader(f)}
plt.rcParams.update({'font.family':'Arial','font.size':12})
fig,axes=plt.subplots(1,3,figsize=(16,6.5),facecolor='white');fig.subplots_adjust(left=.06,right=.98,bottom=.23,top=.78,wspace=.28)
for ax,k,title in zip(axes,['mae_full','psnr_full','ssim_full'],['Full-image MAE (lower)','Full-image PSNR, dB (higher)','Full-image SSIM (higher)']):
 vals=[float(stats[n,k]['mean']) for n in models];sd=[float(stats[n,k]['sample_sd']) for n in models]
 bars=ax.bar(range(4),vals,color=colors,yerr=sd,capsize=4)
 upper=max(v+e for v,e in zip(vals,sd))*1.23;ax.set_ylim(0,upper)
 best=int(np.argmin(vals) if k=='mae_full' else np.argmax(vals))
 for i,(v,e) in enumerate(zip(vals,sd)):ax.text(i,v+e+upper*.025,f'{v:.4f}' if k!='psnr_full' else f'{v:.3f}',ha='center',va='bottom',fontsize=11,fontweight='bold' if i==best else 'normal')
 ax.set_xticks(range(4),['U-Net','Main','+SSIM',chr(955)+'10']);ax.set_title(title,fontsize=14,pad=15)
fig.suptitle('Held-out test: 171 patients, 189 cases, 5,670 retained slices',fontsize=17)
fig.text(.5,.08,'Bars: patient means. Error bars: sample SD. Main pix2pix was selected on validation before viewing test results.',ha='center',fontsize=12)
fig.savefig(out/'full_image_comparison.png',dpi=180,facecolor='white');plt.close(fig)
fig,ax=plt.subplots(figsize=(14,6),facecolor='white');x=np.arange(4)
for i,(n,color) in enumerate(zip(models,colors)):
 vals=[float(stats[n,k]['mean']) for k in ['mae_full','mae_brain','mae_whole_tumour','mae_ed']]
 bars=ax.bar(x+(i-1.5)*.2,vals,.19,color=color,label=names[i])
 for j,v in enumerate(vals):
  k=['mae_full','mae_brain','mae_whole_tumour','mae_ed'][j]
  best=min(models,key=lambda name:float(stats[name,k]['mean']))
  ax.annotate(f'{v:.4f}',(x[j]+(i-1.5)*.2,v),xytext=(0,8+(i%2)*10),textcoords='offset points',ha='center',fontsize=10,fontweight='bold' if n==best else 'normal')
ax.set_ylim(0,max(float(stats[n,k]['mean']) for n in models for k in ['mae_full','mae_brain','mae_whole_tumour','mae_ed'])*1.35)
ax.set_xticks(x,['Full image','Brain','Whole tumour','ED']);ax.set_ylabel('Patient MAE (lower is better)');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=4,frameon=False,fontsize=11)
ax.set_title('Held-out test regional MAE: 171 patients',fontsize=17);fig.subplots_adjust(bottom=.23)
fig.savefig(out/'regional_mae_comparison.png',dpi=180,facecolor='white');plt.close(fig)
with (out/'paired_summary_vs_unet.csv').open() as f:paired={r['metric']:r for r in csv.DictReader(f) if r['model']=='pix2pix'}
fig,ax=plt.subplots(figsize=(12,6),facecolor='white')
keys=['mae_full','mae_brain','mae_whole_tumour','mae_ed'];fractions=[float(paired[k]['improved_fraction']) for k in keys]
ax.bar(range(4),fractions,color=colors[1],width=.55)
for i,(k,v) in enumerate(zip(keys,fractions)):
 r=paired[k];ax.text(i,v+.025,f"{100*v:.1f}%\n({r['improved_count']}/{r['eligible_pairs']})",ha='center',va='bottom',fontsize=12)
ax.set_ylim(0,1);ax.set_yticks(np.arange(0,1.01,.1),[f'{i}%' for i in range(0,101,10)])
ax.set_xticks(range(4),['Full-image MAE','Brain MAE','Whole-tumour MAE','ED MAE']);ax.set_ylabel('Patients with lower MAE using main pix2pix')
ax.set_title('Held-out test: how often does main pix2pix improve on U-Net?',fontsize=16,pad=18)
ax.spines[['top','right']].set_visible(False);ax.yaxis.grid(True,alpha=.2);ax.set_axisbelow(True)
fig.subplots_adjust(left=.12,right=.97,top=.83,bottom=.20)
fig.text(.5,.055,'Same 171 patients compared pairwise. Strictly lower MAE counts as improvement; the size of the gain can vary.',ha='center',fontsize=11)
fig.savefig(out/'patient_improvement_comparison.png',dpi=180,facecolor='white');plt.close(fig)
print('Held-out figures completed',flush=True)
