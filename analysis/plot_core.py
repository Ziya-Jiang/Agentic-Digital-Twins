"""V10 quantitative figures from immutable V4 evidence, without original workspaces.
No new experiments, point filtering, smoothing, or physical-accuracy claims.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
R=Path(__file__).resolve().parents[1];I=R/'analysis';F=R/'figures';Q=R/'qa'
for p in [F,Q]:p.mkdir(exist_ok=True)
d=json.loads((I/'evidence_data.json').read_text())
N='#081017';O='#EF8044';BRIGHT='#FFA260';BLUE='#41657B';G='#536471';RULE='#D7E0E5';PALE='#F0F4F6';OPALE='#FFF1E8'
from matplotlib import font_manager
FONT = 'Helvetica' if any(f.name=='Helvetica' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family':FONT,'font.size':7.4,'axes.labelsize':7.4,'xtick.labelsize':7.0,'ytick.labelsize':7.0,'legend.fontsize':7.0,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'agent-digital-twins-quant-v10','text.color':N,'axes.labelcolor':N,'xtick.color':G,'ytick.color':G,'axes.edgecolor':'#9DAEB9','axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#E5EAEE','grid.linewidth':.6,'path.simplify':False})
RECORDS={};TEXTS=[]
def canvas(h,title):
 global TEXTS
 TEXTS=[];f=plt.figure(figsize=(7.2,h),facecolor='white',dpi=160);a=f.add_axes([0,0,1,1]);a.set(xlim=(0,7.2),ylim=(0,h));a.axis('off')
 a.add_patch(Rectangle((0,h-.42),7.2,.42,color=N,lw=0));a.add_patch(Rectangle((.075,h-.31),.024,.20,color=BRIGHT,lw=0));txt(a,.18,h-.205,title,10.2,True,'white')
 return f,a

def txt(a,x,y,t,size=7.4,bold=False,color=N,ha='left',va='center',**kw):
 ob=a.text(x,y,t,fontsize=size,fontweight='bold'if bold else'normal',color=color,ha=ha,va=va,**kw);TEXTS.append(ob);return ob

def panel(a,x,y,letter,title):
 txt(a,x,y,letter,8.3,True,O);txt(a,x+.16,y,title,8.3,True)

def axis(f,box):
 w,h=f.get_size_inches();return f.add_axes([box[0]/w,box[1]/h,box[2]/w,box[3]/h])

def style(ax,grid='y'):
 ax.grid(axis=grid,zorder=0);ax.set_axisbelow(True);ax.tick_params(length=3,width=.6,pad=3)

def save(f,stem,data):
 f.canvas.draw();rr=f.canvas.get_renderer();bounds=[]
 # Check the editorial labels; axes tick/axis-label clipping is additionally inspected in PDF proofs.
 for ob in TEXTS:
  bb=ob.get_window_extent(rr).transformed(f.dpi_scale_trans.inverted());bounds.append({'text':ob.get_text(),'font_pt':ob.get_fontsize(),'bounds_inches':[bb.x0,bb.y0,bb.x1,bb.y1]})
  assert bb.x0>=-.01 and bb.y0>=-.01 and bb.x1<=7.21 and bb.y1<=f.get_figheight()+.01,(stem,ob.get_text(),bb)
 for ext in ['pdf','svg','png']:f.savefig(F/f'{stem}.{ext}',dpi=600,facecolor='white')
 f.savefig(Q/f'{stem}_preview.jpg',dpi=220,facecolor='white',pil_kwargs={'quality':95})
 RECORDS[stem]={'size_inches':list(f.get_size_inches()),'outputs':{e:hashlib.sha256((F/f'{stem}.{e}').read_bytes()).hexdigest()for e in ['pdf','svg','png']},'editorial_label_bounds':bounds,'plotted_data':data};plt.close(f)

def diagnosis():
 f,a=canvas(4.55,'Diagnose acquisition before changing geometry')
 for x,l,t in [(.12,'a','Pose association'),(2.65,'b','All 67 eligible pairs'),(5.05,'c','Depth pairing')]:panel(a,x,3.94,l,t)
 ax=axis(f,[.70,1.29,1.55,2.22]);med=[]
 for j,rec in enumerate(d['timing_pairs']):
  b=float(np.median([p['same_index_px']for p in rec['pairs']]));v=float(np.median([p['previous_row_px']for p in rec['pairs']]));y=2-j
  ax.plot([v,b],[y,y],color='#B7C5CE',lw=2.3,zorder=2);ax.scatter([b],[y],color=N,s=34,zorder=4);ax.scatter([v],[y],color=O,s=34,zorder=4)
  ax.annotate(f'{b:.2f}',(b,y),xytext=(0,10),textcoords='offset points',ha='center',fontsize=7.2,color=N)
  ax.annotate(f'{v:.2f}',(v,y),xytext=(0,-15),textcoords='offset points',ha='center',fontsize=7.2,color=O)
  med.append({'sequence':rec['sequence'],'same_index_px':b,'previous_row_px':v,'pairs':len(rec['pairs']),'blocks':rec['reserved_blocks']})
 ax.set(xlim=(0,39),ylim=(-.5,2.5),xticks=[0,10,20,30],yticks=[2,1,0],yticklabels=['000002','000003','000004'],xlabel='Median epipolar residual (px)');style(ax,'x')
 ax.legend(handles=[Line2D([],[],marker='o',ls='',color=N,label='Same index'),Line2D([],[],marker='o',ls='',color=O,label='Previous row')],frameon=False,loc='upper left',bbox_to_anchor=(-.40,1.16),ncol=1,handletextpad=.4,labelspacing=.3)
 ax=axis(f,[2.93,1.29,1.73,2.22]);pairs=[p for s in d['timing_pairs']for p in s['pairs']];xx=np.array([p['same_index_px']for p in pairs]);yy=np.array([p['previous_row_px']for p in pairs]);improve=yy<xx
 ax.plot([.7,160],[.7,160],color='#9DAEB9',ls=(0,(4,3)),lw=.8,zorder=1)
 ax.scatter(xx[improve],yy[improve],s=24,color=BLUE,edgecolor='white',lw=.3,zorder=3);ax.scatter(xx[~improve],yy[~improve],s=32,color=O,edgecolor=N,lw=.35,zorder=4)
 ax.set(xscale='log',yscale='log',xlim=(.7,160),ylim=(.7,160),xticks=[1,10,100],yticks=[1,10,100],xlabel='Same-index residual (px)',ylabel='Previous-row residual (px)');ax.xaxis.set_major_formatter(ScalarFormatter());ax.yaxis.set_major_formatter(ScalarFormatter());ax.minorticks_off();style(ax,'both')
 ax.text(.045,.96,'62 lower / 5 higher',transform=ax.transAxes,va='top',fontsize=7.3,fontweight='bold')
 ax=axis(f,[5.38,1.29,1.64,2.22]);depth=[]
 for seq,c,marker in zip(['000002','000003','000004'],[N,O,BLUE],['o','s','^']):
  rows=d['depth_timing_summary'][seq];lags=np.array([r['lag']for r in rows]);vals=np.array([r['median_depth_difference_m']for r in rows])*100
  ax.plot(lags,vals,c=c,lw=1.2,marker=marker,ms=4,label=seq,zorder=3);depth.append({'sequence':seq,'offset_frames':lags.tolist(),'median_depth_difference_cm':vals.tolist(),'checked_pairs':rows[0]['pairs'],'check_matches':rows[0]['check_matches']})
 ax.axvspan(-.13,.13,color=PALE,zorder=0);ax.set(xlim=(-2.15,2.15),ylim=(0,16),xticks=[-2,-1,0,1,2],yticks=[0,5,10,15],xlabel='Depth offset (frames)',ylabel='Median depth difference (cm)');style(ax)
 ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.20,1.16),ncol=1,handlelength=1.2,labelspacing=.2)
 a.plot([.12,7.08],[.90,.90],color=RULE,lw=.7)
 txt(a,.12,.72,'Change the pose association',8.0,True);txt(a,.12,.51,'21 / 24 / 22 pairs; 11 / 12 / 11 blocks',6.8,color=G);txt(a,.12,.32,'All 67 eligible reserved pairs retained',6.8,color=G)
 txt(a,2.65,.72,'Keep the failures visible',8.0,True);txt(a,2.65,.51,'34 capture-qualified temporal blocks',6.8,color=G);txt(a,2.65,.32,'Shared images: not independent trials',6.8,color=G)
 txt(a,5.05,.72,'Retain depth offset zero',8.0,True);txt(a,5.05,.51,'23 / 24 / 18 checked pairs',6.8,color=G);txt(a,5.05,.32,'1,442 / 1,190 / 1,370 feature checks',6.8,color=G)
 save(f,'diagnosis_v10',{'pose_summary':med,'reserved_pairs':pairs,'improved':int(improve.sum()),'worsened':int((~improve).sum()),'depth_sweep':depth,'log_axes':['paired x','paired y'],'selection':'Existing role=test pair intersection only; no new filters; one RGB and four baseline-guard failures omitted in original diagnostic.'})

def revision():
 f,a=canvas(5.65,'Evaluate revisions on the same camera rays')
 keys=['baseline14_all','target_all','target_chair','target_door','target_blind','target_window_frame','target_partition','target_av_objects'];names=['Baseline views','Targeted views','Chairs','Doors','Blinds','Window frames','Partitions','AV objects'];scopes=d['large_revision']['scopes'];ys=np.array([8.9,7.8,6.1,5.1,4.1,3.1,2.1,1.1])
 panel(a,1.95,4.96,'a','Median residual');panel(a,4.65,4.96,'b','90th-percentile residual')
 txt(a,.13,4.96,'Paired scope / pixels',7.5,True)
 axes=[axis(f,[1.95,1.18,2.25,3.45]),axis(f,[4.65,1.18,2.25,3.45])]
 for j,ax in enumerate(axes):
  for y,key in zip(ys,keys):
   s=scopes[key];b=s['v1_median_p90_mm'][j];v=s['v2_median_p90_mm'][j]
   if j==1 and v>b:ax.axhspan(y-.45,y+.45,color=OPALE,zorder=0)
   ax.plot([b,v],[y,y],color='#ADBDC8',lw=2.1,zorder=2);ax.scatter(b,y,color=N,s=27,zorder=4);ax.scatter(v,y,color=O,s=27,zorder=4)
   ax.annotate(f'{b:.2f}',(b,y),xytext=(0,7),textcoords='offset points',fontsize=6.65,ha='center',color=N)
   ax.annotate(f'{v:.2f}',(v,y),xytext=(0,-13),textcoords='offset points',fontsize=6.65,ha='center',color=O)
  ax.axhline(6.95,color=RULE,lw=.8);ax.set(xscale='log',xlim=(9,1700 if j else 600),ylim=(.35,9.5),xticks=[10,30,100,300]+([1000]if j else[]),yticks=[],xlabel='Absolute optical-depth residual (mm)');ax.xaxis.set_major_formatter(ScalarFormatter());ax.minorticks_off();style(ax,'x')
 for y,key,name in zip(ys,keys,names):
  fy=1.18+(y-.35)/(9.5-.35)*3.45;txt(a,.13,fy+.055,name,7.6,True);txt(a,.13,fy-.095,f'{scopes[key]["pixels"]:,} paired pixels',6.65,color=G)
 txt(a,1.95,4.72,'●',7.6,color=N);txt(a,2.08,4.72,'Initial V1',7.2);txt(a,3.08,4.72,'●',7.6,color=O);txt(a,3.21,4.72,'Refined V2',7.2)
 txt(a,4.65,4.72,'Shading marks the two tail regressions',6.9,color=G)
 a.plot([.13,7.07],[.77,.77],color=RULE,lw=.7)
 txt(a,.13,.60,'14 baseline and 34 targeted views share 2 frames: 46 unique views. Overlapping scopes are not added.',7.0,color=G)
 txt(a,.13,.39,'Strictly improved pixels: 40.23% baseline; 31.22% targeted. A lower median does not mean most rays improve.',6.9,color=G)
 txt(a,.13,.19,'Fixed poses and calibration; paired finite hits; category mask = union of first-hit categories in either model.',6.9,color=G)
 save(f,'revision_v10',{'scopes':{k:scopes[k]for k in keys},'view_sets':d['large_revision_view_sets'],'axis_scale':'logarithmic; fixed residual units mm','preserved_categories':6,'source_pooled_quantiles':True})

def geometry():
 f,a=canvas(5.05,'Geometry diagnostics retain difficult views and coverage')
 specs=[('tiny','Tiny meeting room · R2',d['tiny_geometry']['per_frame'],'frame','median_m','p90_m',1000),('large','Large meeting room · V2',d['large_geometry']['frames'],'frame','median_abs_error_mm','p90_abs_error_mm',1),('fire','Fire escape · V1',d['fire_geometry']['rows'],'frame','median_abs_depth_m','p90_abs_depth_m',1000)]
 records=[]
 for i,(key,name,rows,xk,mk,pk,scale)in enumerate(specs):
  x0=.13+2.40*i;panel(a,x0,4.24,chr(97+i),name);txt(a,x0,4.03,f'{len(rows)} stored views',7,color=G)
  ax=axis(f,[x0+.37,1.98,1.75,1.82]);x=np.arange(len(rows));m=np.array([r[mk]for r in rows])*scale;p=np.array([r[pk]for r in rows])*scale
  ax.vlines(x,m,p,color='#B5C5D0',lw=1.7,zorder=1);ax.scatter(x,p,s=24,color=BLUE,zorder=3);ax.scatter(x,m,s=28,color=O,zorder=4)
  ax.set(yscale='log',ylim=(3,900),xlim=(-1,len(rows)),xticks=[0,len(rows)//2,len(rows)-1],xticklabels=[rows[0][xk],rows[len(rows)//2][xk],rows[-1][xk]],yticks=[5,20,100,500],xlabel='Recorded frame (ordered views)');ax.yaxis.set_major_formatter(ScalarFormatter());ax.minorticks_off();style(ax)
  if i==0:ax.set_ylabel('Absolute depth residual (mm)')
  denom=d['geometry_denominators'][key];ev=denom['evaluated_pixels'];ref=denom['reference_valid_pixels'];cov=denom['render_coverage_fraction'];txt(a,x0,1.39,'Evaluation population',7.5,True);txt(a,x0,1.18,f'{ev:,} evaluated rays',7.0)
  if ref is not None:
   txt(a,x0,.97,f'{ref:,} source-valid rays',7,color=G);txt(a,x0,.76,f'Model-hit coverage: {cov*100:.2f}%',7,color=G)
  else:
   txt(a,x0,.97,'Source-valid denominator not stored',7,color=G);txt(a,x0,.76,'Model-hit coverage not reported',7,color=G)
  records.append({'scene':key,'frame_ids':[r[xk]for r in rows],'median_mm':m.tolist(),'p90_mm':p.tolist(),'denominators':denom})
 f.legend(handles=[Line2D([],[],marker='o',ls='',color=O,label='Per-view median'),Line2D([],[],marker='o',ls='',color=BLUE,label='Per-view 90th percentile')],loc='upper right',bbox_to_anchor=(.99,.920),ncol=2,frameon=False,fontsize=7.0,handletextpad=.4,columnspacing=1.1)
 a.plot([.13,7.07],[.56,.56],color=RULE,lw=.7)
 txt(a,.13,.38,'Different source masks and model-hit rules; compare difficult views within each scene, not rankings across scenes.',6.9,color=G)
 txt(a,.13,.17,'Tiny room: 24 selected / 23 stored views; missing-row cause unrecorded. All available rows and tail errors are retained.',6.9,color=G)
 save(f,'geometry_v10',{'series':records,'axis_scale':'logarithmic residual; linear ordered-view index, source-frame tick labels','per_view_points_retained':sum(len(v['frame_ids'])for v in records),'no_pooled_quantile_recomputation':True})

def support():
 f,a=canvas(5.2,'Object fidelity includes support and contact stability')
 src=I/'tray_source_920.png';im=Image.open(src);pro=json.loads((I/'tray_source_provenance.json').read_text());crops=[s['display_crop_px']for s in pro['sources']]
 for x,l,title,crop in [(.13,'a','Observed tray',crops[0]),(2.59,'b','Reconstructed tray',crops[1])]:
  panel(a,x,4.57,l,title);v=im.crop(crop);w=2.29;h=w*v.height/v.width;ax=axis(f,[x,2.27,w,h]);ax.imshow(v,interpolation='antialiased');ax.axis('off')
 panel(a,5.08,4.57,'c','Geometric support')
 checks=d['tiny_support']['checks'];overlap=max(x['maximum_support_penetration_m']for x in checks)*1000;gap=max(x['closest_support_gap_m']for x in checks)*1000
 txt(a,5.08,4.20,f'{len(checks)} / {len(checks)} checks pass',9.0,True)
 txt(a,5.08,3.90,'Exported underside rays',7.2);txt(a,5.08,3.69,'toward named supports',7.2)
 txt(a,5.08,3.33,'Largest modeled overlap',7,color=G);txt(a,5.08,3.11,f'{overlap:.3f} mm',8.3,True)
 txt(a,5.08,2.77,'Largest closest-support gap',7,color=G);txt(a,5.08,2.55,f'{gap:.3f} mm',8.3,True)
 txt(a,.13,2.13,'Source frame 920; matched recorded camera and identical retained image regions',6.8,color=G)
 a.plot([.13,7.07],[1.98,1.98],color=RULE,lw=.7);panel(a,.13,1.81,'d','Gravity/contact check: six independent rigid items')
 tested=d['tiny_contact']['tested_assets'];names={'power_strip':'Power strip','plug_adapter_01':'Adapter 1','plug_adapter_02':'Adapter 2','plug_adapter_03':'Plug / adapter 3','tv_remote_control':'Remote','blue_white_label_strip':'Label strip'}
 ax=axis(f,[1.37,.64,5.40,.97]);values=[]
 for i,r in enumerate(tested):
  y=5-i;v=r['xy_drift_m']*1000;values.append(v);ax.plot([0,v],[y,y],color='#B6C7D2',lw=3,zorder=1);ax.scatter(v,y,s=27,color=O,zorder=3)
  label=f'{v:.4f}'if v>=.001 else '<0.001';ax.annotate(label,(v,y),xytext=(6,0),textcoords='offset points',va='center',fontsize=7.1,color=N)
 ax.set(ylim=(-.55,5.55),xlim=(0,.125),yticks=np.arange(6),yticklabels=[names[r['asset']]for r in tested[::-1]],xticks=[0,.025,.05,.075,.10],xlabel='Net planar displacement after 6 s (mm)');style(ax,'x')
 txt(a,.13,.13,'MuJoCo 4.0.1 · 1 ms step · no actuation. Numerical stability is separate from capture accuracy and native PhysX validation.',6.8,color=G)
 save(f,'support_v10',{'paired_image':{'source':'inputs/tray_source_920.png','sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'source_size_px':list(im.size),'crops_px':crops,'inherited_exact_source_ROIs':True,'image_modifications':'Aspect-preserving display only; no retouching or warping.'},'tested_assets':tested,'drift_mm':values,'geometry_support':d['tiny_support'],'contact_scope':d['tiny_contact'],'not_the_same_validation_population':'Eleven geometric support checks and six rigid dynamic items are separate tests.'})

def physics():
 f,a=canvas(5.95,'Contact evidence depends on monitoring rate and task scope')
 trace=np.load(I/'evidence_physics_samples.npz');t=trace['time_s'];z=trace['root_z_m']-trace['root_z_m'][0];pen=trace['penetration_m']*1000;bins=np.floor(t).astype(int);uni,starts=np.unique(bins,return_index=True);mx=np.maximum.reduceat(pen,starts);bt=(uni+.5)/60;assert mx.max()==pen.max()
 panel(a,.13,5.34,'a','Complete stair traversal');txt(a,7.04,5.34,'45,822 stored states · 25 Hz',7.1,color=G,ha='right')
 ax=axis(f,[.65,4.01,6.38,1.04]);ax.plot(t/60,z,color=N,lw=1.0,zorder=4)
 phases=d['fire_trace_summary']['phase_groups']
 for key in ['0','1','2','3','4']:
  ph=phases[key];lo=ph['first_record_s']/60;hi=ph['last_record_s']/60;ax.axvspan(lo,hi,color=OPALE if key=='2'else PALE,zorder=0)
  if key in ['1','2','3']:ax.text((lo+hi)/2,4.15,ph['name'].capitalize(),ha='center',va='bottom',fontsize=7.2,color=G)
 ax.set(xlim=(0,31),ylim=(-.3,4.6),xticks=[0,5,10,15,20,25,30],yticks=[0,2,4],ylabel='Root-height change (m)',xlabel='Stair traversal time (min)');style(ax)
 panel(a,.13,3.52,'b','Contact peaks at different monitoring rates');txt(a,.65,3.33,'Stored replay: 1 s maxima. Orange reference: the single episode-wide audit maximum.',6.65,color=G)
 ax=axis(f,[.65,2.20,6.38,1.02]);ax.fill_between(bt,mx,step='mid',color=BLUE,alpha=.18);ax.plot(bt,mx,color=N,lw=.75)
 audit=d['fire_trace_summary']['physics_step_peak_penetration_mm'];peak=float(pen.max());peak_t=float(t[np.argmax(pen)]/60)
 ax.axhline(6,color=G,lw=.8,ls=(0,(4,3)));ax.axhline(audit,color=O,lw=1.15)
 ax.text(30.6,6.18,'Declared criterion: 6.000 mm',ha='right',va='bottom',fontsize=7.0,color=G)
 ax.text(30.6,audit-.22,f'1 kHz audit maximum: {audit:.3f} mm',ha='right',va='top',fontsize=7.0,color=O)
 ax.annotate(f'25 Hz replay peak: {peak:.3f} mm',xy=(peak_t,peak),xytext=(9.8,3.2),arrowprops={'arrowstyle':'-','color':BLUE,'lw':.8},fontsize=7.0,color=N)
 ax.set(xlim=(0,31),ylim=(0,7.1),xticks=[0,5,10,15,20,25,30],yticks=[0,3,6],ylabel='Penetration (mm)',xlabel='Stair traversal time (min)');style(ax)
 panel(a,.13,1.70,'c','Every contiguous cleaning stage');txt(a,7.04,1.70,'Separate modeled episode',7.1,color=G,ha='right')
 ax=axis(f,[.65,.48,6.38,.94]);st=d['large_task']['stages'];edges=np.array([s['offset_s']for s in st]+[d['large_task']['duration_s']])/60;val=np.array([s['max_penetration_m']*1000 for s in st]);ax.stairs(val,edges,color=BLUE,lw=1,fill=True,alpha=.78);ax.axhline(3,color=G,lw=.8,ls=(0,(4,3)));ax.text(17.7,3.08,'Declared criterion: 3.000 mm',ha='right',fontsize=7.0,color=G)
 ax.annotate(f'56 stages · maximum {val.max():.3f} mm',xy=(.25,val.max()),xytext=(3.3,1.95),arrowprops={'arrowstyle':'-','color':BLUE,'lw':.8},fontsize=7.0)
 ax.set(xlim=(0,18),ylim=(0,3.7),xticks=[0,3,6,9,12,15,18],yticks=[0,1,2,3],ylabel='Stage maximum (mm)',xlabel='Cleaning task time (min)');style(ax)
 save(f,'physics_v10',{'trace_source':'inputs/evidence_physics_samples.npz','trace_sha256':hashlib.sha256((I/'evidence_physics_samples.npz').read_bytes()).hexdigest(),'stored_samples':len(t),'all_root_height_samples_drawn':True,'display_contact_bin_width_s':1,'display_contact_bin_center_min':bt.tolist(),'display_contact_bin_max_mm':mx.tolist(),'stored_peak_mm':peak,'audit_peak_mm':audit,'audit_reference_is_episode_maximum_not_constant_trace':True,'phase_records':phases,'cleaning_edges_min':edges.tolist(),'cleaning_stage_maxima_mm':val.tolist(),'all_cleaning_stages_retained':len(st),'criterion_stairs_mm':6,'criterion_cleaning_mm':3,'no_smoothing':True})

