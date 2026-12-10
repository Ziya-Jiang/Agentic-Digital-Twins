"""V12 geometry figure from unchanged V4 evidence plus an instrumented R2 rerun.
Original residuals preserved; frame 478 is logged as unscored, not assigned zero error.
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

def geometry():
 f,a=canvas(5.05,'Geometry diagnostics retain difficult views and coverage')
 specs=[('tiny','Tiny meeting room · R2',d['tiny_geometry']['per_frame'],'frame','median_m','p90_m',1000),('large','Large meeting room · V2',d['large_geometry']['frames'],'frame','median_abs_error_mm','p90_abs_error_mm',1),('fire','Fire escape · V1',d['fire_geometry']['rows'],'frame','median_abs_depth_m','p90_abs_depth_m',1000)]
 records=[]
 for i,(key,name,rows,xk,mk,pk,scale)in enumerate(specs):
  x0=.13+2.40*i;panel(a,x0,4.24,chr(97+i),name);txt(a,x0,4.03,('24 logged / 23 scored views' if key=='tiny' else f'{len(rows)} stored views'),7,color=G)
  ax=axis(f,[x0+.37,1.98,1.75,1.82]);x=np.arange(len(rows));m=np.array([r[mk]for r in rows],dtype=float)*scale;p=np.array([r[pk]for r in rows],dtype=float)*scale
  if key=='tiny':ax.axvspan(2.65,3.35,color='#DCE3E9',lw=0,zorder=0)
  ax.vlines(x,m,p,color='#B5C5D0',lw=1.7,zorder=1);ax.scatter(x,p,s=24,color=BLUE,zorder=3);ax.scatter(x,m,s=28,color=O,zorder=4)
  ax.set(yscale='log',ylim=(3,900),xlim=(-1,len(rows)),xticks=[0,len(rows)//2,len(rows)-1],xticklabels=[rows[0][xk],rows[len(rows)//2][xk],rows[-1][xk]],yticks=[5,20,100,500],xlabel='Recorded frame (ordered views)');ax.yaxis.set_major_formatter(ScalarFormatter());ax.minorticks_off();style(ax)
  if i==0:ax.set_ylabel('Absolute depth residual (mm)')
  denom=d['geometry_denominators'][key];ev=denom['evaluated_pixels'];ref=denom['reference_valid_pixels'];cov=denom['render_coverage_fraction'];txt(a,x0,1.39,'Evaluation population',7.5,True);txt(a,x0,1.18,f'{ev:,} evaluated rays',7.0)
  if ref is not None:
   txt(a,x0,.97,f'{ref:,} source-valid rays',7,color=G);txt(a,x0,.76,f'Model-hit coverage: {cov*100:.2f}%',7,color=G)
  else:
   txt(a,x0,.97,'Source-valid denominator not stored',7,color=G);txt(a,x0,.76,'Model-hit coverage not reported',7,color=G)
  records.append({'scene':key,'frame_ids':[r[xk]for r in rows],'median_mm':[None if np.isnan(v) else float(v) for v in m],'p90_mm':[None if np.isnan(v) else float(v) for v in p],'denominators':denom})
 f.legend(handles=[Line2D([],[],marker='o',ls='',color=O,label='Per-view median'),Line2D([],[],marker='o',ls='',color=BLUE,label='Per-view 90th percentile')],loc='upper right',bbox_to_anchor=(.99,.920),ncol=2,frameon=False,fontsize=7.0,handletextpad=.4,columnspacing=1.1)
 a.plot([.13,7.07],[.56,.56],color=RULE,lw=.7)
 txt(a,.13,.38,'Different source masks and model-hit rules; compare difficult views within each scene, not rankings across scenes.',6.9,color=G)
 txt(a,.13,.17,'Tiny room: gray band marks frame 478, with no source-valid rays. All 24 frames are logged; no residual is assigned there.',6.9,color=G)
 save(f,'geometry_v12',{'series':records,'axis_scale':'logarithmic residual; linear ordered-view index, source-frame tick labels','logged_views':sum(len(v['frame_ids'])for v in records),'scored_views':sum(sum(x is not None for x in v['median_mm'])for v in records),'no_pooled_quantile_recomputation':True})


