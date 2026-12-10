import os,json,sys
os.environ['OMP_NUM_THREADS']='6'
from pathlib import Path
import numpy as np,trimesh,open3d as o3d
from pxr import Usd,UsdGeom
sys.path.insert(0, '${SCENE_ROOT}/tiny_meeting_room_20261208/scripts')
from capture import ROOT,Recording
import hashlib,platform
OUT=Path(__file__).resolve().parents[1]/'evidence/tiny_r2_reaudit'
OUT.mkdir(parents=True,exist_ok=True)
r=Recording();P=np.load(ROOT/'registration/camera_poses_world.npy');s=Usd.Stage.Open(str(ROOT/'output/Tiny_Meeting_Room_R2_Visual.usdc'));cache=UsdGeom.XformCache();ray_scene=o3d.t.geometry.RaycastingScene(nthreads=6);labels={};closure=[];names={a['id']:a['category'] for a in json.load(open(ROOT/'output/asset_catalog.json'))['authored_assets_components']}
for p in s.Traverse():
 if not p.IsA(UsdGeom.Mesh):continue
 path=str(p.GetPath());m=UsdGeom.Mesh(p);v=np.array(m.GetPointsAttr().Get(),float);f=np.array(m.GetFaceVertexIndicesAttr().Get(),int).reshape(-1,3);tm=trimesh.Trimesh(v,f,process=True);tm.fix_normals(multibody=True)
 closure.append({'path':path,'closed':bool(tm.is_watertight and tm.is_winding_consistent and tm.volume>0)})
 if '/World/Objects/' not in path:continue
 aid=path.split('/')[3]
 if aid.startswith(('window_glass','entrance_fixed','glass_door','roller_blind')):continue
 T=np.array(cache.GetLocalToWorldTransform(p));v=(np.c_[v,np.ones(len(v))]@T)[:,:3];mesh=o3d.t.geometry.TriangleMesh(o3d.core.Tensor(v.astype('float32')),o3d.core.Tensor(f.astype('uint32')));gid=ray_scene.add_triangles(mesh);labels[gid]=aid
frames=json.load(open(ROOT/'inspection/reserved_frames.json'));stats=[];allerrors=[];plane_errors=[];saved_masks={}
for i in frames:
 f=r.frame(i,color=False);d=f['depth'];K=f['Kd'];vv,uu=np.indices(d.shape);dirs=np.stack(((uu-K[0,2])/K[0,0],(vv-K[1,2])/K[1,1],np.ones(d.shape)),axis=-1);rays=np.concatenate([np.broadcast_to(P[i,:3,3],dirs.shape),dirs@P[i,:3,:3].T],axis=-1).astype('float32');result=ray_scene.cast_rays(o3d.core.Tensor(rays));virtual=result['t_hit'].numpy();gid=result['geometry_ids'].numpy();q=(dirs*d[:,:,None])@P[i,:3,:3].T+P[i,:3,3]
 source_mask=(f['confidence']==2)&np.isfinite(d)&(d>.2)&(d<4)&(q[:,:,0]>-1.28)&(q[:,:,0]<1.75)&(q[:,:,1]>-1.38)&(q[:,:,1]<2.35)&(q[:,:,2]>-.08)&(q[:,:,2]<2.8)
 hit_mask=np.isfinite(virtual)&(virtual>.2)&(virtual<4)
 mask=source_mask&hit_mask
 saved_masks[f'source_{i}']=source_mask
 saved_masks[f'evaluated_{i}']=mask
 # High-angle glossy board/TV observations remain in all-room error, but are not counted as structural anchors.
 err=abs(d-virtual);a=err[mask];pp=np.zeros(d.shape,bool)
 for k,aid in labels.items():
  if aid in ['floor_slab','wall_whiteboard','wall_tv_side','ceiling_backing'] or aid.startswith('ceiling_tile_'):pp|=gid==k
 b=err[mask&pp]
 allerrors.extend(a.tolist());plane_errors.extend(b.tolist())
 nsrc=int(source_mask.sum());neval=int(mask.sum())
 reason=None if neval else ('no_source_valid_rays_under_original_mask' if nsrc==0 else 'no_valid_model_hits_on_source_valid_rays')
 row={'frame':i,'pixels':neval,'source_valid_pixels':nsrc,'model_hit_coverage':neval/nsrc if nsrc else None,'median_m':float(np.median(a)) if neval else None,'p90_m':float(np.percentile(a,90)) if neval else None,'within_5cm_fraction':float((a<.05).mean()) if neval else None,'exclusion_reason':reason,'raw_depth_pixels':int(d.size),'confidence_2_pixels':int((f['confidence']==2).sum()),'source_confidence_depth_range_pixels':int(((f['confidence']==2)&np.isfinite(d)&(d>.2)&(d<4)).sum()),'finite_in_range_model_pixels':int(hit_mask.sum())}
 stats.append(row);print(json.dumps(row),flush=True)
def summary(x):return {'pixels':len(x),'median_abs_z_m':float(np.median(x)),'p90_abs_z_m':float(np.percentile(x,90)),'within_5cm_fraction':float((np.array(x)<.05).mean())}
rep={'source':'This new Record3D capture only','method':'Ray casting closed modeled meshes at recorded held-out frames, per-frame intrinsics and refined camera poses. t_hit is optical Z, not Euclidean range.','withheld_frame_count':len(frames),'all_room':summary(allerrors),'opaque_structures':summary(plane_errors),'per_frame':stats,'all_visual_meshes_closed':all(x['closed']for x in closure),'visual_mesh_count_including_context':len(closure),'independent_survey_accuracy':False,'limits':['Reference depth has low-confidence thin/reflective surfaces; only confidence=2 in bounded room is evaluated.','Transparent glass panes, adjacent office and exterior returns excluded explicitly.','This is internal source consistency, not independent surveyed true geometry.','One straight mesh back by window has unresolved occluded lower structure.','Mass, inertia, friction, glass gauge and hidden manufactured details are estimated.']}
(OUT/'geometry_report.json').write_text(json.dumps(rep,indent=2));(OUT/'closure_validation.json').write_text(json.dumps({'passed':all(x['closed']for x in closure),'meshes':closure},indent=2));print(json.dumps({k:v for k,v in rep.items()if k!='per_frame'}),flush=True)

rep['selected_frame_ids']=frames
rep['stored_frame_count']=len(stats)
rep['scored_frame_count']=sum(x['pixels']>0 for x in stats)
rep['source_valid_pixels']=sum(x['source_valid_pixels']for x in stats)
rep['model_hit_coverage']=rep['all_room']['pixels']/rep['source_valid_pixels']
rep['protocol_notes']=['Original R2 masks, optical-depth rays, camera poses and mesh-exclusion rules preserved. Every selected frame receives a record, including zero-count frames.','Source-valid denominator applies confidence=2, finite 0.2<depth<4m and original bounded-room measured-point mask BEFORE model-hit filtering.','Residuals are undefined for zero evaluated rays; coverage is undefined for zero source-valid rays. No fabricated residual is inserted.']
np.savez_compressed(OUT/'residuals_and_masks.npz',all_room=np.array(allerrors),opaque_structures=np.array(plane_errors),**saved_masks)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
files=[ROOT/'scripts/validate_geometry.py',ROOT/'scripts/capture.py',ROOT/'inspection/reserved_frames.json',ROOT/'registration/camera_poses_world.npy',ROOT/'output/Tiny_Meeting_Room_R2_Visual.usdc',ROOT/'output/asset_catalog.json',r.path,Path(__file__)]
rep['reaudit_date']='2026-12-10'
rep['provenance']=[{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)}for p in files]
rep['runtime']={'python':platform.python_version(),'open3d':o3d.__version__,'numpy':np.__version__,'usd':'.'.join(map(str,Usd.GetVersion()))}
old=json.loads((ROOT/'delivery/Tiny_Meeting_Room_Isaac_R2/reports/geometry_report.json').read_text())
rep['historical_reproduction']={k:rep[k]==old[k]for k in ['all_room','opaque_structures','visual_mesh_count_including_context','all_visual_meshes_closed']}
assert all(rep['historical_reproduction'].values()),rep['historical_reproduction']
assert len(stats)==len(frames)==24
(OUT/'geometry_report.json').write_text(json.dumps(rep,indent=2,allow_nan=False))
print('FINAL',json.dumps({k:rep[k]for k in ['stored_frame_count','scored_frame_count','source_valid_pixels','model_hit_coverage','historical_reproduction']}),flush=True)
