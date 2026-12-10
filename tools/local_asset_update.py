"""Portable, versioned USD pose updates by stable asset ID.

Consumes an explicit observation-derived pose proposal. It does not implement
robot perception, automatic data association, physical validation, or a policy.
Only HEAD switches after the immutable layer and its evidence have been saved.
"""
from pathlib import Path
import argparse, json, hashlib, math, sqlite3, os, re
import numpy as np
from pxr import Usd, UsdGeom, Gf, Sdf
from contextlib import contextmanager


def read(p): return json.loads(Path(p).read_text())


def atomic_json(p,d):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(t,p)


def open_local(entry, paths):
    stage=Usd.Stage.Open(str(entry),load=Usd.Stage.LoadNone)
    for path in paths:
        if '/Shelves/' in path:
            prefix=path.split('/Shelves/')[0]+'/Shelves/'+path.split('/Shelves/')[1].split('/')[0]
            stage.Load(prefix)
        if not stage.GetPrimAtPath(path):raise ValueError('Asset prim missing: '+path)
    return stage


def current_world(stage,path):
    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T


def asset_records(package,ids):
    conn=sqlite3.connect('file:'+str(package/'metadata/assets.sqlite')+'?mode=ro',uri=True)
    conn.row_factory=sqlite3.Row;result={}
    for oid in ids:
        r=conn.execute('SELECT * FROM assets WHERE id=?',(oid,)).fetchone()
        if r is None:raise ValueError('Unknown asset ID: '+oid)
        result[oid]=dict(r)
    conn.close();return result


@contextmanager
def write_lock(package):
    lock=Path(package)/'updates/WRITE.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:raise ValueError('Another update owns WRITE.lock; after a crash inspect the writer before removing this lock.')
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd);yield
    finally:lock.unlink(missing_ok=True)


def apply(package,proposal):
    with write_lock(package):return _apply(package,proposal)


def _apply(package,proposal):
    package=Path(package).resolve();headpath=package/'updates/HEAD.json';head=read(headpath)
    uid=proposal['update_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',uid):raise ValueError('Invalid update_id')
    digest=hashlib.sha256(json.dumps(proposal,sort_keys=True,allow_nan=False).encode()).hexdigest()
    existing=list((package/'updates').glob('r*/evidence.json'))
    for p in existing:
        d=read(p)
        if d['update_id']==uid:
            if d['proposal_sha256']!=digest:raise ValueError('update_id reused with different content')
            return dict(status='already_recorded_no_mutation',revision=d['revision'],current_head=head)
    if proposal.get('base_revision')!=head['revision']:raise ValueError('Stale base_revision')
    evidence=proposal.get('source',{})
    if not evidence.get('kind') or not evidence.get('reference'):raise ValueError('Source kind and reference required')
    items=proposal['objects'];ids=[x['id'] for x in items]
    if not items or len(set(ids))!=len(ids):raise ValueError('Empty or duplicate IDs')
    records=asset_records(package,ids);paths=[records[x]['prim_path'] for x in ids]
    # Parent/child edits in one proposal have ambiguous application ordering.
    if any(a!=b and b.startswith(a+'/') for a in paths for b in paths):raise ValueError('Update parent and child in separate revisions')
    base=open_local(package/'scenes/Base.usda',paths);current=open_local(package/head['entry'],paths)
    out=[];matrices={}
    for item in items:
        r=records[item['id']];path=r['prim_path'];old=current_world(current,path);base_world=current_world(base,path)
        # The semantic anchor differs from the USD origin for a bay group.
        local_anchor=np.linalg.inv(base_world)@np.r_[json.loads(r['position']),1.]
        before=(old@local_anchor)[:3]
        after=np.array(item.get('position_world_m',before),float)
        if after.shape!=(3,) or not np.all(np.isfinite(after)):raise ValueError('Non-finite/invalid world position')
        dyaw=float(item.get('delta_yaw_deg',0.));sigma=float(item['observation_sigma_m'])
        if not np.isfinite(dyaw) or abs(dyaw)>45:raise ValueError('Local rotation exceeds 45 degrees')
        if not 0<sigma<=2:raise ValueError('Observation sigma must be positive and at most 2 m')
        if np.linalg.norm(after-before)>2:raise ValueError('Local position update exceeds 2 m')
        a=math.radians(dyaw);c,s=math.cos(a),math.sin(a);D=np.eye(4);D[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]]
        D[:3,3]=after-D[:3,:3]@before;newworld=D@old
        parent=current.GetPrimAtPath(path).GetParent()
        pm=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(parent)).T
        matrices[path]=np.linalg.inv(pm)@newworld
        out.append(dict(id=item['id'],prim_path=path,before_world_m=before.tolist(),after_world_m=after.tolist(),
                        delta_yaw_deg=dyaw,observation_sigma_m=sigma,task_contact_validation='pending'))
    revision=1+max([head['revision']]+[read(p)['revision'] for p in existing])
    dest=package/'updates'/f'r{revision:06d}';dest.mkdir(exist_ok=False)
    st=Usd.Stage.CreateNew(str(dest/'pose_delta.usda'))
    for path,M in matrices.items():
        prim=st.OverridePrim(path);xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix='LocalObservation').Set(Gf.Matrix4d(M.T))
        prim.SetCustomDataByKey('localObservationRevision',revision)
    st.GetRootLayer().Save();st=None
    entry=dest/'scene.usda';st=Usd.Stage.CreateNew(str(entry),load=Usd.Stage.LoadNone)
    st.GetRootLayer().subLayerPaths=['pose_delta.usda',os.path.relpath(package/head['entry'],dest)]
    st.SetDefaultPrim(st.GetPrimAtPath('/World'));st.GetRootLayer().Save();st=None
    check=open_local(entry,paths)
    for record in out:
        oid=record['id'];path=record['prim_path'];bw=current_world(base,path)
        local_anchor=np.linalg.inv(bw)@np.r_[json.loads(records[oid]['position']),1.]
        actual=(current_world(check,path)@local_anchor)[:3]
        if not np.allclose(actual,record['after_world_m'],atol=1e-8):raise RuntimeError('Composed transform check failed')
    log=dict(revision=revision,parent_revision=head['revision'],parent_entry=head['entry'],entry=str(entry.relative_to(package)),
             update_id=uid,proposal_sha256=digest,source=evidence,objects=out,
             geometry_and_texture_unchanged=True,physics_validation='pending_not_automatically_certified')
    atomic_json(dest/'evidence.json',log)
    newhead=dict(revision=revision,entry=str(entry.relative_to(package)),parent=head['revision'])
    atomic_json(headpath,newhead)
    return dict(status='applied',head=newhead,updated_objects=len(out),physics_validation='pending')


def rollback(package,revision):
    with write_lock(package):return _rollback(package,revision)


def _rollback(package,revision):
    package=Path(package).resolve()
    if revision==0:new=dict(revision=0,entry='scenes/Library_Editable.usda',parent=None)
    else:
        d=read(package/'updates'/f'r{revision:06d}'/'evidence.json')
        new=dict(revision=revision,entry=d['entry'],parent=d['parent_revision'])
    # Check layer composition without loading the very large scene.
    if not Usd.Stage.Open(str(package/new['entry']),load=Usd.Stage.LoadNone):raise ValueError('Revision cannot be opened')
    atomic_json(package/'updates/HEAD.json',new);return new


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,default=Path(__file__).resolve().parents[1]);sub=ap.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('apply');a.add_argument('proposal',type=Path)
    r=sub.add_parser('rollback');r.add_argument('revision',type=int)
    sub.add_parser('status');args=ap.parse_args()
    if args.cmd=='apply':result=apply(args.package,read(args.proposal))
    elif args.cmd=='rollback':result=rollback(args.package,args.revision)
    else:result=read(args.package/'updates/HEAD.json')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
