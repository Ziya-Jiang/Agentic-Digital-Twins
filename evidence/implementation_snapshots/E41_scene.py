from __future__ import annotations
import math
import re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .core import read,write,resolve,TwinError,sha,object_hash


def load_scene(path):
    s=read(path)
    if s.get('schema_version')!=1 or s.get('units')!='m' or s.get('up_axis')!='Z': raise TwinError('SceneSpec requires schema_version 1, metres and Z up')
    if s.get('review_status')!='accepted': raise TwinError('Agent must inspect scene proposals and accept SceneSpec before production build')
    ids=set()
    for o in s.get('objects',[]):
        name=o.get('id','')
        if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',name) or name in ids: raise TwinError(f'Invalid/duplicate object ID: {name}')
        ids.add(name)
        size=np.asarray(o['size']);pos=np.asarray(o['position'])
        if size.shape!=(3,) or pos.shape!=(3,) or not np.isfinite(size).all() or not np.isfinite(pos).all() or np.min(size)<=0: raise TwinError(f'Invalid dimensions/position: {name}')
        q=np.array(o.get('quaternion_xyzw',[0,0,0,1]),float)
        if q.shape!=(4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>.01: raise TwinError(f'Invalid quaternion: {name}')
        if not o.get('provenance'): raise TwinError(f'Missing provenance: {name}')
        p=o.get('physics',{})
        if p.get('mode') not in ('static','dynamic','none'): raise TwinError(f'Declare physics.mode for {name}')
        if p.get('mode')=='dynamic':
            if not np.isfinite(p.get('mass_kg',0)) or p.get('mass_kg',0)<=0 or not p.get('source'): raise TwinError(f'Dynamic {name} needs positive mass_kg and parameter source')
        if not np.isfinite(p.get('friction',.6)) or p.get('friction',.6)<0: raise TwinError('Invalid friction')
        for key,value in [('mass_range_kg','mass_kg'),('friction_range','friction')]:
            if key in p:
                limits=np.asarray(p[key],float)
                if limits.shape!=(2,) or not np.isfinite(limits).all() or limits[0]<0 or limits[0]>p.get(value,limits[0]) or limits[1]<p.get(value,limits[1]):raise TwinError(f'Invalid {key}: {name}')
        if 'diagonal_inertia_kg_m2' in p:
            d=np.asarray(p['diagonal_inertia_kg_m2'],float)
            if d.shape!=(3,) or not np.isfinite(d).all() or np.min(d)<=0 or np.max(d)>np.sum(d)-np.max(d)+1e-10:raise TwinError('Invalid inertia tensor diagonal')
        if 'collision' in o and o['collision'].get('type')!='compound':raise TwinError('Custom collision currently requires explicit compound boxes')
    if not ids: raise TwinError('SceneSpec has no objects')
    parents={o['id']:o.get('parent_id') for o in s['objects']}
    for name in parents:
        seen=set();current=name
        while current is not None:
            if current in seen or current not in parents:raise TwinError('Missing or cyclic semantic parent')
            seen.add(current);current=parents[current]
    return s


def object_pose(o):
    T=np.eye(4);T[:3,:3]=Rotation.from_quat(o.get('quaternion_xyzw',[0,0,0,1])).as_matrix();T[:3,3]=o['position'];return T


def parts(o):
    """Local centres/extents; explicit compound boxes keep shelf and handle openings."""
    g=o['geometry'];kind=g['type'];x,y,z=map(float,o['size']);t=min(.035,min(x,y,z)/8)
    if kind=='box': return [('body',[0,0,0],[x,y,z])]
    if kind=='compound': return [(p['id'],p['center'],p['size']) for p in g['parts']]
    if kind=='table':
        result=[('top',[0,0,z/2-t/2],[x,y,t])]
        for i,(sx,sy) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]): result.append((f'leg_{i}',[sx*(x/2-t),sy*(y/2-t),-t/2],[t,t,z-t]))
        return result
    if kind=='shelf':
        result=[('side_l',[-x/2+t/2,0,0],[t,y,z]),('side_r',[x/2-t/2,0,0],[t,y,z]),('back',[0,y/2-t/2,0],[x,t,z])]
        levels=int(g.get('levels',5))
        if levels<2: raise TwinError('Shelf needs at least two levels')
        return result+[(f'deck_{i}',[0,0,float(h)],[x,y,t]) for i,h in enumerate(np.linspace(-z/2+t/2,z/2-t/2,levels))]
    if kind=='chair':
        result=[('seat',[0,0,-z*.05],[x,y,t]),('back',[0,y/2-t/2,z*.23],[x,t,z*.5])]
        return result+[(f'leg_{i}',[sx*(x/2-t),sy*(y/2-t),-z*.28],[t,t,z*.44]) for i,(sx,sy) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)])]
    if kind in ('mesh','usd'): return []
    raise TwinError(f'Unknown geometry recipe {kind}')


def box_mesh(size,center=(0,0,0)):
    size=np.array(size,float);center=np.array(center,float)
    bases=[([1,0,0],[0,1,0],[0,0,1]),([-1,0,0],[0,-1,0],[0,0,1]),([0,1,0],[-1,0,0],[0,0,1]),([0,-1,0],[1,0,0],[0,0,1]),([0,0,1],[1,0,0],[0,1,0]),([0,0,-1],[1,0,0],[0,-1,0])]
    vertices=[];faces=[];normals=[]
    for n,u,v in bases:
        n,u,v=np.array(n),np.array(u),np.array(v)
        face=[center+n*size/2+(su*u+sv*v)*size/2 for su,sv in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        vertices.extend(face);faces.append(face);normals.extend([n]*4)
    return np.array(vertices),np.array(faces),np.array(normals)


def mesh_geometry(o,project):
    import trimesh
    path=resolve(project,o['geometry']['file']);mesh=trimesh.load(path,process=False)
    if isinstance(mesh,trimesh.Scene):
        if len(mesh.geometry)!=1: raise TwinError('Multi-material scenes should be supplied as USD; do not flatten away their materials')
        mesh=mesh.to_mesh()
    scale=float(o['geometry'].get('scale_to_m',1));mesh.vertices*=scale
    return mesh


def mesh_fingerprint(o,project):
    """Hash resolved geometry and appearance, including externally referenced textures."""
    import hashlib
    mesh=mesh_geometry(o,project);h=hashlib.sha256()
    for a in (mesh.vertices,mesh.faces):h.update(np.ascontiguousarray(a).tobytes())
    if getattr(mesh.visual,'kind',None)=='texture':
        h.update(np.ascontiguousarray(mesh.visual.uv).tobytes());material=mesh.visual.material;image=getattr(material,'image',None)
        if image is None:image=getattr(material,'baseColorTexture',None)
        if image is not None:h.update(np.ascontiguousarray(image).tobytes())
        for name in ('diffuse','baseColorFactor','metallicFactor','roughnessFactor'):
            value=getattr(material,name,None)
            if value is not None:h.update(np.asarray(value).tobytes())
    elif getattr(mesh.visual,'kind',None)=='vertex':h.update(np.ascontiguousarray(mesh.visual.vertex_colors).tobytes())
    return h.hexdigest()


def photo_atlas(capture,poses,o,part_id,faces,normals,destination,resolution=256):
    import cv2
    from PIL import Image
    atlas=Image.new('RGB',(resolution*3,resolution*2),tuple(round(v*255) for v in o['material'].get('color',[.6,.6,.6])))
    T=object_pose(o);records=[]
    # Limit candidate views by distance and facing, then load only the best views.
    for face_index,face in enumerate(faces):
        world=face@T[:3,:3].T+T[:3,3];center=world.mean(0);normal=T[:3,:3]@normals[face_index*4]
        candidates=[]
        for i,pose in enumerate(poses):
            view=pose[:3,3]-center;distance=np.linalg.norm(view)
            cosine=float(np.dot(view,normal)/max(distance,1e-8))
            if cosine<.25: continue
            points=(world-pose[:3,3])@pose[:3,:3]
            if np.min(points[:,2])<=.05: continue
            uv=points@capture.K.T;uv=uv[:,:2]/uv[:,2:]
            if np.min(uv)<1 or np.max(uv[:,0])>=capture.camera['width']-1 or np.max(uv[:,1])>=capture.camera['height']-1: continue
            area=abs(cv2.contourArea(uv.astype(np.float32)))
            if area<32: continue
            candidates.append((area*cosine,i,uv))
        winner=None
        for quality,i,uv in sorted(candidates,reverse=True,key=lambda x:x[0])[:12]:
            image,depth=capture.frame(i);pose=poses[i]
            samples=np.array([world[0]*(1-a)*(1-b)+world[1]*a*(1-b)+world[2]*a*b+world[3]*(1-a)*b for a in (.2,.5,.8) for b in (.2,.5,.8)])
            q=(samples-pose[:3,3])@pose[:3,:3];sample=q@capture.K.T;sample=sample[:,:2]/sample[:,2:];xy=np.rint(sample).astype(int)
            observed=depth[xy[:,1],xy[:,0]];visible=(observed>0)&(abs(observed-q[:,2])<.03+.01*q[:,2])
            if visible.sum()<6: continue
            dst=np.array([[0,resolution-1],[resolution-1,resolution-1],[resolution-1,0],[0,0]],np.float32)
            warp=cv2.warpPerspective(image,cv2.getPerspectiveTransform(uv.astype(np.float32),dst),(resolution,resolution))
            sharp=float(cv2.Laplacian(cv2.cvtColor(warp,cv2.COLOR_RGB2GRAY),cv2.CV_32F).var())
            score=quality*(1+math.log1p(sharp))
            if winner is None or score>winner[0]: winner=(score,i,uv,warp,int(visible.sum()))
        if winner:
            _,i,uv,warp,support=winner;atlas.paste(Image.fromarray(warp),((face_index%3)*resolution,(face_index//3)*resolution))
            records.append({'object':o['id'],'part':part_id,'face':face_index,'frame_id':str(capture.frames[i]['id']),'quad_px':uv.tolist(),'depth_support':support,'source':'photographic projection; capture lighting retained'})
    if records:
        destination.parent.mkdir(parents=True,exist_ok=True);atlas.save(destination)
    return records


def bundle_usd(source,dest):
    """Copy and rewrite transitive USD dependencies, without altering input layers."""
    from pxr import UsdUtils,Sdf
    import shutil,os
    source=Path(source).resolve();dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    layers,assets,missing=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(source)))
    builtins={'OmniPBR.mdl','OmniGlass.mdl','UsdPreviewSurface.mdl'}
    if any(str(x) not in builtins for x in missing): raise TwinError(f'Unresolved imported USD dependencies: {missing}')
    files={Path(l.realPath).resolve() for l in layers if l.realPath}|{Path(str(a)).resolve() for a in assets if str(a) not in builtins}
    layerpaths={Path(l.realPath).resolve():l for l in layers if l.realPath}
    mapping={p:dest/(sha(p)[:16]+('.usda' if p in layerpaths else p.suffix)) for p in files}
    for p,q in mapping.items():
        if p not in layerpaths: shutil.copy2(p,q);continue
        original=layerpaths[p];copy=Sdf.Layer.CreateAnonymous();copy.ImportFromString(original.ExportToString())
        def rewrite(value):
            if not value or value in builtins: return value
            resolved=Path(Sdf.ComputeAssetPathRelativeToLayer(original,value)).resolve()
            if resolved not in mapping: raise TwinError(f'Imported dependency outside closure: {value}')
            return os.path.relpath(mapping[resolved],q.parent).replace(os.sep,'/')
        UsdUtils.ModifyAssetPaths(copy,rewrite);copy.Export(str(q))
    return mapping[source]


def build(project,scene,capture=None,poses=None):
    from pxr import Usd,Sdf,UsdGeom,UsdShade,UsdPhysics,UsdLux,Gf,Vt
    import copy,shutil
    project=Path(project);out=project/'build'/'assets';out.mkdir(parents=True,exist_ok=True)
    materials=[];records=[];entries=[];templates={};portable_scene=copy.deepcopy(scene)
    stage=Usd.Stage.CreateNew(str(out/'scene.usda'));world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim());UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
    UsdGeom.Xform.Define(stage,'/World/Objects')
    UsdPhysics.Scene.Define(stage,'/World/Physics').CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));UsdPhysics.Scene.Get(stage,'/World/Physics').CreateGravityMagnitudeAttr(9.81)
    def instance(o,filename):
        obj=UsdGeom.Xform.Define(stage,f'/World/Objects/{o["id"]}');obj.GetPrim().GetReferences().AddReference(filename);obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,o['position'])));q=o.get('quaternion_xyzw',[0,0,0,1]);obj.AddOrientOp().Set(Gf.Quatf(q[3],Gf.Vec3f(*q[:3])));obj.GetPrim().SetCustomDataByKey('objectId',o['id'])
        if o.get('parent_id'):obj.GetPrim().CreateRelationship('semanticParent').SetTargets([f'/World/Objects/{o["parent_id"]}'])
        entries.append({'id':o['id'],'parent_id':o.get('parent_id'),'file':filename,'category':o['category'],'physics_mode':o['physics']['mode'],'provenance':o['provenance']})
    for object_index,o in enumerate(scene['objects']):
        key=object_hash({k:o.get(k) for k in ['size','geometry','collision','material','physics']})
        share=not o.get('material',{}).get('photo_project',False) and o['geometry']['type'] not in ('usd','mesh')
        if share and key in templates:
            instance(o,templates[key]);continue
        asset=out/'objects'/f'{o["id"]}.usda';asset.parent.mkdir(exist_ok=True)
        s=Usd.Stage.CreateNew(str(asset));root=UsdGeom.Xform.Define(s,'/Asset');s.SetDefaultPrim(root.GetPrim());UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,'Z')
        UsdGeom.Xform.Define(s,'/Asset/Visual');UsdGeom.Xform.Define(s,'/Asset/Collisions');UsdGeom.Scope.Define(s,'/Asset/Materials')
        physical=o['physics'];mode=physical['mode'];matcfg=dict(o.get('material',{}))
        def material(name,texture=None):
            mat=UsdShade.Material.Define(s,f'/Asset/Materials/{name}');shader=UsdShade.Shader.Define(s,f'{mat.GetPath()}/Surface');shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*matcfg.get('color',[.6,.6,.6])))
            shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(matcfg.get('roughness',.5));shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(matcfg.get('metallic',0.))
            if texture:
                tex=UsdShade.Shader.Define(s,f'{mat.GetPath()}/Texture');tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture));tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB');tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
                tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*matcfg.get('texture_scale_rgba',[1,1,1,1])))
                uv=UsdShade.Shader.Define(s,f'{mat.GetPath()}/UV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
                tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result');shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');return mat
        physmat=UsdShade.Material.Define(s,'/Asset/Materials/Contact');pm=UsdPhysics.MaterialAPI.Apply(physmat.GetPrim());pm.CreateStaticFrictionAttr(physical.get('friction',.6));pm.CreateDynamicFrictionAttr(physical.get('friction',.6));pm.CreateRestitutionAttr(physical.get('restitution',0.))
        for part_id,center,size in parts(o):
            if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',part_id) or np.min(size)<=0: raise TwinError('Invalid compound part')
            vertices,faces,normals=box_mesh(size,center);texture=None
            path=out/'objects'/'textures'/f'{o["id"]}_{part_id}.png'
            if capture is not None and matcfg.get('photo_project',False):
                photo=photo_atlas(capture,poses,o,part_id,faces,normals,path);records.extend(photo)
                if photo: texture=f'textures/{path.name}'
            mesh=UsdGeom.Mesh.Define(s,f'/Asset/Visual/{part_id}');mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)));mesh.CreateFaceVertexCountsAttr([4]*6);mesh.CreateFaceVertexIndicesAttr(list(range(24)));mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)));mesh.SetNormalsInterpolation('vertex');mesh.CreateSubdivisionSchemeAttr('none')
            uvs=[]
            for f in range(6):
                col,row=f%3,f//3
                uvs.extend([((col+u)/3,1-(row+1-v)/2) for u,v in [(0,0),(1,0),(1,1),(0,1)]])
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying').Set(uvs)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material(part_id,texture))
            if mode!='none' and 'collision' not in o:
                collider=UsdGeom.Cube.Define(s,f'/Asset/Collisions/{part_id}');collider.CreateSizeAttr(1);collider.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)));collider.AddScaleOp().Set(Gf.Vec3f(*map(float,size)));collider.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(collider.GetPrim());UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(physmat,materialPurpose='physics')
        kind=o['geometry']['type']
        if kind=='mesh':
            m=mesh_geometry(o,project);mesh=UsdGeom.Mesh.Define(s,'/Asset/Visual/Mesh');mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertices,np.float32)));mesh.CreateFaceVertexCountsAttr([3]*len(m.faces));mesh.CreateFaceVertexIndicesAttr(np.asarray(m.faces).ravel().tolist());mesh.CreateSubdivisionSchemeAttr('none')
            texture=None
            if getattr(m.visual,'kind',None)=='texture':
                source_material=m.visual.material;source_image=getattr(source_material,'image',None)
                if source_image is None:source_image=getattr(source_material,'baseColorTexture',None)
                if any(getattr(source_material,n,None) is not None for n in ('normalTexture','metallicRoughnessTexture','occlusionTexture','emissiveTexture')):raise TwinError('Complex mesh PBR maps require a supplied USD material graph; do not silently discard maps')
                for target,field in [('roughness','roughnessFactor'),('metallic','metallicFactor')]:
                    value=getattr(source_material,field,None)
                    if value is not None:matcfg.setdefault(target,float(value))
                factor=getattr(source_material,'baseColorFactor',None)
                if factor is not None:
                    factor=np.asarray(factor,float)/255;matcfg.setdefault('color',factor[:3].tolist());matcfg.setdefault('texture_scale_rgba',factor.tolist())
                if source_image is not None:
                    dest=out/'objects/textures'/f'{o["id"]}_mesh.png';dest.parent.mkdir(parents=True,exist_ok=True);source_image.save(dest);texture=f'textures/{dest.name}';UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(np.asarray(m.visual.uv).tolist())
            mat=material('Mesh',texture);UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            if getattr(m.visual,'kind',None)=='vertex':
                colors=np.asarray(m.visual.vertex_colors)[:,:3]/255.;mesh.CreateDisplayColorAttr(Vt.Vec3fArray.FromNumpy(colors.astype('float32')));mesh.GetDisplayColorPrimvar().SetInterpolation('vertex')
                reader=UsdShade.Shader.Define(s,str(mat.GetPath())+'/Color');reader.CreateIdAttr('UsdPrimvarReader_float3');reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor');reader.CreateOutput('result',Sdf.ValueTypeNames.Float3);UsdShade.Shader.Get(s,str(mat.GetPath())+'/Surface').GetInput('diffuseColor').ConnectToSource(reader.ConnectableAPI(),'result')
            src=resolve(project,o['geometry']['file']);suffix='.glb' if getattr(m.visual,'kind',None)=='texture' else '.ply';dest=(out/'sources'/o['id']/src.name).with_suffix(suffix);dest.parent.mkdir(parents=True,exist_ok=True);m.export(dest)
            portable_scene['objects'][object_index]['geometry']={'type':'mesh','file':dest.relative_to(out).as_posix(),'scale_to_m':1}
            if mode!='none' and 'collision' not in o:
                collision=UsdGeom.Mesh.Define(s,'/Asset/Collisions/Mesh');collision.CreatePointsAttr(mesh.GetPointsAttr().Get());collision.CreateFaceVertexCountsAttr(mesh.GetFaceVertexCountsAttr().Get());collision.CreateFaceVertexIndicesAttr(mesh.GetFaceVertexIndicesAttr().Get());collision.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(collision.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr('convexHull' if mode=='dynamic' else 'none');UsdShade.MaterialBindingAPI.Apply(collision.GetPrim()).Bind(physmat,materialPurpose='physics')
        if kind=='usd':
            if 'collision' in o:raise TwinError('Imported USD preserves its own collision model; edit its source asset instead')
            copied=bundle_usd(resolve(project,o['geometry']['file']),out/'objects'/'imports'/o['id'])
            ref=UsdGeom.Xform.Define(s,'/Asset/Imported');ref.GetPrim().GetReferences().AddReference(copied.relative_to(asset.parent).as_posix())
            imported=Usd.Stage.Open(str(copied));unit=UsdGeom.GetStageMetersPerUnit(imported);ref.AddScaleOp().Set(Gf.Vec3f(unit,unit,unit))
            if UsdGeom.GetStageUpAxis(imported)=='Y':ref.AddRotateXOp().Set(90.)
            portable_scene['objects'][object_index]['geometry']['file']=copied.relative_to(out).as_posix()
            # Physics on imported articulated assets belongs to the source, not an invented bounding box.
            if mode=='dynamic': raise TwinError('For imported USD use physics.mode none and preserve authored articulation/rigid-body physics')
        if mode!='none' and 'collision' in o:
            seen=set()
            for part in o['collision']['parts']:
                name=part['id'];center=np.asarray(part['center'],float);size=np.asarray(part['size'],float)
                if name in seen or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',name) or center.shape!=(3,) or size.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(size).all() or np.min(size)<=0:raise TwinError('Invalid collision part')
                seen.add(name);collider=UsdGeom.Cube.Define(s,f'/Asset/Collisions/{name}');collider.CreateSizeAttr(1);collider.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)));collider.AddScaleOp().Set(Gf.Vec3f(*map(float,size)));collider.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(collider.GetPrim());UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(physmat,materialPurpose='physics')
            if not seen:raise TwinError('Custom collision cannot be empty')
        if mode=='dynamic':
            body=UsdPhysics.RigidBodyAPI.Apply(root.GetPrim());body.CreateRigidBodyEnabledAttr(True);mass=UsdPhysics.MassAPI.Apply(root.GetPrim());mass.CreateMassAttr(physical['mass_kg']);mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,0))
            dims=np.array(o['size']);diag=physical['mass_kg']*(np.sum(dims*dims)-dims*dims)/12;mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,physical.get('diagonal_inertia_kg_m2',diag))))
            root.GetPrim().SetCustomDataByKey('inertiaSource',physical.get('inertia_source','bounding-box estimate'))
        root.GetPrim().SetCustomDataByKey('objectId',o['id']);root.GetPrim().SetCustomDataByKey('provenanceKind',o['provenance']['kind']);s.GetRootLayer().Save()
        filename=f'objects/{asset.name}';instance(o,filename)
        if share:templates[key]=filename
    dome=UsdLux.DomeLight.Define(stage,'/World/Lighting/Dome');dome.CreateIntensityAttr(500.);dome.CreateColorAttr(Gf.Vec3f(.85,.9,1.))
    positions=np.array([o['position'] for o in scene['objects']]);sizes=np.array([o['size'] for o in scene['objects']]);lo=(positions-sizes/2).min(0);hi=(positions+sizes/2).max(0);span=max(hi[0]-lo[0],hi[1]-lo[1])
    light=UsdLux.RectLight.Define(stage,'/World/Lighting/RoomFill');light.CreateIntensityAttr(500.);light.CreateWidthAttr(span*.6);light.CreateHeightAttr(span*.6);light.AddTranslateOp().Set(Gf.Vec3d(float((hi[0]+lo[0])/2),float((hi[1]+lo[1])/2),float(hi[2]-.15)));light.GetPrim().SetCustomDataByKey('source','inferred baseline light, not measured illuminance')
    stage.GetRootLayer().Save()
    write(out/'scene_spec.json',portable_scene);write(out/'asset_catalog.json',entries);write(out/'texture_sources.json',records)
    return [p for p in out.rglob('*') if p.is_file()]


def evaluate(project,capture,scene,poses,max_frames=16,stride=4):
    import open3d as o3d
    ray=o3d.t.geometry.RaycastingScene();supported=0;unsupported=[]
    for o in scene['objects']:
        T=object_pose(o)
        geometries=[]
        for _,center,size in parts(o):
            vertices,_,_=box_mesh(size,center);tri=[]
            for j in range(6): tri.extend([[j*4,j*4+1,j*4+2],[j*4,j*4+2,j*4+3]])
            geometries.append((vertices,np.array(tri,np.uint32)))
        if o['geometry']['type']=='mesh':
            m=mesh_geometry(o,project);geometries.append((np.asarray(m.vertices),np.asarray(m.faces,np.uint32)))
        if o['geometry']['type']=='usd': unsupported.append(o['id'])
        for vertices,tri in geometries:
            points=(vertices@T[:3,:3].T+T[:3,3]).astype('float32');ray.add_triangles(o3d.core.Tensor(points),o3d.core.Tensor(tri));supported+=1
    rows=[]
    if supported:
        yy,xx=np.mgrid[0:capture.camera['height']:stride,0:capture.camera['width']:stride]
        rays=np.stack(((xx-capture.camera['cx'])/capture.camera['fx'],(yy-capture.camera['cy'])/capture.camera['fy'],np.ones_like(xx)),-1)
        for i in np.unique(np.linspace(0,len(poses)-1,min(max_frames,len(poses))).astype(int)):
            _,real=capture.frame(i);real=real[::stride,::stride];pose=poses[i];d=rays@pose[:3,:3].T;orig=np.broadcast_to(pose[:3,3],d.shape)
            hit=ray.cast_rays(o3d.core.Tensor(np.concatenate([orig,d],-1).astype('float32')))['t_hit'].numpy()
            valid=(real>0)&np.isfinite(hit);diff=abs(hit[valid]-real[valid])
            rows.append({'frame_id':str(capture.frames[i]['id']),'overlap_fraction_of_sample_grid':float(valid.mean()),'median_absolute_z_error_m':float(np.median(diff)) if len(diff) else None,'p90_absolute_z_error_m':float(np.percentile(diff,90)) if len(diff) else None})
    result={'scope':'registered conditional geometry consistency, not independent metric survey','stride':stride,'unsupported_imported_usd_objects':unsupported,'complete_geometry_coverage':not unsupported,'frames':rows}
    path=Path(project)/'reports'/'geometry_consistency.json';write(path,result);return path
