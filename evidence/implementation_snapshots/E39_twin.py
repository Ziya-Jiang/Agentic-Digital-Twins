#!/usr/bin/env python3
"""Public cross-platform CLI. Heavy/engine imports are lazy and isolated."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from twinlib.core import ROOT,TwinError,config,read,write,resolve,lock,stage,versions,executable


def doctor(project):
    cfg=config(project);status={'environment':versions(),'engines':{},'capabilities':{}}
    for name in ('blender','ffmpeg'):
        try:status['engines'][name]={'available':True,'executable':executable(name,cfg)}
        except TwinError as e:status['engines'][name]={'available':False,'reason':str(e)}
    status['capabilities']['core']=all(importlib.util.find_spec(n) for n in ('numpy','scipy','cv2','open3d','pxr','PIL'))
    status['capabilities']['isaac_local']=sys.platform!='darwin' and importlib.util.find_spec('isaacsim') is not None
    status['isaac_configured_worker']=bool(cfg.get('backends',{}).get('isaac',{}).get('command'))
    status['platform_validation']={'macOS':'not inferred from capability detection','linux_rtx':'requires runtime report','windows':'requires runtime report'}
    write(Path(project)/'reports'/'doctor.json',status);return status


def run(project,resume=True):
    import numpy as np
    from twinlib.capture import Capture
    from twinlib.reconstruction import reconstruct
    from twinlib.scene import load_scene,build,evaluate,mesh_fingerprint
    from twinlib.packaging import export
    cfg=config(project);capture=Capture(resolve(project,cfg['capture']));options=cfg.get('reconstruction',{})
    stage(project,'reconstruct',capture.inputs,options,lambda:reconstruct(project,capture,options),resume)
    scene_path=resolve(project,cfg.get('scene','scene.json'))
    if not scene_path.exists():raise TwinError('SceneSpec needs Agent review: inspect scene.proposed.json and build/reconstruction/observations.jpg; write accepted scene.json, then run again')
    scene=load_scene(scene_path);poses_file=project/'build'/'reconstruction'/'camera_poses.npy';poses=np.load(poses_file)
    dependencies=[scene_path,poses_file,*capture.inputs];resolved_mesh_hashes={}
    for obj in scene['objects']:
        if obj['geometry']['type'] in ('mesh','usd'):
            source=resolve(project,obj['geometry']['file']);dependencies.append(source)
            if obj['geometry']['type']=='mesh':resolved_mesh_hashes[obj['id']]=mesh_fingerprint(obj,project)
            if obj['geometry']['type']=='usd':
                from pxr import UsdUtils,Sdf
                layers,assets,_=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(source)));dependencies += [Path(l.realPath) for l in layers if l.realPath]+[Path(str(p)) for p in assets if Path(str(p)).is_file()]
    def assets():
        import shutil
        destination=project/'build'/'assets'
        if destination.exists():shutil.rmtree(destination)
        return build(project,scene,capture,poses)
    stage(project,'assets',dependencies,{**cfg.get('assets',{}),'resolved_meshes':resolved_mesh_hashes},assets,resume)
    stage(project,'geometry-qa',dependencies,{'max_frames':16,'stride':4,'resolved_meshes':resolved_mesh_hashes},lambda:[evaluate(project,capture,scene,poses)],resume)
    result=export(project)
    write(project/'reports'/'run.json',{'status':'asset_pipeline_passed','render':'separate render command','physics':'requires engine validation','asset_report':result,'agent_metadata':cfg.get('agent',{})})
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['doctor','adapt-library','run','validate','export','render','collect','train-smoke','nav-smoke','evaluate','regress-library'])
    p.add_argument('--project',required=True,type=Path);p.add_argument('--source',type=Path);p.add_argument('--no-resume',action='store_true');p.add_argument('--engine',choices=['offline','isaac'],default='offline');p.add_argument('--task',choices=['navigation','push','both'],default='both');p.add_argument('--episodes',type=int,default=10);p.add_argument('--preview',action='store_true');p.add_argument('--stills-only',action='store_true');p.add_argument('--lerobot',action='store_true')
    a=p.parse_args(argv);project=a.project.resolve();project.mkdir(parents=True,exist_ok=True)
    try:
        with lock(project):
            if a.command=='doctor':result=doctor(project)
            elif a.command=='adapt-library':
                from twinlib.capture import adapt_library
                if a.source is None:raise TwinError('--source required')
                result={'capture':str(adapt_library(a.source,project/'capture.json'))}
            elif a.command=='run':result=run(project,not a.no_resume)
            elif a.command in ('collect','train-smoke','nav-smoke') or (a.command=='validate' and a.engine=='isaac'):
                from twinlib.engines import launch_isaac
                result=launch_isaac(project,a.command,a.task,a.episodes)
                if a.command=='collect' and a.lerobot:
                    from twinlib.episodes import export_lerobot
                    result['lerobot']=export_lerobot(project)
            elif a.command=='validate':
                from twinlib.packaging import validate
                result=validate(project/'build'/'assets');write(project/'reports'/'offline_validation.json',result)
                if not result['passed']:raise TwinError(str(result['errors']))
            elif a.command=='export':
                if a.lerobot:
                    from twinlib.episodes import export_lerobot
                    result=export_lerobot(project)
                else:
                    from twinlib.packaging import export
                    result=export(project)
            elif a.command=='render':
                from twinlib.rendering import render
                result=render(project,a.preview,a.stills_only)
            elif a.command=='evaluate':
                from twinlib.episodes import evaluate_episodes
                result=evaluate_episodes(project)
            elif a.command=='regress-library':
                from twinlib.regression import library
                if a.source is None:raise TwinError('--source required')
                result=library(project,a.source)
            print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False));return 0
    except Exception as e:
        write(project/'reports'/'last_error.json',{'command':a.command,'error':str(e),'type':type(e).__name__})
        print(f'{type(e).__name__}: {e}',file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
