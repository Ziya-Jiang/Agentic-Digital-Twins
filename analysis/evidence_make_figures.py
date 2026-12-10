"""Reproduce the five current quantitative figures using only this package."""
from pathlib import Path
import json,hashlib,os,sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'qa/matplotlib-cache'))
# Fail if plotting attempts to open data outside this relocated package.
data_extensions={'.json','.npz','.npy','.png','.jpg','.jpeg','.ply','.usd','.usda','.usdc','.r3d','.sqlite'}
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)): return
    p=Path(os.fsdecode(args[0])).resolve()
    if p.suffix.lower() not in data_extensions: return
    allowed=[ROOT,Path(sys.prefix),Path(sys.base_prefix),Path('/System/Library/Fonts'),Path('/Library/Fonts')]
    if any(p.is_relative_to(base) for base in allowed): return
    raise PermissionError('External data read blocked: '+p.name)
sys.addaudithook(guard)
import plot_core as core
import plot_geometry as geometry
for fn in [core.diagnosis,core.revision,core.support,core.physics]: fn()
geometry.geometry()
figures={**core.RECORDS,**geometry.RECORDS}
manifest={'figures':figures,'font':core.FONT,'evidence':'Frozen reports plus E42 accounting reevaluation',
          'source_data_sha256':hashlib.sha256((ROOT/'analysis/evidence_data.json').read_bytes()).hexdigest(),
          'plot_scope':'All current quantitative figures; no reconstruction or dynamics trials are run.'}
(ROOT/'qa/plot_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
print(json.dumps({'figures':list(figures),'font':core.FONT,'external_scene_data_required':False}))
