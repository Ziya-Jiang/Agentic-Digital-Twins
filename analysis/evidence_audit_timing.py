"""Independently audit the paired figure against plans, matching logs, caches and poses."""
from pathlib import Path
import hashlib, json, sys, importlib.util
import numpy as np
HERE=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, required=True, help='Owning capture-audit directory with raw poses, feature caches and timing logs')
P=parser.parse_args().source_root.resolve()
spec=importlib.util.spec_from_file_location('audit_common',P/'scripts/common.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
cfg=json.loads((P/'config/timing_pair_split.json').read_text())['pairs'];matches=json.loads((P/'reports/temporal_rgb_matches.json').read_text())
all_blocks=set();all_keys=set();total_imp=0;excluded=[];rows=[];sources={}
for source in ['config/timing_pair_split.json','reports/temporal_rgb_matches.json','scripts/diagnose_timing.py','scripts/common.py','scripts/features.py','scripts/diagnose_depth_timing.py']:
 q=P/source;sources[source]=hashlib.sha256(q.read_bytes()).hexdigest()
for seq in ['000002','000003','000004']:
 d=json.loads((P/f'reports/timing_{seq}.json').read_text());assert d['selected_index_lag']==-1
 lag={x['lag']:x for x in d['lag_candidates']};a=[x for x in lag[0]['pairs'] if x['role']=='test'];b=[x for x in lag[-1]['pairs'] if x['role']=='test'];key=lambda x:(x['source'],x['target']);aa={key(x):x for x in a};bb={key(x):x for x in b}
 assert len(a)==len(aa) and len(b)==len(bb),'duplicate pair';assert aa.keys()==bb.keys(),'unequal retained pair sets'
 planned=[x for x in cfg if x['sequence']==seq and x['role']=='test'];logged={key(x):x for x in matches if x['sequence']==seq and x['role']=='test'}
 assert len(planned)==24
 assert all(x['block']%2==1 for x in planned)
 train_blocks={x['block'] for x in cfg if x['sequence']==seq and x['role']=='train'}
 assert not train_blocks&{x['block'] for x in planned}
 T=c.raw_poses(seq);maxdiff=0;features=0;npz=[]
 for k,orig in aa.items():
  other=bb[k];source=logged[k]
  assert source['accepted'] and source['role']=='test'
  assert orig['role']==other['role']=='test' and orig['block']==other['block']==source['block']
  p=P/f'cache/temporal_pairs/{seq}_{k[0]:06d}_{k[1]:06d}.npz'
  with np.load(p) as z:u=z['source_uv'];v=z['target_uv'];assert len(u)==len(v)==orig['features']==other['features']
  for off,record in [(0,orig),(-1,other)]:
   e=c.epipolar(np.linalg.inv(T[k[1]+off])@T[k[0]+off],u,v)
   assert e is not None and len(e)==orig['features']
   diff=abs(float(np.median(e))-record['median_px']);maxdiff=max(maxdiff,diff);assert diff<1e-8
  npz.append({'pair':list(k),'feature_pairs':len(u),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()});features+=len(u)
  assert (seq,*k) not in all_keys
  all_keys.add((seq,*k));all_blocks.add((seq,orig['block']))
  total_imp+=int(other['median_px']<orig['median_px'])
 for x in planned:
  if key(x) not in aa:
   mr=logged[key(x)];entry={'sequence':seq,'pair':list(key(x)),'block':x['block'],'matching_accepted':mr['accepted']}
   if mr['accepted']:
    entry['translation_baseline_m']={str(off):float(np.linalg.norm((np.linalg.inv(T[x['target']+off])@T[x['source']+off])[:3,3])) for off in [0,-1]}
    assert all(v<.015 for v in entry['translation_baseline_m'].values())
    entry['reason']='Original epipolar function returns None below a 15 mm translation baseline at both offsets.'
   else:entry['reason']='Original RGB matching rejected the pair before pose-offset scoring; detailed matching-failure reason not stored.'
   excluded.append(entry)
 rows.append({'sequence':seq,'planned_reserved_pairs':24,'matching_accepted_reserved_pairs':sum(v['accepted'] for v in logged.values()),'scored_reserved_pairs':len(a),'scored_reserved_blocks':len({x['block'] for x in a}),'features':features,'max_recomputed_median_difference_px':maxdiff,'caches':npz})
# Audit depth sweep eligibility and identical reported feature counts, without treating it as the same held-out-block split.
dep=json.loads((P/'reports/depth_timing_diagnosis.json').read_text());depth=[]
for seq in ['000002','000003','000004']:
 pairs=[x for x in dep['pairs'] if x['sequence']==seq];eligible=[x for x in pairs if len(x['candidates'])==5 and all(z.get('check_matches',0)>=8 for z in x['candidates'])]
 assert len({x['block'] for x in pairs})==len(pairs)
 assert all(len({z['check_matches'] for z in x['candidates']})==1 for x in eligible)
 for item in dep['summary'][seq]:
  vals=[next(z for z in x['candidates'] if z['depth_index_lag']==item['lag']) for x in eligible]
  assert len(vals)==item['pairs'] and sum(x['check_matches'] for x in vals)==item['check_matches']
  assert abs(float(np.median([x['median_depth_difference_m'] for x in vals]))-item['median_depth_difference_m'])<1e-12
 depth.append({'sequence':seq,'attempted_pairs':len(pairs),'eligible_pairs':len(eligible),'check_matches':dep['summary'][seq][0]['check_matches'],'reported_check_counts_equal_for_all_offsets':True})
out={'paired_rows':rows,'scored_pair_count':len(all_keys),'scored_temporal_block_count':len(all_blocks),'improving_pair_count':total_imp,'planned_reserved_pairs':72,'excluded_pairs':excluded,'temporal_block_keys':[list(x) for x in sorted(all_blocks)],'depth_sweep':depth,'sources_sha256':sources,'interpretation':['The 67 pairs are all scored reserved rows at BOTH pose offsets; no additional plot filtration.','There were 72 planned reserved pairs: one RGB-match rejection and four near-zero-baseline exclusions before this replot.','Blocks are keyed by (capture ID, temporal block), so same integer IDs in different captures are not merged. They are temporal sampling units, not independent physical sites.','Both pose offsets use the exact same source/target feature arrays, independently re-evaluated here.','Depth diagnosis uses one accepted pair per temporal block, including both original roles, and withholds one quarter of features for checking. Do not call all its pairs reserved temporal blocks.','Depth eligibility demands >=8 checked features at every offset; eligible sets and reported counts are equal. Code uses a common measured-depth validity intersection plus per-candidate positive-depth checks. Exact positive-depth check masks are not stored, so this audit verifies the code contract and reported counts, not an archival per-feature mask hash.']}
(HERE/'evidence_timing_independent_audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ['paired_rows','sources_sha256','temporal_block_keys']},indent=2))
