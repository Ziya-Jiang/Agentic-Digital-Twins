"""Check numerical populations and current figure data against frozen records."""
from pathlib import Path
import json,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1]
d=json.loads((R/'analysis/evidence_data.json').read_text())
f=json.loads((R/'qa/plot_manifest.json').read_text())['figures']
checks={}
def check(k,v): checks[k]=bool(v)
a=f['diagnosis_v10']['plotted_data'];pairs=[p for rec in d['timing_pairs'] for p in rec['pairs']]
check('all_67_reserved_pairs',a['reserved_pairs']==pairs and len(pairs)==67)
check('34_temporal_blocks',sum(s['reserved_blocks'] for s in d['timing_pairs'])==34)
check('62_lower_5_higher',a['improved']==62 and a['worsened']==5)
for rec in a['depth_sweep']:
    rows=d['depth_timing_summary'][rec['sequence']]
    check('five_depth_offsets_'+rec['sequence'],rec['offset_frames']==[r['lag'] for r in rows])
    check('depth_values_'+rec['sequence'],rec['median_depth_difference_cm']==[r['median_depth_difference_m']*100 for r in rows])
rev=f['revision_v10']['plotted_data']['scopes']
check('all_revision_values',all(v==d['large_revision']['scopes'][k] for k,v in rev.items()) and len(rev)==8)
v=d['large_revision_view_sets'];b=set(v['baseline_ids']);t=set(v['target_ids'])
check('14_34_views_share2_unique46',len(b)==14 and len(t)==34 and len(b&t)==2 and len(b|t)==46)
g=f['geometry_v12']['plotted_data'];check('24_14_26_logged',[len(x['frame_ids']) for x in g['series']]==[24,14,26])
tg=g['series'][0];idx=tg['frame_ids'].index(478)
check('frame478_unscored',tg['median_mm'][idx] is None and tg['p90_mm'][idx] is None)
check('tiny_23_scored',sum(x is not None for x in tg['median_mm'])==23)
check('tiny_denominator',tg['denominators']['reference_valid_pixels']==517755 and tg['denominators']['evaluated_pixels']==497277)
check('tiny_coverage',round(tg['denominators']['render_coverage_fraction']*100,2)==96.04)
for series,rows,m,p,scale in [(g['series'][0],d['tiny_geometry']['per_frame'],'median_m','p90_m',1000),(g['series'][1],d['large_geometry']['frames'],'median_abs_error_mm','p90_abs_error_mm',1),(g['series'][2],d['fire_geometry']['rows'],'median_abs_depth_m','p90_abs_depth_m',1000)]:
    conv=lambda x:None if x is None else x*scale
    check('all_profile_values_'+series['scene'],series['median_mm']==[conv(r[m]) for r in rows] and series['p90_mm']==[conv(r[p]) for r in rows])
s=f['support_v10']['plotted_data'];check('11_support_checks',len(s['geometry_support']['checks'])==11 and s['geometry_support']==d['tiny_support'])
check('six_rigid_items',s['tested_assets']==d['tiny_contact']['tested_assets'] and len(s['tested_assets'])==6)
check('exact_tray_rois',s['paired_image']['crops_px']==[[0,45,720,701],[728,45,1448,701]])
tr=np.load(R/'analysis/evidence_physics_samples.npz');p=tr['penetration_m']*1000
ph=f['physics_v10']['plotted_data'];check('all_45822_states',len(tr['time_s'])==ph['stored_samples']==45822)
_,idx=np.unique(np.floor(tr['time_s']).astype(int),return_index=True)
check('all_replay_contact_maxima',ph['display_contact_bin_max_mm']==np.maximum.reduceat(p,idx).tolist())
check('replay_peak_preserved',float(p.max())==ph['stored_peak_mm'])
check('separate_1khz_audit',ph['audit_peak_mm']==d['fire_trace_summary']['physics_step_peak_penetration_mm'])
check('all_56_cleaning_stages',ph['all_cleaning_stages_retained']==56 and ph['cleaning_stage_maxima_mm']==[s['max_penetration_m']*1000 for s in d['large_task']['stages']])
u=json.loads((R/'evidence/E09_incremental_offline_checks.json').read_text());check('12_update_checks',len(u['checks'])==12)
for name,rec in f.items():
    check('artifact_hash_'+name,all(hashlib.sha256((R/'figures'/f'{name}.{ext}').read_bytes()).hexdigest()==h for ext,h in rec['outputs'].items()))
report={'passed':all(checks.values()),'check_count':len(checks),'checks':checks,'new_empirical_trials':0}
(R/'qa/reproduction_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2));assert report['passed']
