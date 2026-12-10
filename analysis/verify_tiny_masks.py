"""Recompute E42 populations and aggregate residuals from the distributed arrays."""
from pathlib import Path
import json
import numpy as np

R = Path(__file__).resolve().parents[1]
E = R / 'evidence/tiny_r2_reaudit'
report = json.loads((E / 'geometry_report.json').read_text())
data = np.load(E / 'residuals_and_masks.npz', allow_pickle=False)
checks = {}
for row in report['per_frame']:
    frame = row['frame']
    source = data[f'source_{frame}']
    evaluated = data[f'evaluated_{frame}']
    checks[f'frame_{frame}_populations'] = bool(source.sum() == row['source_valid_pixels'] and evaluated.sum() == row['pixels'])
    checks[f'frame_{frame}_subset'] = bool(np.all(~evaluated | source))
for group in ('all_room', 'opaque_structures'):
    a = data[group]
    expected = report[group]
    checks[f'{group}_aggregate'] = bool(len(a) == expected['pixels'] and
        np.median(a) == expected['median_abs_z_m'] and
        np.percentile(a, 90) == expected['p90_abs_z_m'] and
        np.mean(a < .05) == expected['within_5cm_fraction'])
checks['total_source_rays'] = sum(int(data[f"source_{r['frame']}"].sum()) for r in report['per_frame']) == 517755
checks['total_evaluated_rays'] = sum(int(data[f"evaluated_{r['frame']}"].sum()) for r in report['per_frame']) == 497277
checks['frame_478_empty'] = not data['source_478'].any() and not data['evaluated_478'].any()
result = {'passed': all(checks.values()), 'check_count': len(checks), 'checks': checks,
          'source_valid_rays': 517755, 'evaluated_rays': 497277, 'coverage': 497277 / 517755,
          'new_trials': 0}
(R / 'qa/tiny_mask_reproduction.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k:v for k,v in result.items() if k != 'checks'}, indent=2))
assert result['passed']
