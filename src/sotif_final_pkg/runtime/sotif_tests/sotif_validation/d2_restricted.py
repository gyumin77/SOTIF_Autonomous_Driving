"""Bounded D2 alternatives evaluated on unchanged recorded perspective candidates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from evaluate_projected_accuracy_v411 import (ROOT, camera_setup, distribution, p3d_series,
                                               reference)
from qualify_fallback_v2 import read_candidates
from summarize_observe import jsonl
from visibility_v411 import EVAL_ROWS, VISIBLE

RADIUS_PX = 14.
WIDTH_STEP_PX = 12.
CURVE_PX = 12.
PROVENANCE_MAX_AGE = .20


def spatial(candidate):
    if candidate.get('evidence') != 'dual_candidate':
        return None
    sides = [candidate.get(side,{}) for side in ('left','right')]
    for obs in sides:
        if obs.get('kind') != 'measured' or tuple(obs.get('rows',())) == ():
            return None
        xs = np.asarray(obs['xs'])
        rows = obs['rows']
        if len(xs) != 3 or not np.isfinite(xs).all() or len(rows)<8:
            return None
        if any(not 12<=x<627 or not VISIBLE[y,int(round(x))] for x,y in zip(xs,EVAL_ROWS)):
            return None
        if any(min(abs(y-row) for row in rows)>12. for y in EVAL_ROWS):
            return None
    xy = np.asarray([obs['xs'] for obs in sides])
    width = xy[1]-xy[0]
    center = xy.mean(axis=0)
    return xy if np.all((width>=45.) & (width<=370.)) and abs(np.diff(center,2)[0])<=CURVE_PX else None


def temporal(window):
    if len(window)!=3:
        return False
    values = [x[2] for x in window]
    for (first_t,first_ns,_),(last_t,last_ns,_) in zip(window,window[1:]):
        if not .0 < last_t-first_t <= PROVENANCE_MAX_AGE or not .0 < (last_ns-first_ns)/1e9<=PROVENANCE_MAX_AGE:
            return False
    for a,b in zip(values,values[1:]):
        if np.max(abs(a-b))>RADIUS_PX or np.max(abs(np.diff(a,axis=0)-np.diff(b,axis=0)))>WIDTH_STEP_PX:
            return False
    return True


def unavailable(items, acceptance):
    samples = [x for x in items if x['phase']=='blackout']
    longest=total=0.
    running=0.
    selected=lambda x:x['stamp_ns'] in acceptance or x['original_state']=='NORMAL'
    for a,b in zip(samples,samples[1:]):
        dt=b['offset_s']-a['offset_s']
        if selected(a):
            running=0.
        else:
            total+=dt
            running+=dt
            longest=max(longest,running)
    return dict(observed_span_s=samples[-1]['offset_s']-samples[0]['offset_s'],
                max_unavailable_s=longest,total_unavailable_s=total,
                terminal_qualified=samples[-1]['stamp_ns'] in acceptance)


def evaluate_stream(path):
    frames=jsonl(path)
    paths={name:{} for name in ('spatial','spatial_temporal')}
    window=[]
    for item in frames:
        pred=item['methods']['perspective']
        points=spatial(pred)
        if points is None:
            window.clear()
            continue
        now,stamp=item['offset_s'],item['stamp_ns']
        window.append((now,stamp,points))
        window=window[-3:]
        if item['phase']!='blackout':
            continue
        if pred['duration_ms']>200.:
            continue
        paths['spatial'][stamp]=points
        if temporal(window):
            paths['spatial_temporal'][stamp]=points
    rows={name:dict(accepted_frames=len(path),**unavailable(frames,path)) for name,path in paths.items()}
    return paths,rows


def audit_reference(selected,trial):
    geo=json.loads((ROOT/'lane_monitor/data/vehicle_geometry.json').read_text())
    data=json.loads((ROOT/'lane_monitor/data/lane_boundaries.json').read_text())['boundaries']
    contours={label:np.asarray(data[key]['world_xy_m']) for label,key in (('left','center'),('right','outer'))}
    camera,k=camera_setup()
    poses,stamps=p3d_series(trial/'input_bag/input_bag_0.db3',geo)
    output={}
    for name,items in selected.items():
        errors=defaultdict(list)
        fully_visible=out_of_sensor=no_reference=0
        for stamp, xy in items.items():
            ref=reference(stamp,poses,stamps,camera,k,contours)
            if ref is None:
                no_reference+=1
                continue
            fully_visible+=int(all(a and a['sensor_visible'] for sides in ('left','right') for a in ref[sides]))
            for index,(left,right) in enumerate(zip(ref['left'],ref['right'])):
                for j,(side,edge) in enumerate((('left',left),('right',right))):
                    if edge and edge['sensor_visible']:
                        errors[side].append(xy[j,index]-edge['x'])
                    elif edge:
                        out_of_sensor+=1
                if left and right and left['sensor_visible'] and right['sensor_visible']:
                    errors['center'].append(xy[:,index].mean()-(left['x']+right['x'])/2.)
        output[name]=dict(fully_visible=fully_visible,offscreen_claims=out_of_sensor,
                          missing=no_reference, metrics={k:distribution(errors[k]) for k in ('left','right','center')})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.workspace
    results={}
    for directory in ('perception_original_b_fixed','perception_v49','perception_heldout','perception_v49_trial03'):
        path=root/directory/'frames.jsonl'
        selected,result=evaluate_stream(path)
        if directory=='perception_heldout':
            trial=ROOT/'validation_results/sotif_completion_20261207/b2_validation/trial_03'
            for name,row in audit_reference(selected,trial).items():
                result[name]['projection']=row
        results[directory]=result
    args.output.write_text(json.dumps(dict(
        authoritative_control=False,environmental_conditions=1,
        review='Trial 03 projection only; recorded candidate timings cannot certify actuator-time freshness',
        results=results),indent=2)+'\n')


if __name__=='__main__':
    main()
