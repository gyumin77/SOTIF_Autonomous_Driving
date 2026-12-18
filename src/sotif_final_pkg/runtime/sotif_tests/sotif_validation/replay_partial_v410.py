"""Replay historical accepted dual seeds + shadow partial decisions, not a full tracker replay."""
import argparse,json,csv
from pathlib import Path
import cv2
from core_v46 import LaneMeasure,H,ROWS,ROI_START
from partial_policy_v410 import PartialPolicy
from collections import Counter
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    frames=json.loads((a.input/'frames.json').read_text()); policy=PartialPolicy(); rows=[]; panels=[]
    for n,f in enumerate(frames,1):
        now=f['blackout_offset_s']; stamp=f['stamp_ns']*1e-9
        accepted=any(f['counters'].get(k,0) for k in ('search_lower_dual_accepted','search_global_dual_accepted'))
        image=cv2.imread(str(a.input/'images'/(f['name']+'_camera.png')))
        if image is None: raise ValueError(f['name'])
        if accepted:
            c=next(s['candidate'] for s in f['searches'] if s['candidate'] and s['candidate']['kind'] in ('LOWER_DUAL','GLOBAL_DUAL'))
            assert policy.seed(LaneMeasure(**c),now,stamp)
            result=dict(state='DUAL_SEED',reason='historical_accepted_dual')
        else: result=policy.estimate(image,now,stamp)
        rows.append(dict(frame=n,offset_s=now,original_no_candidate=not any(s['candidate'] for s in f['searches']),**result))
        if not accepted:
            panel=cv2.warpPerspective(image,H,(640,480))[ROI_START:].copy()
            if result['state']=='PARTIAL_TRACKING':
                for key,color in [('rights',(255,255,0)),('inferred_centers',(0,255,255)),('inferred_lefts',(180,180,180))]:
                    pts=np.rint(np.column_stack((result[key],ROWS))).astype(np.int32)
                    if key=='rights': cv2.polylines(panel,[pts],False,color,2)
                    else:
                        for x,y in pts:
                            if 0<=x<640: cv2.circle(panel,(x,y),4,color,1)
            panel=cv2.copyMakeBorder(panel,27,0,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
            cv2.putText(panel,f'{n:02d} {now:.3f}s {result["state"]} {result["reason"]}',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
            panels.append(panel);cv2.imwrite(str(a.output/f'frame_{n:02d}.png'),panel)
    (a.output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (a.output/'results.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    if len(panels)%2: panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(a.output/'contact_sheet.png'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
    print('Historical states:',dict(Counter(r['state'] for r in rows)))
    no=[r for r in rows if r['original_no_candidate']]; print('Original no-candidate:',len(no),'bounded partial:',sum(r['state']=='PARTIAL_TRACKING' for r in no))
    print('No center ground truth. No full state-machine replay, no continuity PASS, no control.')
if __name__=='__main__':main()
