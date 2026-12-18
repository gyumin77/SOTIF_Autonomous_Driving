#!/usr/bin/env python3
"""Offline A/B/C YOLO lane2 detection comparison on SAVED FILTERED camera images.

Run with the Ubuntu GPU venv. Does not modify ROS or re-run Gazebo.
Both enhancement methods are evaluated with identical model/conf/imgsz inputs.
Each variant starts with fresh temporal gamma state per continuous image sequence.
"""
import argparse,csv,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from effects_adaptive import AdaptiveGamma

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True,help='Directory with filtered*.jpg/png in chronological name order')
    p.add_argument('--model',type=Path,default=Path.home()/'AI_driving/best.pt')
    p.add_argument('--output',type=Path,default=HERE/'offline_comparison_results')
    p.add_argument('--device',default='cpu')
    p.add_argument('--imgsz',type=int,default=640)
    a=p.parse_args()
    import cv2,numpy as np
    from ultralytics import YOLO
    images=sorted(p for p in a.input.iterdir() if p.suffix.lower() in ('.jpg','.png','.jpeg') and (p.name.startswith('filtered') or p.name.startswith('frame')))
    if not images:p.error('No filtered*/frame* images in input directory')
    if not a.model.is_file():p.error('Model not found: '+str(a.model))
    model=YOLO(str(a.model))
    fixed_lut=np.clip((np.arange(256,dtype=np.float32)/255.0)**(1/1.8)*255.0,0,255).astype(np.uint8)
    clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    adaptive=AdaptiveGamma()
    def fixed(im):
        bright=cv2.LUT(im,fixed_lut)
        lab=cv2.cvtColor(bright,cv2.COLOR_BGR2LAB)
        l,b,c=cv2.split(lab)
        return cv2.cvtColor(cv2.merge((clahe.apply(l),b,c)),cv2.COLOR_LAB2BGR)
    records=[];a.output.mkdir(parents=True,exist_ok=True)
    for idx,path in enumerate(images):
        im=cv2.imread(str(path))
        if im is None:continue
        enhanced=adaptive.enhance(im)
        variants={'filter_only':im,'fixed_gamma_clahe':fixed(im),'adaptive_gamma_clahe':enhanced}
        for variant,x in variants.items():
            preds=model.predict(x,conf=0.25,imgsz=a.imgsz,device=a.device,verbose=False)
            scores=[];masks=[]
            res=preds[0]
            if res.boxes is not None:
                for j,b in enumerate(res.boxes):
                    if str(model.names[int(b.cls.item())])=='lane2':
                        scores.append(float(b.conf.item()))
                        masks.append(res.masks is not None and res.masks.data is not None and j<len(res.masks.data))
            best=max(scores,default=0.0)
            records.append(dict(frame=path.name,variant=variant,best_lane2_score=round(best,5),
                lane2_conf05=int(best>=0.5),lane2_mask_conf05=int(any(sc>=0.5 and mk for sc,mk in zip(scores,masks))),
                gamma=round(adaptive.gamma,4) if variant=='adaptive_gamma_clahe' else (1.8 if variant=='fixed_gamma_clahe' else 1.0),
                roi_p50=adaptive.last_p50))
        print(f'[{idx+1}/{len(images)}] {path.name} gamma={adaptive.gamma:.3f}',flush=True)
    with (a.output/'offline_per_frame.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    summary=[]
    for arm in ('filter_only','fixed_gamma_clahe','adaptive_gamma_clahe'):
        rr=[r for r in records if r['variant']==arm]
        summary.append(dict(arm=arm,frames=len(rr),lane2_detected=sum(int(r['lane2_conf05']) for r in rr),
            lane2_with_mask=sum(int(r['lane2_mask_conf05']) for r in rr),
            mean_score=round(sum(float(r['best_lane2_score']) for r in rr)/len(rr),4)))
    (a.output/'offline_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Saved',a.output,'\n',json.dumps(summary,ensure_ascii=False,indent=2))
    print('CAUTION: adjacent frames are not independent trials; score is not lane accuracy or driving success.')
if __name__=='__main__':main()
