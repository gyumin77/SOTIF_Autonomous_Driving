#!/usr/bin/env python3
"""Generate comparison screenshots + per-frame Adaptive Gamma metadata, no YOLO needed."""
import argparse,csv,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from effects_adaptive import AdaptiveGamma

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True,help='Folder with filtered_*.jpg/png')
    p.add_argument('--output',type=Path,default=HERE/'preview_results')
    a=p.parse_args()
    import cv2,numpy as np
    paths=sorted([q for q in a.input.iterdir() if q.name.startswith('filtered_') and q.suffix.lower() in ('.jpg','.jpeg','.png')])
    if not paths:p.error('No filtered_*.jpg/png in input')
    a.output.mkdir(parents=True,exist_ok=True)
    adaptive=AdaptiveGamma()
    lut=np.clip(np.power(np.arange(256,dtype=np.float32)/255.0,1.0/1.8)*255,0,255).astype(np.uint8)
    clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    def fixed(img):
        b=cv2.LUT(img,lut)
        L=cv2.cvtColor(b,cv2.COLOR_BGR2LAB)
        x,y,z=cv2.split(L)
        return cv2.cvtColor(cv2.merge((clahe.apply(x),y,z)),cv2.COLOR_LAB2BGR)
    picks={0,len(paths)//2,len(paths)-1};boards=[];records=[]
    for i,path in enumerate(paths):
        img=cv2.imread(str(path));aimg=adaptive.enhance(img);fimg=fixed(img)
        records.append(dict(frame=path.name,roi_p50=adaptive.last_p50,
           roi_p95=adaptive.last_p95,adaptive_gamma=round(adaptive.gamma,4),
           fixed_gamma=1.8,raw_mean=round(float(img.mean()),2),
           fixed_mean=round(float(fimg.mean()),2),adaptive_mean=round(float(aimg.mean()),2)))
        if i in picks:
            panels=[]
            for title,im in [('Filtered',img),('Fixed Gamma 1.8 + CLAHE',fimg),('Adaptive Gamma + CLAHE',aimg)]:
                small=cv2.resize(im,(480,270));r=np.zeros((306,480,3),dtype=np.uint8);r[:270]=small
                cv2.putText(r,title,(10,295),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1,cv2.LINE_AA)
                panels.append(r)
            boards.append(cv2.hconcat(panels))
    if boards:cv2.imwrite(str(a.output/'preview_three_methods.jpg'),cv2.vconcat(boards))
    with (a.output/'gamma_per_frame.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print('Saved:',a.output, '| frames:',len(records),'| Adaptive gamma first/middle/last:',
      [records[i]['adaptive_gamma'] for i in sorted(picks)])
if __name__=='__main__':main()
