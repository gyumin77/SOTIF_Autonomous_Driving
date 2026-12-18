#!/usr/bin/env python3
"""ROI-luminance adaptive gamma (candidate V3) + LAB-L CLAHE.

Not AGCWD; this is a compact experimentally tunable ROI percentile controller.
Gamma convention matches existing Gamma 1.8: output = 255*(input/255)**(1/gamma).
No simulation lighting parameters or vehicle truth are used.
"""
import cv2
import numpy as np

class AdaptiveGamma:
    def __init__(self, min_gamma=1.0, max_gamma=1.8, dark_p50=45.0,
                 light_p50=110.0, smoothing=0.25, max_step=0.12,
                 clahe_clip=2.0, clahe_grid=8):
        if not (0 < min_gamma <= max_gamma and 0 < dark_p50 < light_p50 <= 255):
            raise ValueError('Gamma / brightness range invalid')
        if not (0 < smoothing <= 1 and max_step > 0):
            raise ValueError('Smoothing / step invalid')
        self.min_gamma=float(min_gamma);self.max_gamma=float(max_gamma)
        self.dark_p50=float(dark_p50);self.light_p50=float(light_p50)
        self.smoothing=float(smoothing);self.max_step=float(max_step)
        self.clahe=cv2.createCLAHE(clipLimit=clahe_clip,tileGridSize=(clahe_grid,clahe_grid))
        self.gamma=None
        self.last_p50=None;self.last_p95=None;self.last_target=None
        self._lut_gamma=None;self._lut=None

    def brightness(self, frame):
        if not (isinstance(frame,np.ndarray) and frame.ndim==3 and frame.shape[2]==3 and frame.dtype==np.uint8):
            raise ValueError('Expected BGR8 image')
        h,w=frame.shape[:2]
        # Lower-center region: reduce sky / horizon / headlight glare influence.
        y0,y1=int(h*.58),max(int(h*.92),int(h*.58)+1)
        x0,x1=int(w*.12),max(int(w*.88),int(w*.12)+1)
        sample=frame[y0:y1:3,x0:x1:3]
        if sample.size==0:sample=frame[::3,::3]
        gray=cv2.cvtColor(sample,cv2.COLOR_BGR2GRAY)
        return float(np.percentile(gray,50)),float(np.percentile(gray,95))

    def target_gamma(self,p50):
        t=float(np.clip((p50-self.dark_p50)/(self.light_p50-self.dark_p50),0.0,1.0))
        # gamma=1.8 in dark scenes, transitions continuously to identity=1.0.
        return self.max_gamma-(self.max_gamma-self.min_gamma)*t

    def update(self,frame):
        p50,p95=self.brightness(frame)
        target=self.target_gamma(p50)
        if self.gamma is None:
            gamma=target
        else:
            desired=self.gamma+self.smoothing*(target-self.gamma)
            gamma=float(np.clip(desired,self.gamma-self.max_step,self.gamma+self.max_step))
        self.gamma=float(np.clip(gamma,self.min_gamma,self.max_gamma))
        self.last_p50,self.last_p95,self.last_target=p50,p95,target
        return self.gamma

    def enhance(self,frame):
        gamma=self.update(frame)
        lut_gamma=round(gamma,3)
        if self._lut is None or self._lut_gamma!=lut_gamma:
            levels=np.arange(256,dtype=np.float32)/255.0
            self._lut=np.clip(np.power(levels,1.0/lut_gamma)*255.0,0,255).astype(np.uint8)
            self._lut_gamma=lut_gamma
        bright=cv2.LUT(frame,self._lut)
        lab=cv2.cvtColor(bright,cv2.COLOR_BGR2LAB)
        L,A,B=cv2.split(lab)
        L=self.clahe.apply(L)
        return cv2.cvtColor(cv2.merge((L,A,B)),cv2.COLOR_LAB2BGR)
