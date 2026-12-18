#!/usr/bin/env python3
"""No ROS required: 570 exact case checks + synthetic 640x480 performance."""
from pathlib import Path
import csv
import time
from types import SimpleNamespace
import unittest

import numpy as np
from filter_camera import find_case, transform_payload
from effects import apply_environment
from effects_fast_v3 import brightness_lut, brightness_only, extract_rgb_fast

HERE = Path(__file__).resolve().parent


def fake_image(img, encoding='rgb8', pad=0):
    height,width,_=img.shape
    body = img if encoding=='rgb8' else img[:, :, ::-1].copy()
    if pad:
        source=np.zeros((height,width*3+pad),dtype=np.uint8)
        source[:, :width*3]=body.reshape(height,width*3)
        data=source.tobytes()
    else:
        data=body.tobytes()
    return SimpleNamespace(height=height,width=width,step=width*3+pad,
                           encoding=encoding,data=data)


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (HERE/'cases_570.csv').open(encoding='utf-8',newline='') as fd:
            cls.ids=[r['case_id'] for r in csv.DictReader(fd)]
        cls.rng=np.random.default_rng(7612)
        cls.rgb=cls.rng.integers(0,256,(48,64,3),dtype=np.uint8)

    def test_all_570_effects_exact(self):
        self.assertEqual(len(self.ids),570)
        for case_id in self.ids:
            case=find_case(case_id,HERE/'cases_570.csv')
            expected=apply_environment(self.rgb,case)
            lut=brightness_lut(str(case['brightness_pct'])) if brightness_only(case) else None
            for enc in ('rgb8','bgr8'):
                for padding in (0,5):
                    with self.subTest(case=case_id, enc=enc, padding=padding):
                        image=fake_image(self.rgb,enc,padding)
                        result=transform_payload(image,case,lut)
                        expected_bytes=(expected[:, :, ::-1].tobytes() if enc=='bgr8' else expected.tobytes())
                        self.assertEqual(result,expected_bytes)
                        self.assertEqual(len(result),image.width*image.height*3)

    def test_3x3_glare_center_locations(self):
        # With black input, the argmax of each Gaussian is the requested
        # screen location. This is not a physical sun-angle model.
        rgb=np.zeros((120,160,3),dtype=np.uint8)
        cases=list(csv.DictReader((HERE/'cases_570.csv').open(encoding='utf-8',newline='')))
        centers={'left':.25,'center':.50,'right':.75}
        rows={'top':.20,'middle':.50,'bottom':.80}
        for vertical, vfrac in rows.items():
            for horizontal,hfrac in centers.items():
                record=next(c for c in cases if c['brightness_pct']=='100' and c['color']=='white'
                            and c['glare_row']==vertical and c['glare_side']==horizontal
                            and float(c['glare_alpha'])==.7)
                case=find_case(record['case_id'], HERE/'cases_570.csv')
                image=apply_environment(rgb,case)
                ys,xs=np.unravel_index(np.argmax(image[:,:,0]),image.shape[:2])
                self.assertLessEqual(abs(xs/(159)-hfrac),.03)
                self.assertLessEqual(abs(ys/(119)-vfrac),.03)
    def test_original_top_glare_mathematics_unchanged(self):
        rgb=self.rgb
        cases=list(csv.DictReader((HERE/'cases_570.csv').open(encoding='utf-8',newline='')))
        row=next(c for c in cases if c['glare_row']=='top' and c['glare_side']=='center'
                 and c['color']=='white' and c['brightness_pct']=='100' and float(c['glare_alpha'])==.7)
        case=find_case(row['case_id'], HERE/'cases_570.csv')
        height,width=rgb.shape[:2]
        x=(np.arange(width,dtype=np.float32)/max(width-1,1)-.5)/.18
        y=(np.arange(height,dtype=np.float32)/max(height-1,1)-.2)/.24
        alpha=.7*np.exp(-.5*(y[:,None]**2+x[None,:]**2))
        expected=np.clip(rgb.astype(np.float32)*(1-alpha[:,:,None])+255*alpha[:,:,None],0,255).astype(np.uint8)
        self.assertTrue(np.array_equal(apply_environment(rgb,case),expected))
    def test_bypass_keeps_original(self):
        case=find_case('CASE_0799',HERE/'cases_570.csv')
        img=fake_image(self.rgb,encoding='bgr8',pad=4)
        self.assertEqual(transform_payload(img,case,bypass=True),img.data)

    def test_rejects_unsupported_encoding(self):
        case=find_case('CASE_0799',HERE/'cases_570.csv')
        img=fake_image(self.rgb)
        img.encoding='mono8'
        with self.assertRaises(ValueError):
            transform_payload(img,case,brightness_lut('70'))

    def test_case_id(self):
        with self.assertRaises(ValueError):
            find_case('CASE_999999',HERE/'cases_570.csv')


def benchmark():
    frame = np.random.default_rng(570).integers(0,256,(480,640,3),dtype=np.uint8)
    img=fake_image(frame)
    cases=['CASE_0799','CASE_0803','CASE_6146','CASE_6155']
    print('Synthetic 640x480 / offline image effect only; NO ROS transport or YOLO timing')
    for case_id in cases:
        case=find_case(case_id,HERE/'cases_570.csv')
        lut=brightness_lut(str(case['brightness_pct'])) if brightness_only(case) else None
        times=[]
        # 20 operations after cache warmup
        transform_payload(img,case,lut)
        for _ in range(20):
            t0=time.perf_counter_ns()
            transform_payload(img,case,lut)
            times.append((time.perf_counter_ns()-t0)*1e-6)
        print(f'{case_id} brightness={case["brightness_pct"]} color={case["color"]} '
              f'glare={case["glare_side"]}/{case["glare_alpha"]}: '
              f'median {np.median(times):.3f}ms p95 {np.quantile(times,.95):.3f}ms '
              f'(30fps frame budget 33.333ms)')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--benchmark', action='store_true')
    args=p.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(FilterTests)
    runner=unittest.TextTestRunner(verbosity=2)
    result=runner.run(suite)
    if result.wasSuccessful() and args.benchmark:
        benchmark()
    if not result.wasSuccessful():
        raise SystemExit(1)
