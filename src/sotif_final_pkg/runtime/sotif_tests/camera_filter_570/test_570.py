#!/usr/bin/env python3
from __future__ import annotations
import contextlib, csv, io, json, pathlib, subprocess, sys, tempfile, unittest
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tracking_core import load_cases
import report_570

class BatchTests(unittest.TestCase):
    def test_570_cartesian(self):
        rows=load_cases(HERE/'cases_570.csv')
        self.assertEqual(len(rows),570)
        self.assertEqual(len({r['case_id'] for r in rows}),570)
    def test_full_plan(self):
        p=subprocess.run([sys.executable,str(HERE/'run_three_laps.py'),'plan','--mode','full'],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        plan=json.loads(p.stdout)
        self.assertEqual(plan['conditions'],570)
        self.assertEqual(plan['max_planned_laps'],1710)
    def test_all_3x3_positions(self):
        rows=load_cases(HERE/'cases_570.csv')
        positions={(r['glare_row'], r['glare_side']) for r in rows if r['glare_side']!='none'}
        self.assertEqual(positions, {(v,h) for v in ('top','middle','bottom') for h in ('left','center','right')})
    def test_legacy_case_ids_still_present(self):
        with (HERE/'cases_570.csv').open(newline='',encoding='utf-8') as fd:
            rows=list(csv.DictReader(fd))
        self.assertIn('CASE_0799', {r['case_id'] for r in rows})
        self.assertIn('CASE_1996', {r['case_id'] for r in rows})
    def test_no_motion_recorded_as_experiment_failure(self):
        src=(HERE/'run_three_laps.py').read_text()
        self.assertIn("status='DRIVING_FAILURE';reason='No vehicle motion",src)
        self.assertNotIn("status='INVALID_SETUP';reason='No actual vehicle motion",src)
    def test_report_and_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t)
            p=root/'three_lap_a/CASE_3193';p.mkdir(parents=True)
            (p/'case_result.json').write_text(json.dumps({'case_id':'CASE_3193','outcome':'DRIVING_FAILURE','laps_completed':0}))
            rows,s=report_570.analyze(root,HERE/'cases_570.csv')
            self.assertEqual(s['attempted'],1)
            self.assertEqual(s['not_run'],569)
            self.assertEqual(s['driving_failure'],1)
            p2=root/'three_lap_b/CASE_3193';p2.mkdir(parents=True)
            (p2/'case_result.json').write_text(json.dumps({'case_id':'CASE_3193','outcome':'THREE_LAPS_COMPLETE','laps_completed':3}))
            rows,s=report_570.analyze(root,HERE/'cases_570.csv')
            self.assertEqual(s['three_laps_complete'],1)
            self.assertEqual(len(s['duplicate_history']),1)

if __name__=='__main__':unittest.main(verbosity=2)
