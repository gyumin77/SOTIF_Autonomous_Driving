#!/usr/bin/env python3
"""Deterministic protocol validation: one 2-lap complete, <=3 attempts."""
import tempfile,unittest,sys,csv,json
from pathlib import Path
from unittest.mock import patch
import batch_two_laps as m

CASE=dict(case_id='CASE_X',brightness_pct='30',color='white',glare_row='top',glare_side='left',glare_alpha='0.7')
class ProtocolTests(unittest.TestCase):
 def test_success_first_attempt(self):
  rr=[dict(case_id='CASE_X',attempt=1,outcome='TWO_LAPS_COMPLETE')]
  out=m.summarize(rr,[CASE],'adaptive_gamma_clahe',3,1)[0]
  self.assertEqual((out['success_within_3'],out['complete_record'],out['first_attempt_success'],out['attempts']),(1,1,1,1))
 def test_success_second_attempt(self):
  rr=[dict(case_id='CASE_X',attempt=1,outcome='FOUR_WHEELS_OUT'),dict(case_id='CASE_X',attempt=2,outcome='TWO_LAPS_COMPLETE')]
  out=m.summarize(rr,[CASE],'adaptive_gamma_clahe',3,1)[0]
  self.assertEqual((out['success_within_3'],out['attempts'],out['first_attempt_success']),(1,2,0))
 def test_success_third_attempt(self):
  rr=[dict(case_id='CASE_X',attempt=i,outcome=o) for i,o in enumerate(('INCOMPLETE','FOUR_WHEELS_OUT','TWO_LAPS_COMPLETE'),1)]
  out=m.summarize(rr,[CASE],'adaptive_gamma_clahe',3,1)[0]
  self.assertEqual((out['success_within_3'],out['attempts'],out['complete_record']),(1,3,1))
 def test_three_failed_attempts(self):
  rr=[dict(case_id='CASE_X',attempt=i,outcome='INCOMPLETE') for i in (1,2,3)]
  out=m.summarize(rr,[CASE],'adaptive_gamma_clahe',3,1)[0]
  self.assertEqual((out['success_within_3'],out['complete_record'],out['attempts']),(0,1,3))
 def test_single_failed_attempt_still_pending(self):
  rr=[dict(case_id='CASE_X',attempt=1,outcome='FOUR_WHEELS_OUT')]
  out=m.summarize(rr,[CASE],'adaptive_gamma_clahe',3,1)[0]
  self.assertEqual((out['success_within_3'],out['complete_record'],out['attempts']),(0,0,1))
 def test_csv_roundtrip(self):
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'x.csv';m.writecsv(path,[dict(variant='filter_only',case_id='CASE_X')],m.ATTEMPT_FIELDS)
   self.assertEqual(m.loadcsv(path)[0]['case_id'],'CASE_X')

 def test_batch_retry_early_stop_and_failed_three(self):
  # Uses synthetic outcomes ONLY for unit-test validation. No Gazebo claim.
  with tempfile.TemporaryDirectory() as td:
   d=Path(td);cases=d/'cases.csv';out=d/'run'
   with cases.open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(CASE));w.writeheader()
    for cid in ('CASE_X','CASE_Y'):w.writerow({**CASE,'case_id':cid})
   prof=d/'profile.json'
   valid_launch=m.HERE/'stack_adaptive_only.launch.py'
   prof.write_text(json.dumps({'stack_launch_file':str(valid_launch)}),encoding='utf-8')
   results={'CASE_X':['FOUR_WHEELS_OUT','TWO_LAPS_COMPLETE'],
            'CASE_Y':['INCOMPLETE','INCOMPLETE','INCOMPLETE']}
   called=[]
   def fake_run(case,n,profile,root,timeout,motion_wait,stuck_timeout):
    cid=case['case_id'];called.append((cid,n))
    return {**CASE,'case_id':cid,'attempt':n,
            'outcome':results[cid][n-1],
            'distance_forward_m':'42.0','wall_seconds':'7.0'}
   argv=['batch_two_laps.py','run','--variant','adaptive_gamma_clahe',
         '--profile',str(prof),'--cases',str(cases),'--confirm-world-reset',
         '--output',str(out),'--between-attempt-s','0']
   with patch.object(sys,'argv',argv),patch.object(m,'run_attempt',side_effect=fake_run):
    m.main()
   self.assertEqual(called,[('CASE_X',1),('CASE_X',2),('CASE_Y',1),('CASE_Y',2),('CASE_Y',3)])
   rr=m.loadcsv(out/'case_results.csv')
   self.assertEqual([(r['case_id'],r['attempts'],r['success_within_3']) for r in rr],
                    [('CASE_X','2','1'),('CASE_Y','3','0')])
   self.assertEqual(json.loads((out/'summary.json').read_text())['success_within_3'],1)

 def test_extract_adaptive_runtime_log(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'driving_stack.log'
   p.write_text('[node] Lane mode NORMAL -> TRACKING\n'
      '[node] Lane mode TRACKING -> NORMAL\n'
      '[node] Lane mode NORMAL -> EXPIRED\n'
      'ADAPTIVE_METRIC n=10 gamma_mean=1.200 gamma_min=1.0 gamma_max=1.3 p50_mean=85.0 process_ms=2.0\n'
      'ADAPTIVE_METRIC n=30 gamma_mean=1.600 gamma_min=1.4 gamma_max=1.8 p50_mean=40.0 process_ms=4.0\n')
   out=m.extract_runtime_metrics(p)
   self.assertEqual(out['tracking_entries'],1)
   self.assertEqual(out['expired_entries'],1)
   self.assertEqual(out['adaptive_gamma_mean'],1.5)
   self.assertEqual(out['adaptive_processing_ms'],3.5)

if __name__=='__main__':unittest.main()
