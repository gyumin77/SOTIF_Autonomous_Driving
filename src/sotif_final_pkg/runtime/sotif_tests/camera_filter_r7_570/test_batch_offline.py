"""No ROS or simulator required. Mock fixtures, not real driving results."""
import tempfile, csv, json, unittest
from pathlib import Path
from unittest.mock import patch
import run_r7_570 as b

class TestBatch(unittest.TestCase):
    def test_catalog_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cat=root/'cases.csv'
            with cat.open('w',newline='') as f:
                w=csv.writer(f); w.writerow(['case_id','brightness_pct']); w.writerows((f'CASE_{i:04}',30) for i in range(570))
            with patch.object(b,'CATALOG',cat): rows=b.selection()
            self.assertEqual(len(rows),570)
            attempt=root/'runs'/rows[0]['case_id']/'attempt_1'; attempt.mkdir(parents=True)
            self.assertIsNone(b.completed(root,rows[0]['case_id']))
            b.write_json(attempt/'completion.json',{'case_id':rows[0]['case_id'],'outcome':'THREE_LAPS_COMPLETE','returncode':0,'laps_completed':3})
            self.assertIsNotNone(b.completed(root,rows[0]['case_id']))
            b.report(root,rows)
            self.assertEqual(b.read_json(root/'summary.json')['completed'],1)
            self.assertEqual(b.read_json(root/'summary.json')['outcomes']['NOT_RUN'],569)
    def test_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            records=[dict(event='COMMAND_REQUEST',mode='NORMAL',speed=4.4,upper=False),dict(event='COMMAND_REQUEST',mode='R7_PREDICTED',speed=4.4,upper=True),dict(event='COMMAND_REQUEST',mode='STOP',speed=0,upper=False)]
            (root/'r7.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))
            (root/'guard.log').write_text(json.dumps(dict(event='GUARD_OUTPUT',source='R7_PREDICTED',speed=4.4))+'\n')
            self.assertEqual(b.metrics(root),dict(r7_requests=1,r7_upper_requests=1,r7_nonzero_output_transitions=1))
    def test_invalid_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cases.csv'; p.write_text('case_id\nCASE_1996\n')
            with patch.object(b,'CATALOG',p):
                with self.assertRaises(ValueError): b.selection()
    def test_original_speed(self):
        from r7_original_logic import NORMAL_SPEED,path_and_command
        self.assertAlmostEqual(NORMAL_SPEED,225/255*5)
        speed,steer,_=path_and_command([320,320,320]); self.assertAlmostEqual(speed,NORMAL_SPEED); self.assertAlmostEqual(steer,0)
if __name__=='__main__': unittest.main()
