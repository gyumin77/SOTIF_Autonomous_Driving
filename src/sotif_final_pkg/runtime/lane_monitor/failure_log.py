"""Failure snapshots and passive evidence journal (simulation receipt times)."""
import copy
import csv
import json
from collections import deque
from map_utils import save_json


class FailureLog:
    def __init__(self, path, tracker, window=2.):
        self.path, self.tracker, self.window = path, tracker, window
        self.history = deque(maxlen=2000)
        self.evidence_file = (path/'evidence.jsonl').open('w')
        self.sequence = 0
        self.sync()

    def evidence(self, topic, message_type, payload, stamp, epoch):
        self.sync()
        self.sequence += 1
        item = dict(sequence=self.sequence, topic=topic, message_type=message_type,
                    receipt_sim_stamp_s=stamp, epoch=epoch, payload=payload)
        self.evidence_file.write(json.dumps(item, allow_nan=False)+'\n')
        self.evidence_file.flush()
        self.history.append(item)
        for event in self.tracker.events:
            if event['epoch'] == epoch and event['start_stamp_s']-self.window <= stamp <= event['failure_stamp_s']+self.window:
                event.setdefault('evidence_sequences', []).append(self.sequence)
        self.sync()

    def sync(self):
        for event in self.tracker.events:
            if 'evidence_sequences' not in event:
                event['evidence_sequences'] = [i['sequence'] for i in self.history
                    if i['epoch'] == event['epoch'] and event['start_stamp_s']-self.window <= i['receipt_sim_stamp_s'] <= event['failure_stamp_s']+self.window]
                event['evidence_note'] = ('References evidence.jsonl; window starts before departure and ends after confirmation. '
                                          'Full session journal is authoritative if the 2000-message preview buffer overflows. '
                                          'Missing topics or truncated post-window are unavailable evidence, not proof of a perception error.')
        save_json(self.path/'failures.json', self.tracker.events)
        with (self.path/'failures.csv').open('w', newline='') as stream:
            fields = ['id', 'epoch', 'start_stamp_s', 'failure_stamp_s', 'duration_s', 'last_outside_stamp_s',
                      'end_stamp_s', 'end_reason', 'position', 'wheel_states', 'root_cause', 'evidence_sequences']
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for event in self.tracker.events:
                writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k,v in event.items()})

    def close(self):
        self.sync()
        self.evidence_file.close()
