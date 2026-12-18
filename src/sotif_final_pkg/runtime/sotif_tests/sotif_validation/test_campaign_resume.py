from campaign_resume import SUCCESS, recover, status, write_json


def test_incomplete_invalid_and_complete_attempts_are_reconciled(tmp_path):
    row = dict(arm='A', case_id='CASE_6003')
    attempt = tmp_path / 'attempts' / 'A' / 'CASE_6003' / '1'
    attempt.mkdir(parents=True)
    write_json(attempt / 'attempt.json', dict(id='interrupted'))
    assert status(tmp_path, [row]) == [row]
    assert recover(tmp_path, 'A', 'CASE_6003')[0]['outcome'] == 'INVALID_SETUP'

    complete = attempt.parent / '2'
    case = complete / 'two_lap_measured' / 'CASE_6003'
    case.mkdir(parents=True)
    write_json(complete / 'attempt.json', dict(id='completed'))
    write_json(case / 'case_result.json', dict(case_id='CASE_6003', outcome=SUCCESS,
                                              lane_map_reviewed=True))
    assert status(tmp_path, [row]) == []
    assert status(tmp_path, [row]) == []
    assert len(recover(tmp_path, 'A', 'CASE_6003')) == 2
