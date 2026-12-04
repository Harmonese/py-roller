"""Offline checks for the isolated API experiment; no credentials or requests."""
import importlib.util
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/ctc_llm_api.py'
spec=importlib.util.spec_from_file_location('ctc_llm_api',path)
api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)


@pytest.fixture
def payload():
    return dict(lyrics=[dict(line_id='L01',text='hello'),dict(line_id='L02',text='hello')],
        evidence=[dict(id='T0',s=1.,e=1.2),dict(id='T1',s=5.,e=5.2)])


def row(line,a,b,status='matched'):
    return dict(line_id=line,evidence_start_id=a,evidence_end_id=b,status=status,reason='evidence')


def test_repeated_instances_and_evidence_time_mapping(payload):
    pred=dict(alignments=[row('L01','T0','T0'),row('L02','T1','T1')])
    rows=api.validate(pred,payload)
    assert [r['start'] for r in rows]==[1.,5.]
    assert rows[0]['text']==rows[1]['text']=='hello'


@pytest.mark.parametrize('rows',[
    [row('L01','invented','T0'),row('L02',None,None,'unlocated')],
    [row('L01',None,None),row('L02',None,None,'unlocated')],
    [row('L02','T0','T0'),row('L01','T1','T1')],
])
def test_malformed_model_output_is_not_silently_accepted(payload,rows):
    with pytest.raises(ValueError):api.validate(dict(alignments=rows),payload)


def test_regression_preserved_as_diagnostic(payload):
    rows=api.validate(dict(alignments=[row('L01','T1','T1'),row('L02','T0','T0')]),payload)
    assert rows[1]['structural_issues']==['onset_order_regression']


def test_empty_model_text_is_failure_not_reasoning_as_prediction():
    with pytest.raises(ValueError):api.extract(dict(choices=[dict(message=dict(content='',reasoning_content='guess'))]))


def test_metrics_separate_missing_from_large_time_error():
    refs=[dict(start=1.,text='a'),dict(start=10.,text='b')]
    result=api.stats({0:dict(start=4.,end=6.)},refs)
    assert result['unlocated']==1 and result['over_half_second']==1 and result['over_two_seconds']==1
    assert result['within_half_second']==0
