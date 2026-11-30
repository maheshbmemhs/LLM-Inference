import pytest
from scripts.calibrate import build


def test_calibration_rejects_mixed_revision_and_uses_p90():
    row={'profile':'1g.10gb','model_revision':'abc','prompt_tokens':128,'cached_tokens':0,'concurrency':0,
         'prefill_ms':10,'lookup_ms':2,'overhead_ms':4,'bandwidth_bytes_per_ms':100,'transfer_startup_ms':1,'decode_ms':20}
    table=build([row,{**row,'prefill_ms':30}],'1g.10gb','abc')
    assert table['samples'][0]['prefill_ms']==30
    assert table['source']=='measured'
    with pytest.raises(ValueError):
        build([row,{**row,'model_revision':'def'}],'1g.10gb','abc')
