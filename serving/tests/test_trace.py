import pytest
from serving.smoke import parse_events

A=b'{"kind":"bridge_ready","tid":"a","stamp":2}'
B=b'{"kind":"hetero","tid":"a","stamp":3}'

@pytest.mark.parametrize("raw",[
    b"BW_TRACE "+A+b"\nBW_TRACE "+B,
    b"[worker] BW_TRACE BW_TRACE"+A+b" "+B+b"\n",
    b"BW_TRACE "+A+b" [scheduler] BW_TRACE "+B,
    b"BW_TRACE BW_TRACE "+A+b"\n"+B,
])
def test_coalesced_records(raw):
    result=parse_events(raw)
    assert [r["kind"] for r in result]==["bridge_ready","hetero"]
    assert [r["stamp"] for r in result]==[2,3]

@pytest.mark.parametrize("raw",[b"BW_TRACE ",b"BW_TRACE "+A+b" BW_TRACE {",b"BW_TRACE "+B[:-2],
                                  b"BW_TRACE "+A+B,b'BW_TRACE {"kind":"no_id"}'])
def test_broken_records_fail_verification(raw):
    with pytest.raises(ValueError):parse_events(raw)
