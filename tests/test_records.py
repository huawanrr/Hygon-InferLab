import json

import pytest

from benchmarks.trace_replayer import history
from examples.replay import EVIDENCE, check_case, replay


def test_offline_routes():
    resident, restored = replay()
    assert [resident["route"], restored["route"]] == ["guarded-ppd", "mooncake-restore"]
    for item in (resident, restored):
        assert (item["prompt"], item["reused"], item["suffix"]) == (3309, 3168, 141)
        assert item["answer"] == "COBALT27"


@pytest.mark.parametrize("event,key,value", [
    ("store_get", "bytes", 0),
    ("store_get", "verified", False),
    ("agent_restore", "origin", "different"),
    ("draft_import", "tokens", [1056]),
    ("tier_gc", "remaining", 1),
    ("tier_commit", "success", False),
    ("release", "expired", True),
])
def test_bad_snapshot_receipt(event, key, value):
    record = json.loads((EVIDENCE / "live01.json").read_bytes())["cases"][1]
    client = json.loads((EVIDENCE / "demo_park.json").read_bytes())
    matches = [e for e in record["events"] if e["kind"] == event]
    matches[-1][key] = value
    with pytest.raises(ValueError):
        check_case(record, client)


def test_historical_metrics():
    stats = history.verify()
    assert len(history.LONG) == 10 and len(history.SHORT) == 2
    for name in history.LONG:
        assert stats[name]["n"] == 282
        assert stats[name]["inputs"] == 11_128_417
        assert stats[name]["long50k"] == 88
    assert stats["dual"]["ok"] == 68
    assert stats["hfinal-B1"]["ok"] == 151
    assert stats["hr5guard-B4"]["loaded"] == 0
    assert stats["hr5guard-B5"]["saved"] == 40


def test_reject_partial_history(tmp_path):
    dataset = history.DATA / "dual.csv"
    rows = dataset.read_text(encoding="utf-8").splitlines()
    partial = tmp_path / "partial.csv"
    partial.write_text("\n".join(rows[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete run"):
        history.check_long(partial, history.audit.records(history.REFERENCE))
