import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from scripts.hw_probe import bench_nvme


@pytest.mark.parametrize("fail", [False, True])
def test_probe_owns_its_scratch_dir(tmp_path, monkeypatch, fail):
    existing = tmp_path / "nvme0_bench"
    existing.mkdir()
    sentinel = existing / "kv_probe.bin"
    sentinel.write_bytes(b"preserve")
    created = []

    def scratch(*, prefix, dir):
        assert dir == "/tmp"
        path = Path(tempfile.mkdtemp(dir=tmp_path, prefix=prefix))
        created.append(path)
        return str(path)

    def simulate(path, size, *args):
        assert Path(path).parent == created[-1] != existing
        if fail:
            raise OSError("simulated I/O failure")
        return dict(bandwidth_GBps=0, elapsed_s=1, total_mb=size)

    monkeypatch.setattr(bench_nvme, "tempfile", SimpleNamespace(mkdtemp=scratch))
    monkeypatch.setattr(bench_nvme, "__file__", str(tmp_path / "scripts/hw_probe/bench_nvme.py"))
    monkeypatch.setattr(bench_nvme, "run_file_io", simulate)
    result = tmp_path / "results/m0_nvme.json"
    if fail:
        with pytest.raises(OSError, match="simulated I/O failure"):
            bench_nvme.main()
        assert not result.exists()
    else:
        bench_nvme.main()
        assert json.loads(result.read_bytes())["test_dir"] == str(created[0])
    assert len(created) == 1 and not created[0].exists()
    assert sentinel.read_bytes() == b"preserve"
