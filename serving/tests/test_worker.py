from types import SimpleNamespace as NS
import sys

import pytest

from serving.branch import allocator_cleanup


def test_release_only_existing_allocation(monkeypatch):
    text="""class Worker:
    def shutdown(self):
        closed.append("runner")
        if current_platform.is_cuda_alike():
            from vllm.device_allocator.cumem import CuMemAllocator
            if CuMemAllocator.instance is not None:
                CuMemAllocator.instance.release_pools()
"""
    env={"closed":[],"current_platform":NS(is_cuda_alike=lambda:True)}
    exec(allocator_cleanup(text),env)
    module="vllm.device_allocator.cumem"
    monkeypatch.delitem(sys.modules,module,raising=False)
    env["Worker"]().shutdown()
    assert env["closed"]==["runner"]
    pool=NS(release_pools=lambda:env["closed"].append("pools"))
    monkeypatch.setitem(sys.modules,module,NS(CuMemAllocator=NS(instance=pool)))
    env["Worker"]().shutdown()
    assert env["closed"]==["runner","runner","pools"]
    with pytest.raises(ValueError):allocator_cleanup(text.replace("is_cuda_alike","is_cpu"))
