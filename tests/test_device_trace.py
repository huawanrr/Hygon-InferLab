import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location("device_trace",Path(__file__).parents[1]/"eight"/"device_trace.py")
tr=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

def test_group_overlap():
    x=tr.reduce_trace({"traceEvents":[dict(cat=cat,ph="X",name=name,ts=ts,dur=duration,args={"bytes":n})
        for cat,name,ts,duration,n in [("kernel","nccl_AllGather",100,12,0),("kernel","_packet",103,2,0),
        ("gpu_memcpy","Memcpy HtoD",104,12,1048576),("kernel","rccl_ReduceScatter",119,4,0),
        ("cpu_op","memcpy",1,111,2097152)]]})
    assert x["elapsed_us"]==23
    assert x["transfer_us"]==13 and x["comm_us"]==16 and x["overlap_us"]==9
    assert x["bytes"]["H2D"]==1048576 and x["ag_rs_overlap_us"]==9
    assert tr.reduce_trace({"traceEvents":[]})["device"] is False
    with pytest.raises(ValueError):tr.length([(1,0)])
