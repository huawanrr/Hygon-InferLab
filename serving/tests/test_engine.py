import json
from pathlib import Path
import pytest
from serving.engine import command,env_for,directory,API
from serving.protocol import validate
from serving.smoke import SUITES,request,sequence


def test_isolated_4p4d_launch(monkeypatch):
    monkeypatch.setenv("BW_VERIFY_LIMIT","2")
    monkeypatch.setenv("PYTHONPATH","/opt/old/vllm_patches")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","1")
    for port in (8100,8101):
        argv=command(port)
        def arg(k):return argv[argv.index(k)+1]
        assert argv[3]==API and arg("--port")==str(port)
        assert "--no-async-scheduling" in argv and "--speculative-config" not in argv
        assert arg("--host")=="127.0.0.1"
        kv=json.loads(arg("--kv-transfer-config"))
        assert kv["kv_connector"]=="AgentConnector" and kv["kv_connector_module_path"]=="serving.connector"
        env=env_for(port,Path("/dev/shm/d"),Path("/tmp/demo"))
        assert "vllm_patches" not in env["PYTHONPATH"] and "CUDA_VISIBLE_DEVICES" not in env and "BW_VERIFY_LIMIT" not in env
        assert env["OMP_NUM_THREADS"]=="1"
        if port==8100:
            assert arg("--scheduler-cls")=="serving.scheduler.AgentScheduler"
            assert arg("--tensor-parallel-size")=="4" and kv["kv_role"]=="kv_producer"
            assert env["HIP_VISIBLE_DEVICES"]=="0,1,2,3"
        else:
            assert arg("--scheduler-cls")=="serving.scheduler.AgentDecodeScheduler"
            assert arg("--tensor-parallel-size")=="1" and arg("--data-parallel-size")=="4"
            assert "--enable-expert-parallel" in argv and kv["kv_role"]=="kv_consumer"
            assert env["HIP_VISIBLE_DEVICES"]=="4,5,6,7" and env["VLLM_ENABLE_SCALE_OUT_ENDPOINTS"]=="1"
    with pytest.raises(ValueError):directory("../x")
    with pytest.raises(ValueError):command(123)

@pytest.mark.parametrize("case",sum(SUITES.values(),[]))
def test_example_contracts(case):
    assert validate(request(case))==request(case)

def test_tool_stream_assembler():
    def part(name,args,finish=None):
        fn={"name":name,"arguments":args}
        return {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":fn}]},"finish_reason":finish}]}
    records=[part("lookup_ticket",'{"ti'),part("",'cket":73}',"tool_calls"),
             {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":10}}]
    rows,_=sequence(records,1)
    assert json.loads(rows[0]["calls"][0]["arguments"])=={"ticket":73}
