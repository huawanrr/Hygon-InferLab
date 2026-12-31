import ast
from pathlib import Path
from types import SimpleNamespace
from vllm_patches.sitecustomize import FixedDraftLoader
import pytest

def test_dynamic_graph(monkeypatch):
    path=Path("/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/cudagraph_utils.py")
    if not path.exists():
        pytest.skip("vendor vLLM required")
    compiled=[]
    monkeypatch.delenv("BW_VERIFY_LIMIT",raising=False)
    orig=compile
    def capture(source,*args,**kwargs):
        compiled.append(source)
        return orig(source,*args,**kwargs)
    monkeypatch.setattr("builtins.compile",capture)
    FixedDraftLoader("fixture",str(path)).get_code("fixture")
    monkeypatch.setenv("BW_VERIFY_LIMIT","1")
    monkeypatch.setenv("BW_PEER_PLE","1")
    FixedDraftLoader("fixture",str(path)).get_code("fixture")
    monkeypatch.undo()
    for src,fixed in [(path.read_text(),False),(compiled[0],True),(compiled[-1],True)]:
        nodes=[n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.If) and "uses_dynamic_speculative_decoding" in ast.unparse(n.test)]
        assert len(nodes)==1
        stmt=compile(ast.Module(body=nodes,type_ignores=[]),"graph","exec")
        for query,expected in [(1,[1] if fixed else [0,1]),(2,[1,2])]:
            spec=SimpleNamespace(uses_dynamic_speculative_decoding=lambda:True,num_speculative_tokens_per_batch_size=[(1,8,1),(9,64,0)])
            env=dict(speculative_config=spec,self=SimpleNamespace(decode_query_len=query,max_num_reqs=64,
                vllm_config=SimpleNamespace(num_speculative_tokens=1)),build_dynamic_sd_schedule_lookup=lambda *a,**kw:[0]+[1]*8+[0]*56)
            exec(stmt,env)
            assert env["decode_query_lens"]==expected
            if src==compiled[-1]:
                spec.uses_dynamic_speculative_decoding=lambda:False
                exec(stmt,env)
                assert env["decode_query_lens"]==([1,2] if query==2 else [1])
