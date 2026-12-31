import json
from pathlib import Path
import pytest
from serving.branch import compatible,extend,build,EXPECTED
from serving.config import Pair,read_config
from serving.protocol import validate,rendered,native_reason,prefill,verify_prefill,decode,prompt_matches

BODY={"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"ok"}]}
IDS=[14,15,16,17]
TID="a"+"0"*32

@pytest.mark.parametrize("case",[
    {"tools":[{"type":"function","function":{"name":"search","parameters":{"type":"object"}}}],"tool_choice":"auto"},
    {"stop":["END"," with space"],"stream":True,"stream_options":{"include_usage":True}},
    {"structured_outputs":{"json":{"type":"object"}},"seed":47,"temperature":.65},
    {"response_format":{"type":"json_object"},"max_completion_tokens":1},
    {"chat_template_kwargs":{"enable_thinking":True}},
    {"messages":[{"role":"tool","tool_call_id":"t","content":"42"}],"ignore_eos":True},
    {"messages":[{"role":"user","content":[{"type":"text","text":"ok"}]}]},
    {"cache_salt":"alice","logprobs":True,"top_logprobs":5}
])
def test_native_output_state_is_owned_by_d(case):
    data=dict(BODY,**case)
    original=json.dumps(data)
    assert validate(data) is data and not native_reason(data,IDS)
    p=prefill(data,IDS,TID,False,1584)
    d=decode(data,IDS,TID)
    assert p["prompt"]==IDS[:-1] and p["add_special_tokens"] is False
    assert p["max_tokens"]==1 and p["ignore_eos"] and not p["stream"]
    assert not {"seed","tools","stop","structured_outputs","messages","chat_template_kwargs"}.intersection(p)
    assert p.get("cache_salt")==data.get("cache_salt") and p["priority"]==0
    assert p["kv_transfer_params"]["bw_chunk"]==1584
    assert {k:v for k,v in d.items() if k not in ("kv_transfer_params","request_id")}==data
    assert json.dumps(data)==original and "bw_first" not in d["kv_transfer_params"]
    for producer,packet,ids in [(True,p,IDS[:-1]),(False,d,IDS)]:
        v=packet["kv_transfer_params"]
        assert v["transfer_id"]==TID and prompt_matches(v,ids,producer)
        for wrong in ([],ids[:-1],[0,*ids[1:]],[*ids[:-1],0],ids+[0]):
            assert not prompt_matches(v,wrong,producer)

@pytest.mark.parametrize("k,v",[
    ("model",None),("stream",1),("n",0),("n",9),("n",True),("temperature",float("inf")),
    ("kv_transfer_params",{}),("vllm_xargs",{}),("chat_template_kwargs",{"tools":[]}),
    ("extra_body",{}),("chat_template","{}"),("priority",0),("request_id","test"),("max_tokens",-1),
    ("messages",[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]),
    ("messages",[{}]),("messages",None),("messages",[]),("cache_salt",0),("token_ids",[1])
])
def test_invalid_request(k,v):
    with pytest.raises(ValueError):validate({**BODY,k:v})

@pytest.mark.parametrize("k,v",[
    ("n",2),("use_beam_search",True),("prompt_logprobs",0),("echo",True)
])
def test_native(k,v):
    data=validate({**BODY,k:v})
    assert native_reason(data,IDS)
    for make in (lambda:prefill(data,IDS,TID,True,1584),lambda:decode(data,IDS,TID)):
        with pytest.raises(ValueError):make()

def test_rendered_prefix():
    assert rendered({"token_ids":IDS})==IDS
    assert native_reason(BODY,[7])=="single_input"
    p=prefill(BODY,IDS,TID,True,1584)
    assert p["priority"]==-1 and "bw_chunk" not in p["kv_transfer_params"]
    for v in (None,{},{"token_ids":[]},{"token_ids":[True]},{"token_ids":[248320]},
              {"token_ids":[2]*65536},{"token_ids":[6],"features":["image"]}):
        with pytest.raises(ValueError):rendered(v)
    v={"choices":[{"finish_reason":"length"}],"usage":{"completion_tokens":1,"prompt_tokens":3}}
    verify_prefill(v,3)
    for obj in (None,{},{**v,"choices":[{"finish_reason":"stop"}]},{**v,"usage":{}},{**v,"choices":[1]}):
        with pytest.raises(ValueError):verify_prefill(obj,3)

def test_explicit_branch():
    text="class Layer:\n    def use(self,req):return req\n"
    expected={"Layer":{"use":"req"}}
    for source in [text,"\n\n"+text.replace("return req","return 2*req")]:
        compatible(source,expected)
        out=extend(source,"Layer","JoinRunner")
        context={}
        exec(out,context)
        assert context["Layer"].__bases__[1]==context["_BaseLayer"]
        assert not hasattr(context["_BaseLayer"],"prepare_inputs")
    for t in (text.replace("req","changed"),text.replace("use","compute"),text.replace("req):","req,*,mode):")):
        with pytest.raises(ValueError):compatible(t,expected)

def test_branch_fails_closed_without_vendor_edits(tmp_path):
    src=tmp_path/"original"
    for f in EXPECTED:
        path=src/f
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("class Incompatible:pass\n")
    with pytest.raises(ValueError):build(src,tmp_path/"new")
    assert not (tmp_path/"new").exists()
    assert all((src/f).read_text()=="class Incompatible:pass\n" for f in EXPECTED)

def test_config_pool_identity(tmp_path,monkeypatch):
    a=Pair("a","http://127.0.0.1:8800")
    b=Pair("a",a.d,generation="2")
    assert a.key!=b.key and a.headers()=={}
    for row in ({"d":"http://localhost:8000/unsafe"},{"p":a.d},{"d":"http://host"},
        {"slots":0},{"cold":9},{"chunk":3},{"auth_env":"MISSING_AGENT_KEY"},{"lane":"hot"}):
        with pytest.raises(ValueError):Pair(**{"name":"b","d":a.d,**row})
    monkeypatch.setenv("AGENT_TEST_KEY","fake")
    assert Pair("b",a.d,auth_env="AGENT_TEST_KEY").headers()=={"Authorization":"Bearer fake"}
    f=tmp_path/"pools.json"
    f.write_text(json.dumps([vars(a),vars(b)]))
    with pytest.raises(ValueError):read_config(f)

