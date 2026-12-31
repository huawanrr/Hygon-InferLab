import json
from hashlib import blake2b
from vllm_patches.first_input import proof

LIMIT=65536
FORBIDDEN=frozenset(("kv_transfer_params","vllm_xargs","extra_args","priority","request_id",
    "chat_template","media_io_kwargs","mm_processor_kwargs","prompt_embeds","logits_processors",
    "prompt_token_ids","token_ids","prompt","mm_processor_cache","data_parallel_rank","extra_body",
    "routing_key","kv_transfer_config","use_tqdm","tokenizer_kwargs","return_prompt_text"))

def validate(data):
    json.dumps(data,ensure_ascii=False,allow_nan=False).encode("utf8")
    if not isinstance(data,dict) or not isinstance(data.get("messages"),list) or not data["messages"]:
        raise ValueError("Expected non-empty chat messages")
    if FORBIDDEN.intersection(data):
        raise ValueError("Reserved engine fields")
    if not isinstance(data.get("model"),str) or not data["model"]:
        raise ValueError("Expected a model id")
    args=data.get("chat_template_kwargs")
    if args is not None and (not isinstance(args,dict) or (FORBIDDEN|{"messages","tools","documents","template"}).intersection(args)):
        raise ValueError("Invalid template arguments")
    if type(data.get("stream",False)) is not bool:raise ValueError("Invalid stream setting")
    n=data.get("n",1)
    if type(n) is not int or not 1<=n<=8:raise ValueError("Expected 1 to 8 choices")
    for key in ("max_tokens","max_completion_tokens"):
        if data.get(key) is not None and (type(data[key]) is not int or not 1<=data[key]<=LIMIT):
            raise ValueError("Invalid maximum completion length")
    for m in data["messages"]:
        if not isinstance(m,dict) or not isinstance(m.get("role"),str):raise ValueError("Invalid message")
        parts=m.get("content")
        if isinstance(parts,list):
            if not all(isinstance(p,dict) and p.get("type")=="text" and isinstance(p.get("text"),str) for p in parts):
                raise ValueError("Only text and tool messages are supported")
        elif parts is not None and not isinstance(parts,str):
            raise ValueError("Invalid message content")
    if data.get("cache_salt") is not None and not isinstance(data["cache_salt"],str):
        raise ValueError("Invalid cache salt")
    return data

class TooLongPrompt(ValueError):
    pass

def rendered(meta):
    if not isinstance(meta,dict):raise ValueError("Invalid render response")
    ids=meta.get("token_ids")
    if isinstance(ids,list) and len(ids)>=LIMIT:raise TooLongPrompt("Prompt leaves no completion budget")
    if not isinstance(ids,list) or not ids or not all(type(i) is int and 0<=i<248320 for i in ids):
        raise ValueError("Invalid rendered text")
    if meta.get("features") or meta.get("mm_features"):raise ValueError("Multimodal transfer is disabled")
    return ids

def context_limit(data,ids):
    n=data.get("max_completion_tokens")
    if n is None:n=data.get("max_tokens")
    return len(ids)+(n or 1)<=LIMIT

def native_reason(data,ids):
    if len(ids)<2:return "single_input"
    if data.get("n",1)!=1:return "multiple_choices"
    if data.get("prompt_logprobs") is not None or data.get("echo"):return "prompt_scores"
    if data.get("use_beam_search"):return "beam"
    return None

def identity(scope,key):
    return blake2b((scope+"\0"+key).encode(),digest_size=20).hexdigest()

def prefill(data,ids,tid,warm,chunk):
    if native_reason(data,ids):raise ValueError("Native execution required")
    prefix=ids[:-1]
    kv=dict(do_remote_decode=True,do_remote_prefill=False,transfer_id=tid,bw_whole=True,bw_yield=True,
        bw_expected_size=len(prefix),bw_expected_proof=proof(prefix))
    if not warm:kv["bw_chunk"]=chunk
    body=dict(model=data["model"],prompt=prefix,add_special_tokens=False,temperature=0,max_tokens=1,
        ignore_eos=True,stream=False,request_id="p"+tid,kv_transfer_params=kv,priority=-1 if warm else 0)
    if data.get("cache_salt"):body["cache_salt"]=data["cache_salt"]
    return body

def verify_prefill(reply,n):
    if not isinstance(reply,dict) or not isinstance(reply.get("usage"),dict) or not isinstance(reply.get("choices"),list) or not all(isinstance(v,dict) for v in reply["choices"]):
        raise ValueError("Invalid prefill response")
    usage=reply["usage"]
    if (len(reply.get("choices") or [])!=1 or reply["choices"][0].get("finish_reason")!="length"
            or usage.get("prompt_tokens")!=n or usage.get("completion_tokens")!=1):
        raise ValueError("Invalid prefill completion")

def decode(data,ids,tid):
    if native_reason(data,ids):raise ValueError("Native execution required")
    kv=dict(do_remote_prefill=True,do_remote_decode=False,transfer_id=tid,remote_engine_id="BWAgent",
        remote_bootstrap_addr="local",bw_whole=True,bw_join=True,bw_size=len(ids)-1,
        bw_expected_proof=proof(ids[:-1]),bw_tail=ids[-1])
    return dict(data,request_id="d"+tid,kv_transfer_params=kv)

def prompt_matches(p,ids,producer):
    if not ids:return False
    if producer:return p.get("bw_expected_size")==len(ids) and p.get("bw_expected_proof")==proof(ids)
    return (p.get("bw_size")==len(ids)-1 and ids[-1]==p.get("bw_tail") and
            p.get("bw_expected_proof")==proof(ids[:-1]))
