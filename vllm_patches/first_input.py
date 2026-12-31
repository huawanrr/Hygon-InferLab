from array import array
from functools import wraps
from hashlib import blake2b

def proof(tokens):
    return blake2b(array("I",tokens),digest_size=16).hexdigest()

VOCAB_SIZE=248320
CONTEXT=65536
EOS=frozenset((248044,248046))

def valid_first(n,token,budget=2):
    return (type(n) is int and type(budget) is int and 2<=budget and 0<n and n+budget<=CONTEXT
        and type(token) is int and 0<=token<VOCAB_SIZE and token not in EOS)

def inject(req):
    extra=getattr(req.sampling_params,"extra_args",None) or {}
    kv=extra.get("kv_transfer_params") or {}
    if "bw_first" not in kv:return req
    token=kv["bw_first"]
    ids=req.prompt_token_ids
    remaining=getattr(req.sampling_params,"max_tokens",None)
    if not (kv.get("do_remote_prefill") and not kv.get("do_remote_decode") and kv.get("bw_whole") and
            kv.get("remote_engine_id") and kv.get("transfer_id") and ids and kv.get("bw_size")==len(ids)
            and not req.mm_features and req.prompt_embeds is None and type(remaining) is int and valid_first(len(ids),token,remaining+1)
            and kv.get("bw_proof")==proof(ids)):
        raise ValueError("The producer and consumer prompts do not agree")
    req.prompt_token_ids=[*ids,token]
    return req

def install(cls):
    original=cls.process_inputs
    @wraps(original)
    def process(self,*args,**kwargs):
        return inject(original(self,*args,**kwargs))
    cls.process_inputs=process
