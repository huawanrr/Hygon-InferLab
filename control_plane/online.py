import json
import time
from collections import deque
from hashlib import blake2b
from .kv_hint_engine import ActiveKVHintEngine
from .session_indexer import SessionPrefixIndexer

def stamp(text):
    return blake2b(text.encode(),digest_size=16).digest()

def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"))

class Conversation:
    def __init__(self,data):
        messages=data["messages"]
        if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) for m in messages):
            raise ValueError("messages must be a non-empty list of objects")
        context={k:data[k] for k in ("model","cache_salt","tools","chat_template","chat_template_kwargs","documents") if k in data}
        self.prefix=canonical(context)+"\n"+"\n".join(map(canonical,messages))+"\n"
        self.single=None
        if len(messages)==1 and isinstance(messages[0].get("content"),str):
            m=messages[0]
            self.single=stamp(canonical([context,{k:v for k,v in m.items() if k!="content"}])),m["content"]

    def signature(self):
        tail=None
        if self.single and len(self.single[1])>=512:
            h,text=self.single
            tail=h,len(text)-256,stamp(text[:-256])
        return len(self.prefix),stamp(self.prefix),tail

    def follows(self,prior):
        n,h,tail=prior
        if len(self.prefix)>=n and stamp(self.prefix[:n])==h:return True
        if not tail or not self.single or self.single[0]!=tail[0]:return False
        text=self.single[1]
        return len(text)>=tail[1] and stamp(text[:tail[1]])==tail[2]

class DecodeLatency:
    def __init__(self,clock=None):
        self.clock=clock or time.monotonic
        self.set(0.)

    def set(self,value):
        self.value=float(value)
        self.updated=self.clock()

    def get(self):
        idle=max(0.,self.clock()-self.updated-1.)
        return self.value*2**(-idle/5.)

    def add(self,value):
        self.set(.85*self.get()+.15*value)

class SnapshotLedger:
    def __init__(self,rank):
        self.worker=f"D{rank}"
        self.index=SessionPrefixIndexer()
        self.policy=ActiveKVHintEngine(self.index)
        self.policy.hint_log=deque(maxlen=256)

    def publish(self,origin,n):
        if origin in self.index.blocks:raise RuntimeError("duplicate snapshot")
        self.index.register_block(origin,None,n,"DRAM",self.worker,layer_type="hybrid",deltanet_ckpt_id=origin)
        if not self.index.bind_session_frontier(origin,self.worker,"DRAM",origin):
            raise RuntimeError("missing snapshot frontier")

    def can_prefetch(self,origin):
        return any(h.action=="PREFETCH" and origin in h.block_ids for h in self.policy.on_wakeup(origin,self.worker))

    def begin(self,origin,n):
        a=self.index.best_anchor(origin,prefer_tier="DRAM")
        if not a or a.prefix_len!=n or a.worker_id!=self.worker or not self.index.reserve_read(origin):
            raise ValueError("stale or retiring snapshot")

    def end(self,origin):
        node=self.index.blocks[origin]
        if not node.in_flight_reads:raise ValueError("snapshot has no reader")
        self.index.release_read(origin)

    def retire(self,origin):
        node=self.index.blocks[origin]
        if not node.evicted and not node.pending_remove:self.policy.on_close(origin)
        return node.evicted and not node.refcount and not node.in_flight_reads

    def forget(self,origin):
        if not self.retire(origin):raise ValueError("snapshot in use")
        self.index.blocks.pop(origin)
        self.index.block_to_sessions.pop(origin,None)
