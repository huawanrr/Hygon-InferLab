import asyncio
from dataclasses import dataclass

from aiohttp import ClientError,ClientTimeout
from .tickets import DECISION
from .protocol import prefill,decode,verify_prefill

MODES=("auto","active","park","wake","off")


@dataclass(frozen=True)
class Policy:
    mode:str
    active:bool
    save:bool
    budget:int
    reason:str
    sid:str
    mtp:bool

    def options(self):
        kv={"bw_active":self.active,"bw_sid":self.sid,"bw_park":self.mode=="park",
            "bw_native":self.mtp,"bw_agent_mode":self.mode}
        if self.save:kv.update(bw_tier="save",bw_once=True,bw_copy="packet")
        return kv


def policy(headers,p,h,data,n):
    mode=headers.get("X-BW-Cache","auto")
    ppd=headers.get("X-BW-PPD","auto")
    if mode not in MODES or ppd not in ("off","auto"):
        raise ValueError("Invalid cache policy")
    supported=p.profile!="core"
    if mode not in ("auto","off") and not (supported and h.key):
        raise ValueError("Cache control requires a stack pool and X-Session")
    if mode=="park" and n<=1056:
        raise ValueError("No complete decoder page to park")
    active=bool(supported and h.key and mode!="off")
    save=active and n>1056 and (mode=="park" or
          mode=="auto" and bool(data.get("tools")) and data.get("tool_choice")!="none" and h.lane!="warm")
    reason="eligible"
    if not active or ppd=="off" or not p.suffix:reason="disabled"
    elif save:reason="checkpoint"
    elif h.lane!="warm" or not h.local:reason="no_history"
    elif not h.alone:reason="busy"
    elif n-h.local>p.suffix+544:reason="large_delta"
    budget=p.suffix if reason=="eligible" else 0
    return Policy(mode,active,save,budget,reason,h.key if active else "",p.profile=="interactive")


class Exchange:
    def __init__(self,gateway,p,h,tid,data,ids,headers,policy):
        self.g=gateway
        self.p=p
        self.h=h
        self.tid=tid
        self.data=data
        self.ids=ids
        self.headers=headers
        self.policy=policy
        self.response=None
        self.offer=False
        self.task=None
        self.plan=None
        self.route="pd-native-output"
        self.reason=policy.reason
        self.local=None

    def prompt(self):
        body=prefill(self.data,self.ids,self.tid,self.h.lane=="warm",self.p.chunk)
        if self.p.profile!="core":
            body["kv_transfer_params"].update(self.policy.options())
            if self.policy.mtp:
                body["allowed_token_ids"]=[self.ids[-1]]
                body["kv_transfer_params"]["bw_expected_tail"]=self.ids[-1]
        return body

    def completion(self):
        body=decode(self.data,self.ids,self.tid)
        p=body["kv_transfer_params"]
        if self.p.profile!="core":
            p.update(self.policy.options())
            if self.policy.budget:
                p.update(bw_check=True,bw_limit=self.policy.budget,bw_whole=False,bw_join=False)
        return body

    async def choose(self):
        async with self.g.control.post(self.p.d+DECISION+self.tid,headers=self.p.headers(),
            timeout=ClientTimeout(total=14),allow_redirects=False) as response:
            if response.status!=200:raise ClientError("Missing scheduling decision")
            result=await response.json()
        if not isinstance(result,dict) or result.get("tid")!=self.tid or result.get("rank")!=self.h.rank:
            raise ClientError("Invalid scheduling decision")
        mode=result.get("route")
        if mode not in ("pd","ppd","restore"):raise ClientError("Unknown engine route")
        if result.get("reason") not in ("resident","archive","busy","pressure","decode_latency","suffix_limit","no_resident_prefix","render_changed","archive_suffix","archive_unavailable","archive_prefix"):
            raise ClientError("Unknown scheduling reason")
        n=result.get("n")
        local=result.get("local")
        if type(n) is not int or n!=len(self.ids) or type(local) is not int or not 0<=local<n:
            raise ClientError("Incorrect decision length")
        if mode!="pd" and (not local or 4*local<3*n or n-local>self.policy.budget or local%1056):
            raise ClientError("Unsafe bypass")
        return result

    async def run(self,url):
        d=self.completion()
        if self.policy.budget:
            self.task=asyncio.create_task(self.g.post(self.p,url,d,self.headers))
            self.plan=asyncio.create_task(self.choose())
            done,_=await asyncio.wait((self.task,self.plan),return_when=asyncio.FIRST_COMPLETED)
            if self.task in done:self.task.result()
            decision=await self.plan
            self.reason=decision["reason"]
            self.local=decision["local"]
            if decision["route"]!="pd":
                self.route="guarded-ppd" if decision["route"]=="ppd" else "mooncake-restore"
        if self.route=="pd-native-output":
            body=self.prompt()
            self.offer=True
            result=await self.g.json_from(self.p,self.p.p+"/v1/completions",body,
                {**self.p.headers(),"X-BW-Ticket":self.tid})
            verify_prefill(result,len(self.ids)-1)
        from .ledger import Denied
        if not await self.g.call("decoded",self.h):raise Denied(503,"lost_reservation")
        if self.task is None:self.task=asyncio.create_task(self.g.post(self.p,url,d,self.headers))
        self.response=await self.task
        return self.response

    async def close(self):
        tasks=[task for task in (self.task,self.plan) if task]
        for task in tasks:
            if not task.done():task.cancel()
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        if self.task and self.task.done() and not self.task.cancelled() and self.task.exception() is None:
            self.task.result().close()

    def attributes(self):
        return dict(policy=self.policy.mode,decision=self.reason,probe=bool(self.policy.budget),
                    snapshot_requested=self.policy.save,selected_prefix=self.local)
