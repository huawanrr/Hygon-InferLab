from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
from .protocol import identity


@dataclass(frozen=True)
class Pair:
    name:str
    d:str
    p:str=""
    slots:int=8
    cold:int=1
    tokens:int=65536
    rate:float=3500.
    chunk:int=1584
    lane:str="any"
    drain:bool=False
    auth_env:str=""
    generation:str="1"
    profile:str="core"
    suffix:int=1024

    def __post_init__(self):
        if self.profile not in ("core","balanced","interactive") or type(self.suffix) is not int or not 0<=self.suffix<=1024:
            raise ValueError("Invalid engine profile or suffix limit")
        if self.profile!="core" and (not self.p or self.profile=="interactive" and self.slots>4):
            raise ValueError("Stack requires an engine pair and at most four slots in interactive mode")
        for name in (self.name,self.generation):
            if not isinstance(name,str) or not re.fullmatch("[A-Za-z0-9_.-]{1,64}",name):
                raise ValueError("Invalid pool identity")
        for u in ([self.d,self.p] if self.p else [self.d]):
            v=urlsplit(u)
            if (not isinstance(u,str) or v.scheme not in ("http","https") or v.path or v.username is not None
                    or v.password is not None or v.query or v.fragment or not v.hostname or not v.port):
                raise ValueError("Expected a backend origin with explicit port")
        if self.p==self.d:raise ValueError("Use separate prefill and decode endpoints")
        if (self.lane not in ("any","cold","warm") or type(self.drain) is not bool or
            any(type(n) is not int for n in (self.slots,self.cold,self.tokens,self.chunk)) or
            not 1<=self.cold<=self.slots<=256 or not 1<=self.tokens<=256*65536 or
            self.chunk not in (1056,1584,2112,2640,3168,4224,8448) or
            type(self.rate) not in (int,float) or not math.isfinite(self.rate) or self.rate<=0):
            raise ValueError("Invalid admission settings")
        if not isinstance(self.auth_env,str) or self.auth_env and not os.environ.get(self.auth_env):
            raise ValueError("Missing backend authorization")

    @property
    def key(self):
        return self.name+"-"+identity(self.generation,self.p+"|"+self.d+("|"+self.profile if self.profile!="core" else ""))[:16]

    def headers(self):
        return {"Authorization":"Bearer "+os.environ[self.auth_env]} if self.auth_env else {}

def read_config(path):
    raw=json.loads(Path(path).read_bytes())
    if not isinstance(raw,list) or not raw:raise ValueError("Missing backend list")
    pairs=[Pair(**entry) for entry in raw]
    urls=[u for p in pairs for u in (p.d,p.p) if u]
    if len({p.name for p in pairs})!=len(pairs) or len(set(urls))!=len(urls):
        raise ValueError("Each pool needs unique names and endpoints")
    return tuple(pairs)

