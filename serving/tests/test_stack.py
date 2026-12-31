from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from serving.config import Pair
from serving.engine import command,env_for
from serving.policy import policy,Exchange
from serving.smoke import body
from serving.retention import ProtectedPrefixes
from control_plane.router_ppd import OnlinePPD


def choose(mode="auto",alone=True,local=3168,n=3211,profile="balanced",extra=None):
    pair=Pair("dc","http://localhost:12","http://localhost:13",slots=4,profile=profile)
    h=NS(key="sid",local=local,rank=1,alone=alone,lane="warm" if local else "cold")
    opts=policy({"X-BW-Cache":mode},pair,h,extra or {},n)
    return Exchange(None,pair,h,"a"+"1"*32,body("Hi"),list(range(n)),{},opts)


def test_modes_and_witness():
    x=choose(profile="interactive")
    assert x.policy.budget==1024 and x.policy.mtp
    assert x.prompt()["allowed_token_ids"]==[3210]
    assert x.prompt()["prompt"][-1]==3209
    assert x.completion()["kv_transfer_params"]["bw_check"] is True
    assert choose("park").completion()["kv_transfer_params"]["bw_tier"]=="save"
    assert not choose("active").policy.save and not choose("park").policy.budget
    assert choose("auto",local=0,extra={"tools":[{}]}).policy.save
    assert not choose("off",local=0,extra={"tools":[{}]}).policy.active
    assert choose(alone=False).policy.reason=="busy"
    assert choose(n=5200).policy.reason=="large_delta"
    assert not choose(profile="core").policy.active
    with pytest.raises(ValueError):choose("park",n=1056)
    with pytest.raises(ValueError):choose("wake",profile="core")
    with pytest.raises(ValueError):choose("other")
    with pytest.raises(ValueError):Pair("dc","http://localhost:13","http://localhost:14",profile="interactive")


def test_ppd_guards():
    f=OnlinePPD.guarded_budget
    assert f(3072,0,0,.84,.041)==1024
    for inputs in [(1,0,0,0),(0,1,0,0),(0,0,.85,0),(0,0,0,.042),(0,0,None,0)]:
        assert not f(1024,*inputs)
    valid=OnlinePPD.locally_serviceable
    assert valid(3168,4192,1024)
    assert not valid(3168,4193,1024)
    assert not valid(1056,1900,1024)


@pytest.mark.parametrize("profile",["balanced","interactive"])
def test_profiles(profile):
    for port in (8100,8101):
        cmd=command(port,profile=profile)
        assert ("--speculative-config" in cmd)==(profile=="interactive")
        assert "StackConnector" in cmd[cmd.index("--kv-transfer-config")+1]
        env=env_for(port,Path("/dev/shm/tmp"),Path("/tmp/isolated"),profile)
        assert env["BW_STORE_VERIFY"]=="1" and env["BW_NUMA"].startswith("bind:")
        assert "vllm_patches" not in env["PYTHONPATH"]


def test_retain_evict_without_mutation():
    clock=[0]
    data=NS(block_id=1,block_hash_num_tokens=1056,is_null=False,block_hash=b"a"+(5).to_bytes(4,"big"),ref_cnt=0)
    free=[100]
    def adjust(pages,delta):
        assert pages==[data]
        data.ref_cnt+=delta
    pool=NS(blocks=[None,data]+[None]*98,hash_block_size=1056,
            get_num_free_blocks=lambda:free[0],get_cached_block=lambda k,g:[data] if g==[5] else None,
            cached_block_hash_to_block=NS(contain=lambda k,i:i==1 and k==data.block_hash),
            touch=lambda pages:adjust(pages,1),free_blocks=lambda pages:adjust(pages,-1))
    c=ProtectedPrefixes(pool,1056,(5,(0,1,2,3),(4,)),"D",ttl=5,clock=lambda:clock[0])
    r=NS(num_prompt_tokens=1057,num_computed_tokens=1057,block_hashes=[b"a"])
    p={"bw_sid":"a","transfer_id":"t"}
    c.protect(r,p)
    assert data.ref_cnt==c.used==1
    c.unpark(r,p)
    assert data.ref_cnt==c.used==0
    c.protect(r,p)
    free[0]=15
    c.sweep()
    assert data.ref_cnt==c.used==0
    free[0]=100
    c.protect(r,p)
    clock[0]+=6
    c.sweep()
    assert data.ref_cnt==c.used==0
    c.protect(r,dict(p,bw_park=True))
    assert not c.entries


def test_mtp_branch():
    from serving.branch import dual_width,mtp_dispatch
    source="""if ok and speculative_config.uses_dynamic_speculative_decoding():
    decode_query_lens = sorted(a)
else:
    decode_query_lens = [self.decode_query_len]
"""
    result=dual_width(source)
    assert "self.decode_query_len > self.vllm_config.num_speculative_tokens" in result and "[1, 2]" in result
    with pytest.raises(ValueError):dual_width("invalid = 1")
    assert mtp_dispatch("x=dispatch_cg_and_sync_dp(a,b,c,d,e,f)")=="x=self.dispatch_mtp(a,b,c,d,e,f)"
    with pytest.raises(ValueError):mtp_dispatch("x=dispatch_cg_and_sync_dp(a,b,c,d,e)")

