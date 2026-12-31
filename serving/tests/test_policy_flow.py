import asyncio

import pytest

from serving.gateway import CHAT
from .fake import BODY,pair,service


@pytest.mark.parametrize("profile",("balanced","interactive"))
def test_one_chat_per_turn(tmp_path,profile):
    async def run():
        async with pair() as (v,p):
            p["profile"]=v.profile=profile
            v.ids=[2]*3240
            async with service(tmp_path,[p]) as (c,g):
                sid={"X-Session":"one"}
                r=await c.post(CHAT,json=BODY,headers=sid)
                assert r.status==200 and r.headers["X-BW-Stack"]==profile
                assert len(v.requests)==len(v.issues)==1
                assert ("allowed_token_ids" in v.issues[0])==(profile=="interactive")
                state=(await g.status())["pools"]["a"]
                assert state["profile"]==profile and state["mooncake"] and state["guarded_ppd_tokens"]==1024
                for i,(plan,route) in enumerate((("ppd","guarded-ppd"),("restore","mooncake-restore"),("pd","pd-native-output"))):
                    v.plan=plan
                    r=await c.post(CHAT,json=BODY,headers=sid)
                    assert r.status==200 and r.headers["X-BW-Route"]==route
                    assert v.probes[-1]==r.headers["X-BW-Request"]==v.requests[-1]["kv_transfer_params"]["transfer_id"]
                    assert len(v.requests)==2+i and len(v.issues)==1+int(plan=="pd")
                v.plan="invalid"
                assert (await c.post(CHAT,json=BODY,headers=sid)).status==502
                assert (await g.status())["pools"]["a"]["active"]==0
                r=await c.post(CHAT,json=BODY,headers={**sid,"X-BW-Cache":"park"})
                assert r.status==200 and r.headers["X-BW-Archive"]=="requested"
                assert v.requests[-1]["kv_transfer_params"]["bw_park"]
                assert len(v.probes)==4
    asyncio.run(run())


def test_probe_http_error_cancels_plan(tmp_path):
    async def run():
        async with pair() as (v,p):
            p["profile"]=v.profile="balanced"
            async with service(tmp_path,[p]) as (c,g):
                v.ids=[2]*3240
                headers={"X-Session":"client"}
                assert (await c.post(CHAT,json=BODY,headers=headers)).status==200
                v.flag="rejected"
                v.plan="delay"
                try:
                    r=await asyncio.wait_for(c.post(CHAT,json=BODY,headers=headers),2.)
                    assert r.status==400 and len(v.issues)==1 and len(v.requests)==2
                    assert (await g.status())["pools"]["a"]["active"]==0
                finally:v.release.set()
    asyncio.run(run())


def test_no_mixed_version(tmp_path):
    async def run():
        async with pair() as (v,p):
            p["profile"]="balanced"
            async with service(tmp_path,[p]) as (c,g):
                assert not (await g.status())["ready"]
                assert (await c.post(CHAT,json=BODY)).status==503 and not v.issues
    asyncio.run(run())
