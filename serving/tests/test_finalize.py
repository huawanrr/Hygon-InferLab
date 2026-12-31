import asyncio
import json

import pytest

from .fake import BODY,pair,service
from serving.gateway import CHAT

@pytest.mark.parametrize("when",["reserve","finish"])
def test_disconnect_during_commit(tmp_path,capsys,when):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p]) as (c,g):
            entered,go=asyncio.Event(),asyncio.Event()
            call=g.call
            async def pause(name,*args):
                value=await call(name,*args)
                if name==when:
                    entered.set()
                    await go.wait()
                return value
            g.call=pause
            request=asyncio.create_task(c.post(CHAT,json=dict(BODY,stream=True),headers={"X-Session":"sid"}))
            try:
                await asyncio.wait_for(entered.wait(),3)
                if when=="finish":
                    r=await asyncio.wait_for(request,3)
                    assert b"[DONE]" in await asyncio.wait_for(r.read(),3)
                else:
                    request.cancel()
                    await asyncio.gather(request,return_exceptions=True)
                await c.session.close()
                await asyncio.sleep(.06)
            finally:
                go.set()
                if not request.done():
                    request.cancel()
                await asyncio.gather(request,return_exceptions=True)
        state=await g.status()
        assert state["pools"]["a"]["active"]==0
        assert len(v.issues)==len(v.requests)==int(when=="finish")
        assert state["counters"].get("completed",0)==int(when=="finish")
        logs=[json.loads(t) for t in capsys.readouterr().out.splitlines() if t.startswith("{")]
        assert len(logs)==1 and logs[0]["event"]=="request" and logs[0]["ok"]==(when=="finish")
    asyncio.run(run())

