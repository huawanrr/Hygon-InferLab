import asyncio
import json
import time
from pathlib import Path
from aiohttp import web,ClientError

async def feedback(pending,notice,address,grace=5.,deadline=12.):
    start=time.monotonic()
    fallback=Path(address+".notice")
    first=None
    while True:
        waiting=[notice]
        if first is None:waiting.append(pending)
        done,_=await asyncio.wait(waiting,timeout=.10,return_when=asyncio.FIRST_COMPLETED)
        if pending in done:
            try:response=await pending
            except (ClientError,OSError,asyncio.TimeoutError) as exc:
                raise web.HTTPBadGateway(text="decode connection failed") from exc
            if response.status!=200:return None
            first=time.monotonic()
        if notice in done or fallback.exists():
            try:
                value=json.loads(await notice if notice in done else fallback.read_bytes())
                if (not isinstance(value,list) or len(value) not in (3,4) or value[3:] not in ([],["store"],["first"]) or value[3:]==["first"] and value[2]!=0
                    or any(type(x)!=int or x<0 for x in value[:3]) or value[0]+value[2]>=value[1]):
                    raise ValueError("invalid allocation")
                return value
            except (OSError,ValueError,TypeError) as exc:
                raise web.HTTPBadGateway(text="invalid allocation response") from exc
        now=time.monotonic()
        if now-start>=deadline or first is not None and now-first>=grace:
            raise web.HTTPGatewayTimeout(text="decode allocation notice timed out")
