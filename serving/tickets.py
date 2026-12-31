import asyncio
import time
import contextlib
import hmac
import json
import os
from pathlib import Path
import re
import uuid

CANCEL="/_bw/cancel/"
DECISION="/_bw/decision/"
TICKET=re.compile(r"a[0-9a-f]{32}")

class Ticket:
    def __init__(self,root,tid):
        if not TICKET.fullmatch(tid):raise ValueError("Invalid ticket")
        self.entry=Path(root)/tid
        self.owner=self.entry.with_suffix(".owner")
        self.ack=self.entry.with_suffix(".ack")

    def start(self):
        with os.fdopen(os.open(self.owner,os.O_WRONLY|os.O_EXCL|os.O_CREAT,0o600),"wb") as f:
            f.write(b"P")

    @contextlib.contextmanager
    def lock(self):
        import fcntl
        try:f=self.owner.open("r+b",buffering=0)
        except FileNotFoundError:
            yield None
            return
        with f:
            fcntl.flock(f,fcntl.LOCK_EX)
            try:match=os.path.samestat(os.fstat(f.fileno()),self.owner.stat())
            except FileNotFoundError:match=False
            yield f if match else None

    @staticmethod
    def state(f):
        if not f:return None
        return os.pread(f.fileno(),1,0)

    @staticmethod
    def set(f,state):
        if os.pwrite(f.fileno(),state,0)!=1:raise OSError("Ticket state not persisted")

    def cancel(self):
        with self.lock() as f:
            state=self.state(f)
            if not state:return "gone"
            if state==b"D":return "consumer"
            if state not in (b"P",b"X"):raise RuntimeError("Invalid owner")
            self.set(f,b"X")
            if not self.entry.is_file():return "cancelled_before_publish"
            self.ack.touch(mode=0o600,exist_ok=True)
            return "cancelled"

    def close_unpublished(self):
        with self.lock() as f:
            if f and not self.entry.is_file():self.owner.unlink(missing_ok=True)

    def retire(self):
        with self.lock() as f:
            if f:self.owner.unlink(missing_ok=True)

    def abort_unallocated(self):
        with self.lock() as f:
            if self.state(f)==b"D" and self.entry.is_file():
                self.ack.touch(mode=0o600,exist_ok=True)
                return True
            return False


class TicketControl:
    def __init__(self,app):
        self.app=app
        self.root=Path(os.environ["BW_BRIDGE"])
        self.producer=os.environ["BW_ROLE"]=="producer"
        self.token=os.environ.get("BW_CONTROL_TOKEN")
        self.boot=os.environ["BW_INSTANCE"]
        self.profile=os.environ.get("BW_AGENT_PROFILE","core")
        self.plans=self.root/"plans"
        self.cleanup=0.

    def authorized(self,scope,headers):
        if self.token:
            return hmac.compare_digest(headers.get(b"authorization",b""),("Bearer "+self.token).encode())
        return (scope.get("client") or ("",))[0] in ("127.0.0.1","::1")

    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":return await self.app(scope,receive,send)
        path=scope["path"]
        headers=dict(scope["headers"])
        async def answer(status,value):
            content=json.dumps(value if isinstance(value,dict) else {"state":value}).encode()
            await send({"type":"http.response.start","status":status,
                        "headers":[(b"content-type",b"application/json"),(b"content-length",str(len(content)).encode())]})
            await send({"type":"http.response.body","body":content})
        if path.startswith(DECISION):
            if self.producer or not self.authorized(scope,headers):return await answer(403,"forbidden")
            tid=path[len(DECISION):]
            if scope["method"]!="POST" or not TICKET.fullmatch(tid):return await answer(400,"invalid")
            plan=self.plans/tid
            deadline=time.monotonic()+12
            while time.monotonic()<deadline:
                try:
                    data=json.loads(plan.read_bytes())
                    plan.unlink(missing_ok=True)
                    return await answer(200,data)
                except FileNotFoundError:await asyncio.sleep(.005)
            return await answer(504,"scheduler_timeout")
        if path.startswith(CANCEL):
            if not self.producer or not self.authorized(scope,headers):return await answer(403,"forbidden")
            tid=path[len(CANCEL):]
            if scope["method"]!="POST" or not TICKET.fullmatch(tid):return await answer(400,"invalid")
            result=Ticket(self.root,tid).cancel()
            print("AGENT_CANCEL",tid,result,flush=True)
            return await answer(200,result)
        if path in ("/health","/reset_prefix_cache"):
            if not self.producer and time.monotonic()>self.cleanup:
                self.cleanup=time.monotonic()+30
                if self.plans.is_dir():
                    for f in self.plans.iterdir():
                        with contextlib.suppress(FileNotFoundError):
                            if TICKET.fullmatch(f.name) and time.time()-f.stat().st_mtime>60:f.unlink()
            async def response(message):
                if message["type"]=="http.response.start" and 200<=message["status"]<300:
                    if path=="/reset_prefix_cache":self.boot=uuid.uuid4().hex
                    message={**message,"headers":[*message.get("headers",[]),(b"x-bw-instance",self.boot.encode()),(b"x-bw-stack",self.profile.encode())]}
                await send(message)
            return await self.app(scope,receive,response)
        if (self.producer and path=="/v1/completions" and scope["method"]=="POST"
                and b"x-bw-ticket" in headers):
            if not self.authorized(scope,headers):return await answer(403,"forbidden")
            try:token=Ticket(self.root,headers[b"x-bw-ticket"].decode("ascii"))
            except ValueError:return await answer(400,"invalid")
            try:token.start()
            except FileExistsError:return await answer(409,"duplicate")
            try:return await self.app(scope,receive,send)
            finally:token.close_unpublished()
        return await self.app(scope,receive,send)
