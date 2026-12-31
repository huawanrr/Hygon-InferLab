import os
import time
from .handoff import emit
from .hetero_layout import compile_plan

class Pending:
    def __init__(self):
        self.entries={}

    def enqueue(self,rid,lease,submit):
        if rid in self.entries:raise RuntimeError("duplicate deferred receive")
        payload=lease.__enter__()
        try:
            event,finish=submit(payload)
        except BaseException as exc:
            lease.__exit__(type(exc),exc,exc.__traceback__)
            raise
        self.entries[rid]=(event,finish,lease)

    def completed(self):
        done=set()
        for rid,(event,finish,lease) in list(self.entries.items()):
            if not event.query():continue
            finish()
            lease.__exit__(None,None,None)
            self.entries.pop(rid)
            done.add(rid)
        return done

class Ticket:
    def __init__(self,future):
        self.future=future

    def query(self):
        return self.future.done() and self.future.result()[0].query()

    def finish(self):
        self.future.result()[1]()

class ReadyWatch:
    def __init__(self,device=None):
        from queue import SimpleQueue
        from threading import Thread
        self.device=device
        self.queue=SimpleQueue()
        self.thread=Thread(target=self.run,daemon=True,name="bw-ready")
        self.thread.start()

    def submit(self,event,callback):
        self.queue.put((event,callback))

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=3.)
        if self.thread.is_alive():raise TimeoutError("bridge completion observer did not stop")

    def run(self):
        from queue import Empty
        if self.device is not None:
            import torch
            torch.cuda.set_device(self.device)
        pending=[]
        stopping=False
        while not stopping or pending:
            try:
                item=self.queue.get(timeout=.00025 if pending else None)
                if item is None:stopping=True
                else:pending.append((*item,time.monotonic()))
            except Empty:pass
            active=[]
            for event,callback,start in pending:
                try:
                    if event.query():callback(start,time.monotonic())
                    elif stopping:emit("bridge_observer_incomplete",[],since=start)
                    else:active.append((event,callback,start))
                except Exception as error:emit("bridge_observer_error",[],reason=type(error).__name__)
            pending=active

class Receiver(Pending):
    def __init__(self,cache):
        import torch
        super().__init__()
        self.cache=cache
        self.device=cache.storage.device
        self.stream=torch.cuda.Stream(device=self.device,priority=-1)
        print("BW_RECEIVER_PRIORITY",cache.rank,self.stream.priority,flush=True)
        from concurrent.futures import ThreadPoolExecutor
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="bw-bridge")
        self.monitor=ReadyWatch(self.device)
        self.failure=None
        self.quarantined={}
        self.backlog=set()
        print("BW_BRIDGE_ASYNC",cache.rank,flush=True)

    def enqueue(self,rid,lease,submit):
        if self.quarantined or rid in self.backlog:raise RuntimeError("pending bridge completion")
        return super().enqueue(rid,lease,submit)

    def completed(self):
        if self.quarantined:raise RuntimeError("pending GPU synchronization failure")
        done,self.backlog=self.backlog,set()
        problems=[]
        for rid,(event,finish,lease) in list(self.entries.items()):
            error=None
            try:
                if not event.query():continue
                finish()
            except Exception as exc:
                error=exc
                try:self.stream.synchronize()
                except Exception as fault:
                    self.quarantined[rid]=self.entries.pop(rid)
                    problems.append(fault)
                    continue
            self.entries.pop(rid)
            try:
                lease.__exit__(None,None,None)
            except Exception as exc:problems.append(exc)
            if error is not None:
                if self.failure is None:
                    problems.append(error)
                    continue
                try:self.failure(rid,error)
                except Exception as exc:
                    problems.append(exc)
                    continue
            done.add(rid)
        if problems:
            self.backlog=done
            raise problems[0]
        return done

    def close(self):
        self.pool.shutdown(wait=True)
        try:
            self.stream.synchronize()
            errors=[]
            for rid,(_,_,lease) in list(self.quarantined.items()):
                self.quarantined.pop(rid)
                try:lease.__exit__(None,None,None)
                except Exception as exc:errors.append(exc)
            self.completed()
            if self.entries:raise RuntimeError("undrained bridge leases")
            if errors:raise errors[0]
        finally:self.monitor.close()

    def queue_copy(self,tid,offer,dest,count,private=False):
        import torch
        dependency=None
        if not private:
            dependency=torch.cuda.Event()
            dependency.record(torch.cuda.current_stream(self.device))
        start=time.monotonic()
        def submit():
            torch.cuda.set_device(self.device)
            with torch.inference_mode():
                return self.launch(tid,offer,dest,count,dependency,start)
        ticket=Ticket(self.pool.submit(submit))
        return ticket,ticket.finish

    def launch(self,tid,offer,dest,count,dependency,queued):
        import torch
        import triton
        from .hetero_copy import _segments,_partial
        cache=self.cache
        start=time.monotonic()
        if not cache.mapped:cache.connect()
        if len(cache.mapped)!=4:raise RuntimeError("missing producer rank")
        for pid in cache.exporters:os.kill(pid,0)
        ops,total=compile_plan(cache.source,cache.layout,offer["blocks"],dest,offer["n"],count,whole=offer.get("whole",False),checkpoint=offer.get("checkpoint"))
        pairs=[(cache.mapped[r]+s,cache.base+d) for items in ops.values() for r,s,d in items]
        if not pairs or any(len(v)>65535 for v in ops.values()):raise ValueError("bad transfer dimensions")
        plan=time.monotonic()
        verify=not cache.checked or bool(offer.get("verify"))
        host=torch.tensor(pairs,dtype=torch.int64,pin_memory=True,device="cpu")
        result=torch.empty(1,dtype=torch.int32,pin_memory=True,device="cpu") if verify else None
        begin,uploaded,moved,complete=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        stream=self.stream
        guard=torch.cuda.Event(enable_timing=True)
        upstream_ready=dependency is None or dependency.query()
        guard.record(stream)
        if dependency is not None:stream.wait_event(dependency)
        try:
            with torch.cuda.stream(stream):
                begin.record()
                device=host.to(self.device,non_blocking=True)
                errors=torch.zeros(1,dtype=torch.int32,device=self.device)
                uploaded.record()
                offset=0
                ready=[]
                for k,v in ops.items():
                    ready.append((k,device[offset:offset+len(v)]))
                    offset+=len(v)
                for test in ([False,True] if verify else [False]):
                    for (w,n,ss,ds),ptrs in ready:
                        kernel=_partial if offer.get("whole") and n not in (1,3,4,528) else _segments
                        kernel[(triton.cdiv(w*n,1024),ptrs.shape[0])](ptrs,w//4,n,ss//4,ds//4,test,errors,256,num_warps=4,num_stages=1)
                    if not test:moved.record()
                if verify:result.copy_(errors,non_blocking=True)
                complete.record()
        except BaseException:
            stream.synchronize()
            raise
        posted=time.monotonic()
        observation={}
        def observe(running,completed):
            observation["at"]=completed
            emit("bridge_ready",tid,rank=cache.rank,worker_delay=running-posted,posted=posted,observed=completed)
        self.monitor.submit(complete,observe)
        def finish(refs=(host,device)):
            if verify and int(result.item()):raise RuntimeError("asynchronous bridge verification failed")
            cache.checked=True
            stop=time.monotonic()
            emit("hetero",tid,dp_rank=cache.rank,n=offer["n"],external=count,groups=[len(g) for g in dest],
                bytes=total,segments=len(pairs),plans=len(ops),pack=posted-queued,move=stop-posted,verified=verify,queue_s=start-queued,
                plan_s=plan-start,submit_s=posted-plan,upload_ms=begin.elapsed_time(uploaded),
                copy_ms=uploaded.elapsed_time(moved),check_ms=moved.elapsed_time(complete),
                upstream_ready=upstream_ready,stream_wait_ms=guard.elapsed_time(begin),whole=bool(offer.get("whole")),
                fence=dependency is not None,priority=stream.priority,
                transfer_start=queued,transfer_post=posted,transfer_end=stop,observed=observation.get("at"),async_bridge=True)
        return complete,finish
