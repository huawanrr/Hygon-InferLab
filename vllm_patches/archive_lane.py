import os
import time
from queue import Queue,Empty
from threading import Thread,Event
from .handoff import emit
from .load_failure import blocks_used

def modes(request):
    selected=request[7] if len(request)>7 else "default"
    if selected=="default":
        return os.getenv("BW_STORE_ASYNC")=="1",os.getenv("BW_STORE_VERIFY","1")!="0"
    if selected not in ("async","async-check","sync","sync-check"):raise ValueError("invalid Store test mode")
    return selected.startswith("async"),selected.endswith("-check")

class ArchiveLane:
    def __init__(self,archive):
        import torch
        self.archive=archive
        self.device=archive.views[0].device
        self.stream=torch.cuda.Stream(device=self.device,priority=-1)
        print("BW_ARCHIVE_PRIORITY",archive.rank,self.stream.priority,flush=True)
        self.jobs=Queue()
        self.ready=Queue()
        self.active=set()
        self.dead=None
        self.closed=False
        self.worker=Thread(target=self.run,daemon=True,name="bw-store")
        self.worker.start()

    def check(self):
        if self.dead is not None:raise RuntimeError("archive worker failed") from self.dead
        if self.closed or not self.worker.is_alive():raise RuntimeError("archive worker unavailable")

    def close(self):
        if self.closed:return
        self.closed=True
        if self.worker.is_alive():
            self.jobs.put(None)
            self.worker.join()
        if self.dead is not None:raise RuntimeError("archive worker failed during shutdown") from self.dead

    def post(self,rid,action,retire=(),private=False):
        import torch
        self.check()
        if rid in self.active:raise RuntimeError("duplicate archive operation")
        event=None
        if action[0]!="restore" or not private:
            event=torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
        wait=None if modes(action)[0] else Event()
        self.jobs.put((rid,action,retire,event,time.monotonic(),wait))
        self.active.add(rid)
        if wait is not None:
            while not wait.wait(.1):self.check()

    def retire(self,jobs):
        self.check()
        if jobs:self.jobs.put((None,None,jobs,None,time.monotonic(),None))

    def run(self):
        try:self.process()
        except BaseException as exc:self.dead=exc

    def process(self):
        import torch
        torch.cuda.set_device(self.device)
        a=self.archive
        with torch.cuda.stream(self.stream),torch.inference_mode():
            while True:
                try:
                    item=self.jobs.get(timeout=.1 if a.reclaimer.pending else None)
                except Empty:
                    self.collect()
                    continue
                if item is None:
                    if a.reclaimer.pending:
                        self.collect()
                        if a.reclaimer.pending:emit("tier_gc_pending",[],rank=a.rank,count=len(a.reclaimer.pending))
                    return
                rid,task,retire,fence,posted,wait=item
                if task is not None:
                    start=time.monotonic()
                    failed=set()
                    error=False
                    try:
                        if fence is not None:self.stream.wait_event(fence)
                        a.execute(task)
                        self.stream.synchronize()
                    except Exception as exc:
                        error=True
                        try:self.stream.synchronize()
                        except Exception as sync:
                            emit("store_device_error",task[1],rank=a.rank,operation=task[0],error=type(sync).__name__)
                            raise
                        if task[0]=="restore":
                            failed=blocks_used(task[4])
                            if len(task)>8 and task[8] is not None:failed=failed|{task[8]}
                        emit("store_failed",task[1],rank=a.rank,operation=task[0],error=type(exc).__name__,detail=str(exc)[:180])
                    emit("store_lane",task[1],rank=a.rank,operation=task[0],verify=modes(task)[1],asynchronous=wait is None,
                         queued=start-posted,elapsed=time.monotonic()-start,failed=error,fence=fence is not None,priority=self.stream.priority)
                    task=item=None
                    self.ready.put((rid,failed))
                    if wait is not None:wait.set()
                for job in retire:
                    try:a.reclaimer.schedule(*job)
                    except Exception as exc:
                        emit("tier_gc_error",job[0],rank=a.rank,error=type(exc).__name__,detail=str(exc)[:160])
                        raise
                if a.reclaimer.pending:self.collect()

    def collect(self):
        try:self.archive.reclaimer.poll()
        except Exception as exc:
            emit("tier_gc_error",[],rank=self.archive.rank,error=type(exc).__name__,detail=str(exc)[:160])

    def poll(self):
        self.check()
        result=set()
        while True:
            try:rid,failed=self.ready.get_nowait()
            except Empty:return result
            self.active.remove(rid)
            self.archive.failures.update(failed)
            result.add(rid)
