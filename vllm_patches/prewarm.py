import os
import time
import threading
from collections import OrderedDict
from pathlib import Path
from .handoff import emit

class Prewarm:
    def __init__(self,backend,rank):
        self.store=backend
        self.rank=rank
        self.root=Path(os.environ["BW_FEEDBACK"])
        self.entries=OrderedDict()
        self.ready=OrderedDict()
        self.lock=threading.Lock()
        mib=int(os.getenv("BW_PREFETCH_MIB","1024"))
        if not 128<=mib<=3072:raise ValueError("prefetch memory budget")
        self.budget=mib<<20
        self.loading=set()
        self.cancelled=set()
        self.worker=None
        self.stop=threading.Event()

    def arm(self,tid,keys,total):
        if total>self.budget:return
        with self.lock:
            if self.stop.is_set():return
            self.entries[tid]=(time.monotonic()+300,list(keys),total)
            while len(self.entries)>128:self.entries.popitem(last=False)
            if self.worker is None:
                self.worker=threading.Thread(target=self.poll,daemon=True)
                self.worker.start()

    def close(self):
        with self.lock:
            self.stop.set()
            self.entries.clear()
            self.ready.clear()
            worker=self.worker
        if worker is not None:worker.join()

    def poll(self):
        while not self.stop.is_set():
            with self.lock:
                now=time.monotonic()
                for k,v in list(self.entries.items()):
                    if v[0]<now:self.entries.pop(k)
                for k,v in list(self.ready.items()):
                    if v[0]<now:self.ready.pop(k)
                if not self.entries and not self.ready:
                    self.worker=None
                    return
                check=list(self.entries)
            for tid in check:
                if self.stop.is_set():return
                if not (self.root/f"hint-{tid}").is_file():continue
                with self.lock:
                    entry=self.entries.pop(tid,None)
                    if not entry:continue
                    self.loading.add(tid)
                    _,keys,total=entry
                    while self.ready and sum(x[1] for x in self.ready.values())+total>self.budget:
                        self.ready.popitem(last=False)
                start=time.monotonic()
                try:
                    data={k:self.store.get(k) for k in keys}
                    if not all(data.values()) or sum(len(x) for x in data.values())!=total:raise ValueError("missing values")
                    with self.lock:
                        if self.stop.is_set() or tid in self.cancelled:continue
                        self.ready[tid]=(time.monotonic()+40,total,data)
                    emit("tier_prefetch",tid,rank=self.rank,bytes=total,seconds=time.monotonic()-start)
                except Exception as exc:emit("prefetch_miss",tid,rank=self.rank,error=type(exc).__name__)
                finally:
                    with self.lock:
                        self.loading.discard(tid)
                        self.cancelled.discard(tid)
            self.stop.wait(.05)

    def cancel(self,tid):
        with self.lock:
            self.entries.pop(tid,None)
            self.ready.pop(tid,None)
            if tid in self.loading:self.cancelled.add(tid)
            return tid not in self.loading

    def take(self,tid):
        with self.lock:
            self.entries.pop(tid,None)
            if tid in self.loading:self.cancelled.add(tid)
            item=self.ready.pop(tid,None)
            return item[2] if item and item[0]>time.monotonic() else None
