from dataclasses import dataclass
import time
from .handoff import emit

@dataclass
class ArchiveNotice:
    started:set
    completed:set

    def aggregate(self,other):
        return ArchiveNotice(self.started|other.started,self.completed|other.completed)

class Copies:
    def __init__(self,views,budget):
        self.views=views
        self.budget=budget
        self.pending={}
        self.started=set()
        self.completed=set()

    def freeze(self,rid,task):
        import torch
        if len(task)!=9 or task[0]!="save" or rid in self.pending:raise ValueError("bad snapshot job")
        when=time.monotonic()
        groups=task[4]
        if len(groups)!=len(self.views):raise ValueError("group count")
        size=sum((len(b)+1)*v.shape[1] for b,v in zip(groups,self.views) if b)
        if size+sum(self.pending.values())>self.budget:return None
        target=[]
        ids=[]
        for blocks,v in zip(groups,self.views):
            if v.ndim!=2 or v.element_size()!=1 or v.stride(1)!=1 or any(not 0<i<len(v) for i in blocks):
                raise ValueError("invalid snapshot extent")
        d=self.views[0].device
        if d.type=="cuda" and torch.cuda.mem_get_info(d)[0]<size+(768<<20):return None
        try:
            for blocks,v in zip(groups,self.views):
                x=v.new_empty((len(blocks)+1 if blocks else 0,v.shape[1]))
                if blocks:
                    index=torch.tensor(blocks,device=d,dtype=torch.long)
                    torch.index_select(v,0,index,out=x[1:])
                ids.append(list(range(1,1+len(blocks))))
                target.append(x)
            if d.type=="cuda":
                ready=torch.cuda.Event()
                ready.record(torch.cuda.current_stream(d))
                ready.synchronize()
        except torch.OutOfMemoryError:
            if d.type=="cuda":torch.cuda.current_stream(d).synchronize()
            return None
        self.pending[rid]=size
        self.started.add(rid)
        emit("save_snapshot",task[1],bytes=size,seconds=time.monotonic()-when)
        return (*task[:4],ids,*task[5:],target)

    def acknowledge(self,ready):
        done=self.pending.keys() & ready
        self.completed.update(done)
        for rid in done:self.pending.pop(rid)
        return ready-done

    def take(self):
        if not (self.started or self.completed):return None
        value=ArchiveNotice(self.started,self.completed)
        self.started=set()
        self.completed=set()
        return value
