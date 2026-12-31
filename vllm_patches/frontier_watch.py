from collections import OrderedDict,defaultdict
from functools import wraps
from hashlib import sha256
from pathlib import Path
from .handoff import emit

class FrontierWatch:
    def __init__(self,pool,limit=256):
        if type(limit) is not int or limit<=0:raise ValueError("invalid watch limit")
        self.pool=pool
        self.limit=limit
        self.hints=OrderedDict()
        self.index=defaultdict(set)

    def offer(self,tid,path,entry,hint):
        from .publication import publish
        self.register(tid,path,entry)
        try:publish(path,hint)
        except BaseException:
            self.forget(tid)
            raise

    def register(self,tid,path,entry):
        if tid in self.hints:raise ValueError("duplicate P frontier")
        _,n,slots=entry
        if path.name!="pkeep-"+tid or not tid or "/" in tid or "\\" in tid:raise ValueError("unexpected marker")
        keys=frozenset(h for _,h,_ in slots)
        if not keys or None in keys or n<=0:raise ValueError("empty P frontier")
        if len(self.hints)>=self.limit:
            for prior,(old,_,_) in list(self.hints.items()):
                if not old.exists():self.forget(prior)
        while len(self.hints)>=self.limit:self.invalidate(next(iter(self.hints)),"watch_limit")
        self.hints[tid]=(path,n,keys)
        for key in keys:self.index[key].add(tid)

    def forget(self,tid):
        path,n,keys=self.hints.pop(tid)
        for key in keys:
            self.index[key].remove(tid)
            if not self.index[key]:del self.index[key]
        return path,n

    def invalidate(self,tid,reason):
        path,n=self.forget(tid)
        try:path.unlink()
        except FileNotFoundError:return
        except OSError as exc:
            emit("p_frontier_error",tid,error=type(exc).__name__)
            return
        emit("p_frontier_lost",tid,boundary=n,reason=reason)

    def removed(self,keys):
        if not self.hints:return
        for key in keys:
            if key in self.index and self.pool.cached_block_hash_to_block.get_one_block(key) is None:
                for tid in tuple(self.index[key]):self.invalidate(tid,"eviction")

    def attach(self):
        pool=self.pool
        old=pool._emit_block_removed_events
        reset=pool.reset_prefix_cache
        @wraps(old)
        def notify(*args,**kwargs):
            keys=args[0] if args else next(iter(kwargs.values()))
            self.removed(keys)
            return old(*args,**kwargs)
        @wraps(reset)
        def clear(*args,**kwargs):
            result=reset(*args,**kwargs)
            if result:
                for tid in list(self.hints):self.invalidate(tid,"reset")
            return result
        pool._emit_block_removed_events=notify
        pool.reset_prefix_cache=clear
        return self

def install(pool):
    import inspect
    path=Path(inspect.getfile(type(pool)))
    if sha256(path.read_bytes()).hexdigest()!="709b67ebcd2ee393654c3a875f8ecb360b22bcd10f43503be078e692dd38fc20":
        raise ImportError("unexpected producer block pool")
    if not callable(getattr(pool.cached_block_hash_to_block,"get_one_block",None)):raise ImportError("missing block map")
    print("BW_FRONTIER_TRACK",flush=True)
    return FrontierWatch(pool).attach()
