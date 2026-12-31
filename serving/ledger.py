import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time

from vllm_patches.first_input import proof
from .protocol import identity

SCHEMA="""CREATE TABLE IF NOT EXISTS pools(id TEXT PRIMARY KEY,ok INTEGER,checked DOUBLE PRECISION,blocked DOUBLE PRECISION,epoch INTEGER,reason TEXT);
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,pool TEXT,epoch INTEGER,rank INTEGER,n INTEGER,digest TEXT,until DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS holds(id TEXT PRIMARY KEY,pool TEXT,session TEXT UNIQUE,lane TEXT,work INTEGER,units INTEGER,until DOUBLE PRECISION);
CREATE INDEX IF NOT EXISTS sessions_expire ON sessions(until);
CREATE INDEX IF NOT EXISTS holds_expire ON holds(until);
CREATE TABLE IF NOT EXISTS recoveries(id TEXT PRIMARY KEY,until DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS faults(id TEXT PRIMARY KEY,failures INTEGER,stamp DOUBLE PRECISION);
CREATE TABLE IF NOT EXISTS instances(id TEXT PRIMARY KEY,boot TEXT);
CREATE TABLE IF NOT EXISTS counters(k TEXT PRIMARY KEY,n BIGINT);
"""

class StorageError(Exception):
    pass

class Denied(Exception):
    def __init__(self,status,reason):
        self.status=status
        self.reason=reason
        super().__init__(reason)

@dataclass(frozen=True)
class Hold:
    tid:str
    pool:str
    key:str
    rank:int
    lane:str
    tokens:int
    local:int
    epoch:int
    cost_ms:float
    alone:bool=False

def boundary(ids,messages=None):
    size=max(0,(len(ids)-17)//528*528)
    if size:return size,proof(ids[:size])
    if messages:
        key=json.dumps(messages,sort_keys=True,ensure_ascii=False,separators=(",",":"))
        return 0,"chat-"+str(len(messages))+"-"+identity("chat",key)
    return 0,"ids-"+str(len(ids))+"-"+proof(ids)

def matches_history(prior,ids,messages):
    if not prior:return False
    n,digest=prior[3:5]
    if n>0:return n<=len(ids) and proof(ids[:n])==digest
    fields=digest.split("-",2)
    if len(fields)!=3 or not fields[1].isdigit():return False
    mode,count,wanted=fields[0],int(fields[1]),fields[2]
    if mode=="chat" and messages and 0<count<=len(messages):
        key=json.dumps(messages[:count],sort_keys=True,ensure_ascii=False,separators=(",",":"))
        return identity("chat",key)==wanted
    return mode=="ids" and 0<count<=len(ids) and proof(ids[:count])==wanted

class Ledger:
    def __init__(self,path,clock=time.time,lease=15.,history=1800.,health=10.,max_entries=10000):
        self.path=str(path)
        self.configure(clock,lease,history,health,max_entries)
        self.prepare(path)

    def configure(self,clock,lease,history,health,max_entries):
        self.clock=clock
        self.lease=lease
        self.history=history
        self.health=health
        self.max_entries=max_entries
        if min(lease,history,health,max_entries)<=0:raise ValueError("Invalid lifetime")

    def prepare(self,path):
        Path(path).parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with contextlib.closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def instant(self,db):
        return self.clock()

    def timestamp(self):
        return self.clock()

    def close(self):
        pass

    def read(self):
        return contextlib.closing(self.connect())

    def connect(self):
        return sqlite3.connect(self.path,timeout=2.,isolation_level=None)

    @contextlib.contextmanager
    def edit(self):
        with contextlib.closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def count(db,name):
        db.execute("INSERT INTO counters VALUES (?,1) ON CONFLICT(k) DO UPDATE SET n=counters.n+1",(name,))

    def probe(self,pool,ttl):
        with self.edit() as db:
            now=self.instant(db)
            rec=db.execute("SELECT ok,checked,blocked FROM pools WHERE id=?",(pool,)).fetchone()
            if not rec or rec[0] and rec[1]>=now-self.health:return "healthy"
            if rec[2]>now:return "blocked"
            if db.execute("SELECT 1 FROM recoveries WHERE id=? AND until>?",(pool,now)).fetchone():
                return "blocked"
            if rec[0]:
                db.execute("UPDATE pools SET ok=0,reason='expired' WHERE id=?",(pool,))
                self.count(db,"down")
            db.execute("INSERT INTO recoveries VALUES(?,?) ON CONFLICT(id) DO UPDATE SET until=excluded.until",(pool,now+ttl))
            self.count(db,"recovery_check")
            return "recover"

    def fail(self,pool,reason,cooldown,epoch=None,limit=3):
        with self.edit() as db:
            now=self.instant(db)
            rec=db.execute("SELECT ok,epoch FROM pools WHERE id=?",(pool,)).fetchone()
            if not rec or not rec[0] or epoch is not None and rec[1]!=epoch:return False
            channel="health" if reason=="health" else "request"
            key=pool+"#"+channel
            row=db.execute("SELECT failures,stamp FROM faults WHERE id=?",(key,)).fetchone()
            if channel=="health" and row and now-row[1]<.5:return False
            fails=row[0]+1 if row and now-row[1]<=180 else 1
            db.execute("INSERT INTO faults VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET failures=excluded.failures,stamp=excluded.stamp",
                       (key,fails,now))
            self.count(db,"failed_"+channel)
            if fails<limit:return False
            db.execute("UPDATE pools SET ok=0,blocked=?,checked=?,reason=? WHERE id=?",(now+cooldown,now,reason,pool))
            self.count(db,"down")
            return True

    def mark(self,pool,ok,reason="",cooldown=0.,started=None,verified=False,instance=None):
        with self.edit() as db:
            now=self.instant(db)
            rec=db.execute("SELECT ok,checked,blocked,epoch FROM pools WHERE id=?",(pool,)).fetchone()
            if rec and started is not None and rec[1]>started:return False
            if ok and rec and (now<rec[2] or started is not None and not rec[0] and not verified):return False
            if verified or not ok:db.execute("DELETE FROM recoveries WHERE id=?",(pool,))
            epoch=rec[3] if rec else 0
            if ok:
                db.execute("DELETE FROM faults WHERE id=?",(pool+"#health",))
                if not rec or not rec[0] or verified:
                    db.execute("DELETE FROM faults WHERE id=?",(pool+"#request",))
                if instance:
                    last=db.execute("SELECT boot FROM instances WHERE id=?",(pool,)).fetchone()
                    if last and last[0]!=instance:
                        epoch+=1
                        self.count(db,"restart")
                        db.execute("DELETE FROM faults WHERE id=?",(pool+"#request",))
                    db.execute("INSERT INTO instances VALUES(?,?) ON CONFLICT(id) DO UPDATE SET boot=excluded.boot",(pool,instance))
            if not rec or rec[0]!=int(ok):self.count(db,"up" if ok else "down")
            until=0. if ok else max(now+cooldown,rec[2] if rec else 0.)
            db.execute("INSERT INTO pools VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET ok=excluded.ok,checked=excluded.checked,blocked=excluded.blocked,epoch=excluded.epoch,reason=excluded.reason",(pool,int(ok),now,until,epoch,reason))
            return True

    def status(self):
        with self.read() as db:
            now=self.instant(db)
            pools={k:dict(ready=bool(ok and t>=now-self.health and b<=now),checked=t,
                          retry=max(b-now,0),epoch=e,reason=why)
                    for k,ok,t,b,e,why in db.execute("SELECT * FROM pools")}
            load={k:dict(active=n,cold=c,work=w) for k,n,c,w in db.execute(
                "SELECT pool,sum(units),sum(CASE WHEN lane='cold' AND work>0 THEN 1 ELSE 0 END),sum(work) FROM holds WHERE until>? GROUP BY pool",(now,))}
            for key,n in db.execute("SELECT id,failures FROM faults"):
                pool,channel=key.rsplit("#",1)
                if pool in pools:pools[pool][channel+"_failures"]=n
            count=dict(db.execute("SELECT k,n FROM counters"))
            sessions=db.execute("SELECT count(*) FROM sessions WHERE until>?",(now,)).fetchone()[0]
        return dict(pools=pools,load=load,sessions=sessions,counters=count)

    def reserve(self,pairs,tid,key,ids,budget_ms=None,choices=1,messages=None):
        with self.edit() as db:
            now=self.instant(db)
            expired=db.execute("DELETE FROM holds WHERE until<=?",(now,)).rowcount
            if expired:db.execute("INSERT INTO counters VALUES ('expired',?) ON CONFLICT(k) DO UPDATE SET n=counters.n+excluded.n",(expired,))
            db.execute("DELETE FROM sessions WHERE until<=?",(now,))
            session=key or tid
            if db.execute("SELECT 1 FROM holds WHERE session=?",(session,)).fetchone():
                self.count(db,"busy_session")
                result=Denied(409,"session_busy")
            else:
                result=self._select(db,pairs,tid,key,ids,budget_ms,choices,now,messages)
                if isinstance(result,Denied):self.count(db,result.reason)
                else:
                    db.execute("INSERT INTO holds VALUES(?,?,?,?,?,?,?)",
                        (tid,result.pool,session,result.lane,result.tokens,choices,now+self.lease))
                    self.count(db,"accepted_"+result.lane)
        if isinstance(result,Denied):raise result
        return result

    def _select(self,db,pairs,tid,key,ids,budget_ms,choices,now,messages):
        prior=db.execute("SELECT pool,epoch,rank,n,digest FROM sessions WHERE id=?",(key,)).fetchone() if key else None
        matches=matches_history(prior,ids,messages)
        candidates=[]
        healthy=0
        out_of_time=False
        for p in pairs:
            epoch=db.execute("SELECT epoch FROM pools WHERE id=? AND ok=1 AND checked>=? AND blocked<=?",
                             (p.key,now-self.health,now)).fetchone()
            if not epoch or p.drain:continue
            healthy+=1
            affine=bool(matches and prior[0]==p.key and prior[1]==epoch[0])
            local=prior[3] if affine else 0
            work=max(1,len(ids)-local)
            lane="cold" if work>1056 and (not affine or work>8448) else ("warm" if affine else "short")
            if p.lane=="warm" and lane=="cold":continue
            active,cold,busy=db.execute("SELECT coalesce(sum(units),0),coalesce(sum(CASE WHEN lane='cold' AND work>0 THEN 1 ELSE 0 END),0),coalesce(sum(work),0) FROM holds WHERE pool=?",(p.key,)).fetchone()
            if active+choices>p.slots or cold>=p.cold and lane=="cold" or busy+work>p.tokens:continue
            cost=1000*(work+busy)/p.rate
            if budget_ms is not None and cost>budget_ms:
                out_of_time=True
                continue
            rank=prior[2] if affine else int(identity(p.key,key or tid)[:8],16)%4
            prefer=0 if p.lane==("cold" if lane=="cold" else "warm") else 1 if p.lane=="any" else 2
            order=(not affine,prefer,active/p.slots,cost,identity(p.key,key or tid))
            h=Hold(tid,p.key,key,rank,lane,work,local,epoch[0],cost,active==0)
            candidates.append((order,h))
        if candidates:return min(candidates,key=lambda r:r[0])[1]
        if not healthy:return Denied(503,"no_healthy_pool")
        return Denied(429,"first_token_budget" if out_of_time else "capacity")

    def renew(self,h):
        with self.edit() as db:
            now=self.instant(db)
            return db.execute("UPDATE holds SET until=? WHERE id=? AND until>?",(now+self.lease,h.tid,now)).rowcount==1

    def decoded(self,h):
        with self.edit() as db:
            return db.execute("UPDATE holds SET work=0 WHERE id=? AND until>?",(h.tid,self.instant(db))).rowcount==1

    def finish(self,h,ids,ok,messages=None):
        with self.edit() as db:
            now=self.instant(db)
            found=db.execute("DELETE FROM holds WHERE id=? AND until>?",(h.tid,now)).rowcount
            if not found:return False
            self.count(db,"completed" if ok else "aborted")
            if ok and db.execute("SELECT 1 FROM pools WHERE id=? AND epoch=? AND ok=1",(h.pool,h.epoch)).fetchone():
                db.execute("DELETE FROM faults WHERE id=?",(h.pool+"#request",))
                if not h.key:return True
                n,digest=boundary(ids,messages)
                db.execute("INSERT INTO sessions VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET pool=excluded.pool,epoch=excluded.epoch,rank=excluded.rank,n=excluded.n,digest=excluded.digest,until=excluded.until",
                    (h.key,h.pool,h.epoch,h.rank,n,digest,now+self.history))
                db.execute("DELETE FROM sessions WHERE id IN (SELECT id FROM sessions ORDER BY until DESC,id LIMIT 2147483647 OFFSET ?)",(self.max_entries,))
            return True
