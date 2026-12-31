import os
import tempfile
from threading import Event
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from cold_store import Store

def main():
    block=4096
    def data(i):return bytes([i%256])*block
    with tempfile.TemporaryDirectory(dir="/tmp",prefix="bw-uring-") as directory:
        path=Path(directory)/"pages"
        s=Store(str(path),block,80)
        for i in range(70):s.put(i,data(i))
        pages,count=s.batch_prefetch([0,1,1]+list(range(70)))
        assert count==70 and pages==[data(x) for x in [0,1,1]+list(range(70))]
        try:s.put(1,data(22))
        except ValueError:pass
        else:raise ValueError("implicit replacement")
        s.put(1,data(73),replace=True)
        assert s.batch_prefetch([1])[0]==[data(73)]
        assert s.discard(1) and not s.discard(1)
        try:s.batch_prefetch([1])
        except IndexError:pass
        else:raise ValueError("stale slot")
        s.put(1,data(74))
        os.truncate(path,block*69)
        try:s.batch_prefetch([0,69,32])
        except RuntimeError as exc:
            if "bad completion 0" not in str(exc):raise
            error=str(exc)
        else:raise ValueError("short read not detected")
        try:s.batch_prefetch(list(range(70)))
        except RuntimeError as exc:assert "bad completion 0" in str(exc)
        else:raise ValueError("late short read not detected")
        assert s.batch_prefetch([1,32])[0]==[data(74),data(32)]
        s.put(69,data(76),replace=True)
        assert s.batch_prefetch([69])[0]==[data(76)]
        def thread(seed):
            seen=0
            for n in range(75):
                if seed==0:s.put(20,data(77+n%2),replace=True)
                else:
                    try:values,_=s.batch_prefetch([20,20,10])
                    except IndexError:continue
                    assert values[0]==values[1] and values[0] in (data(20),data(77),data(78)) and values[2]==data(10)
                    seen+=1
            return seen
        with ThreadPoolExecutor(max_workers=3) as pool:readers=list(pool.map(thread,range(3)))
        assert s.batch_prefetch([20,20])[0]==[data(77)]*2
        from threading import Barrier
        ready=Barrier(2)
        expected=s.batch_prefetch(list(range(70)))[0]
        before=s.concurrent_writes()
        def mixed(i):
            ready.wait()
            if i:
                for k in range(160):s.put(71,data(k),replace=True)
            else:
                for k in range(60):assert s.batch_prefetch(list(range(70)))[0]==expected
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(mixed,range(2)))
        overlap=s.concurrent_writes()-before
        assert overlap>0 and s.batch_prefetch([71])[0]==[data(159)]
        running,stop=Event(),Event()
        def repeated():
            while not stop.is_set():
                try:
                    assert s.batch_prefetch(list(range(70)))[0]==expected
                    running.set()
                except IndexError:return
        with ThreadPoolExecutor(max_workers=4) as pool:
            repeat=[pool.submit(repeated) for i in range(3)]
            try:
                assert running.wait(4)
                assert pool.submit(s.discard,9).result(timeout=4)
                try:s.batch_prefetch([9])
                except IndexError:pass
                else:raise ValueError("read after discard")
            finally:stop.set()
            for task in repeat:task.result()
        s.put(9,data(45))
        assert s.batch_prefetch([9])[0]==[data(45)]
        fault=os.getenv("BW_COLD_FAULT")=="1"
        if fault:
            s.put(79,data(30))
            try:s.put(79,data(79),replace=True)
            except RuntimeError as exc:assert "Input/output" in str(exc)
            else:raise ValueError("writer fault missing")
            assert s.batch_prefetch([79])[0]==[data(30)]
            try:s.put(20,data(5),replace=True)
            except RuntimeError as exc:assert "failed lane" in str(exc)
            else:raise ValueError("failed writer reused")
            assert s.batch_prefetch([20])[0]==[data(77)]
            with ThreadPoolExecutor(max_workers=1) as pool:
                def partial_submit():
                    try:s.batch_prefetch(list(range(19)))
                    except RuntimeError as exc:
                        assert "Input/output" in str(exc)
                        return
                    raise ValueError("fault missing")
                pool.submit(partial_submit).result(timeout=5)
                assert s.discard(0)
                try:s.batch_prefetch([1])
                except RuntimeError as exc:assert "failed lane" in str(exc)
                else:raise ValueError("failed lane reused")
        print(json.dumps(dict(block=block,unique=count,short_read=error,recovered=True,reused=True,other_slot_writes_during_read=overlap,
            late_short=True,concurrent_discard=True,partial_submission=fault,failed_writer_preserved=fault,
            concurrent_success=readers,post_recovery=True,storage="tmp-overlay",multi_drive=False)))
        del s

if __name__=="__main__":main()
