from types import SimpleNamespace as S
import json
import pytest
from vllm_patches.frontier_watch import FrontierWatch

def setup_watch(tmp_path,limit=3):
    pages={}
    seen=[]
    pool=S(cached_block_hash_to_block=S(get_one_block=pages.get),reset_prefix_cache=lambda success:success,
        _emit_block_removed_events=lambda hashes:seen.extend(hashes))
    watch=FrontierWatch(pool,limit).attach()
    def seed(tid,keys):
        path=tmp_path/("pkeep-"+tid)
        pages.update({k:object() for k in keys})
        watch.offer(tid,path,(123.,528,[(i,k,528) for i,k in enumerate(keys)]),dict(n=528))
        return path
    return watch,pool,seed,pages,seen

def test_only_loss_of_last_cached_copy_invalidates(tmp_path):
    watch,pool,seed,pages,seen=setup_watch(tmp_path)
    a=seed("a",[1,2])
    b=seed("b",[1,3])
    c=seed("c",[4,5])
    pool._emit_block_removed_events([1,7])
    assert a.exists() and b.exists() and c.exists()
    del pages[1]
    pool._emit_block_removed_events(hashes=[7,1,1])
    assert not a.exists() and not b.exists() and c.exists()
    assert set(watch.hints)=={"c"} and set(watch.index)=={4,5}
    assert seen==[1,7,7,1,1]
    assert not pool.reset_prefix_cache(False) and c.exists()
    assert pool.reset_prefix_cache(True) and not c.exists() and not watch.hints and not watch.index

def test_gc_and_memory_bound(tmp_path):
    watch,pool,seed,pages,_=setup_watch(tmp_path,2)
    a=seed("a",[1,2])
    b=seed("b",[1,2])
    b.unlink()
    c=seed("c",[3,4])
    assert a.exists() and c.exists() and set(watch.index)=={1,2,3,4}
    d=seed("d",[5,6])
    assert not a.exists() and set(watch.index)=={3,4,5,6}
    del pages[5]
    d.unlink()
    pool._emit_block_removed_events([5])
    assert set(watch.index)=={3,4} and c.exists()

def test_publish_rollback_and_owned_marker(tmp_path):
    watch,pool,seed,_,_=setup_watch(tmp_path)
    f=tmp_path/"pkeep-name"
    f.write_text("prior")
    with pytest.raises(FileExistsError):seed("name",[1,2])
    assert not watch.index and not watch.hints and f.read_text()=="prior"
    with pytest.raises(ValueError):watch.register("other",f,(0,528,[(3,9,528)]))
    marker=seed("own",[5,6])
    with pytest.raises(ValueError):seed("own",[7,8])
    assert json.loads(marker.read_bytes())==dict(n=528) and set(watch.index)=={5,6}
    assert pool.reset_prefix_cache(True) and f.read_text()=="prior"
