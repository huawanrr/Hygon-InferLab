import asyncio
import json
from concurrent.futures import Future
from types import SimpleNamespace as S
import pytest
from aiohttp import web,ClientConnectionError
from control_plane.online import Conversation,DecodeLatency,SnapshotLedger
from scripts.deploy.probe_wait import feedback
from vllm_patches.publication import publish
from vllm_patches.load_failure import failed_requests,blocks_used
from vllm_patches.archive_lane import modes
from vllm_patches.bridge_async import Ticket
from vllm_patches.keep import ActiveSet,joint
from vllm_patches.tier import WorkerArchive

def test_conversation():
    base=[dict(role="user",content="x"*1024)]
    ctx=dict(cache_salt="a",tools=[dict(name="read")])
    prior=Conversation(dict(messages=base,**ctx)).signature()
    calls=[dict(role="assistant",content=None,tool_calls=[dict(id="x",function=dict(name="read",arguments="{}"))])]
    history=base+calls
    assert Conversation(dict(messages=history,**ctx)).follows(prior)
    assert Conversation(dict(messages=[dict(role="user",content="x"*800+"?")],**ctx)).follows(prior)
    assert not Conversation(dict(messages=[dict(role="user",content="x"*800+"?")]+calls,**ctx)).follows(prior)
    assert not Conversation(dict(messages=history,cache_salt="b")).follows(prior)
    sig=Conversation(dict(messages=history,**ctx)).signature()
    tail=[dict(role="tool",content="done",tool_call_id="x")]
    assert Conversation(dict(messages=history+tail,**ctx)).follows(sig)
    history[1]["tool_calls"][0]["id"]="y"
    assert not Conversation(dict(messages=history+tail,**ctx)).follows(sig)

def test_decay():
    elapsed=[0.]
    t=DecodeLatency(lambda:elapsed[0])
    t.set(.08)
    elapsed[0]=.5
    assert t.get()==.08
    elapsed[0]=11
    assert t.get()==.02
    t.add(.04)
    assert t.get()==pytest.approx(.023)

def test_atomic(tmp_path):
    p=tmp_path/"offer"
    publish(p,{"n":45})
    with pytest.raises(FileExistsError):publish(p,{"n":22})
    assert json.loads(p.read_text())=={"n":45}
    assert list(tmp_path.iterdir())==[p]

def test_wait(tmp_path):
    async def exercise():
        prior=asyncio.get_running_loop()
        def ready(value):
            r=prior.create_future()
            r.set_result(value)
            return r
        never=prior.create_future()
        dest=str(tmp_path/"a")
        with pytest.raises(web.HTTPGatewayTimeout):
            await feedback(ready(S(status=200)),never,dest,.01,.4)
        assert await feedback(ready(S(status=503)),never,dest) is None
        p=prior.create_future()
        p.set_exception(ClientConnectionError())
        with pytest.raises(web.HTTPBadGateway):await feedback(p,never,dest)
        with pytest.raises(web.HTTPBadGateway):await feedback(never,ready(b"[1,2,1]"),dest)
        publish(tmp_path/"a.notice",[0,529,528])
        assert await feedback(never,never,dest)==[0,529,528]
    asyncio.run(asyncio.wait_for(exercise(),1.5))

def test_advance():
    m=SnapshotLedger(0)
    m.publish("hello",1056)
    assert m.can_prefetch("hello")
    m.begin("hello",1056)
    assert not m.retire("hello")
    with pytest.raises(ValueError):m.begin("hello",1056)
    with pytest.raises(ValueError):m.forget("hello")
    m.end("hello")
    assert m.retire("hello")
    m.forget("hello")
    assert not m.index.blocks and not m.index.sessions and not m.index.block_to_sessions

def test_failed():
    records={"x":blocks_used([[0,1],[3],[8],[7],[12],[15,18]]),"y":blocks_used([[4],[77,33]])}
    assert failed_requests(records,{1,3,12,15})=={"x"}
    with pytest.raises(ValueError):failed_requests(records,{0})

def test_ticket():
    f=Future()
    done=[]
    t=Ticket(f)
    assert not t.query()
    f.set_result((S(query=lambda:True),lambda:done.append(1)))
    assert t.query()
    t.finish()
    assert done==[1]

def test_modes(monkeypatch):
    action=("save",1,2,3,[],None,False)
    monkeypatch.delenv("BW_STORE_ASYNC",raising=False)
    monkeypatch.delenv("BW_STORE_VERIFY",raising=False)
    assert modes(action)==(False,True)
    monkeypatch.setenv("BW_STORE_ASYNC","1")
    monkeypatch.setenv("BW_STORE_VERIFY","0")
    assert modes(action)==(True,False)
    assert modes((*action,"sync-check"))==(False,True)
    assert modes((*action,"async-check"))==(True,True)

def test_release_only_on_copy():
    sent=[]
    done=set()
    a=S(waiting={"x":("save",)},lane=S(post=lambda *args:sent.append(args),poll=lambda:set(done)),completed=set())
    assert WorkerArchive.finish(a,{"x","y"})=={"y"}
    assert sent==[("x",("save",))]
    done.add("x")
    assert WorkerArchive.finish(a,None)=={"x"}

def test_victim():
    blocks=[S(block_id=i,block_hash=bytes([i]),block_hash_num_tokens=100,is_null=False,ref_cnt=0) for i in range(8)]
    blocks[1].ref_cnt=1
    blocks[2].is_null=True
    q=S(num_free_blocks=8,fake_free_list_tail=object(),fake_free_list_head=S(next_free_block=blocks[0]))
    for i,b in enumerate(blocks):b.next_free_block=blocks[i+1] if i<7 else q.fake_free_list_tail
    order=list(range(8))
    q.remove=lambda b:order.remove(b.block_id)
    q.prepend_n=lambda bs:order.__setitem__(slice(0,0),[b.block_id for b in bs])
    q.append_n=lambda bs:order.extend(b.block_id for b in bs)
    pool=S(get_new_blocks=None,blocks=blocks,free_block_queue=q,cached_block_hash_to_block=S(contain=lambda h,i:i!=4),
        cached_block_hashes_by_block={3:{"alias"}})
    keep=ActiveSet(pool,100,"D")
    keep.live[(0,bytes([0]),100)]=1
    keep.priority(1)
    assert order==[5,1,2,3,4,6,7,0]
    assert keep.stats["ordinary_lru"]==1

@pytest.mark.parametrize("ring",[True,False])
def test_raw_slot(ring):
    def lookup(h,groups):
        if 4 in groups and not ring:return None
        return [S(block_id=g,block_hash=h+g.to_bytes(4,"big"),block_hash_num_tokens=1056,is_null=False) for g in groups]
    b=S(hash_block_size=1056,cached_block_hash_to_block=S(contain=lambda h,i:True),get_cached_block=lookup)
    r=S(num_computed_tokens=1056,num_prompt_tokens=1100,block_hashes=[b"hash"])
    n,slots=joint(b,r,1056,(5,(0,1,2,3),(4,)))
    assert n==1056 and len(slots)==5+int(ring)
    assert any(k[0]==4 for k in slots)==ring
