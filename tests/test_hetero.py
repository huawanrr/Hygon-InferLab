import pytest
from vllm_patches.hetero_layout import compile_plan

def fake(d):
    width=1056 if d else 528
    stride=3*1024**2
    names={}
    for g,kind in enumerate(("gdn","ple","index","raw","kv")):
        n=2 if d and kind=="kv" else 1
        chan={"kv":1024,"index":256,"raw":280}.get(kind,1)
        layer=dict(offset=0,group=g,kind=kind,dtype="test",heads=n,stride=stride,head=chan,width=chan,
                count={"kv":width,"index":width//4,"raw":4}.get(kind,1),row=n*chan)
        if kind=="gdn":layer.update(shapes=[[3,8192],[32,128,128]] if d else [[3,2048],[8,128,128]],sizes=[2,4])
        if kind=="ple":layer.update(shapes=[[9,8192]],sizes=[2])
        names[kind]=layer
    return dict(n=50,block=width,layer=names,blocks=[width,width,width,4,width],capacity=stride*50)

def plan(s=0,x=1056):
    p,d=fake(False),fake(True)
    return compile_plan(p,d,[[0,0,2,3],[0,4],[5,6,7,8],[9],[10,11,12,13]],[[1],[2],[3],[4],[5+s]],2112,x)

def test_shard_and_suffix():
    segments,size=plan()
    b=3*1024**2
    assert size==49152+32*128*128*4+9*8192*2+264*256+1120+1056*2048
    assert segments[1024,528,1024,2048]==[(0,12*b,5*b),(2,12*b,5*b+1024),
                                        (0,13*b,5*b+528*2048),(2,13*b,5*b+528*2048+1024)]
    assert segments[33792,1,33792,33792]==[(0,7*b,3*b),(0,8*b,3*b+33792)]
    assert segments[1024,3,4096,16384][-1]==(3,3*b+1024,b+4096+3072)
    assert segments[2048,3,4096,16384][-1]==(3,3*b+2048,b+8192+6144)
    assert segments[524288,1,524288,524288][-1]==(3,3*b+12288,b+49152+3*524288)
    ranges=[]
    for (w,n,ss,ds),items in segments.items():
        for _,_,target in items:
            ranges.extend((target+ds*j,target+ds*j+w) for j in range(n))
    ranges.sort()
    assert all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:]))

@pytest.mark.parametrize("s,x",[(45,1056),(-5,1056),(0,528),(0,2112),(0,0)])
def test_bad_plan(s,x):
    with pytest.raises(ValueError):plan(s,x)

def test_draft_layout():
    p,d=fake(False),fake(True)
    for config in (p,d):
        config["layer"]["gdn"]["shapes"][0][0]=4
        config["layer"]["raw"]["count"]=8
        config["blocks"][3]=8
    s=[[0,0,2,3],[0,4],[5,6,7,8],[9],[10,11,12,13]]
    t=[[1],[2],[3],[4],[5]]
    ops,size=compile_plan(p,d,s,t,2112,1056)
    b=3*1024**2
    assert size==65536+32*128*128*4+9*8192*2+264*256+2240+1056*2048
    assert ops[524288,1,524288,524288][-1]==(3,3*b+16384,b+65536+3*524288)
    d["blocks"][3]=4
    with pytest.raises(ValueError):compile_plan(p,d,s,t,2112,1056)


@pytest.mark.parametrize("n",[1,2,3,4,5,35,527,528,529,1052,1055,1056,1057,1583,1584,1585,2111,2112,2113,5639,63999])
@pytest.mark.parametrize("spec",[False,True])
def test_complete_prompt_transfer(n,spec):
    p,d=fake(False),fake(True)
    for v in (p,d):
        if spec:
            v["layer"]["gdn"]["shapes"][0][0]=4
            v["layer"]["raw"]["count"]=8
            v["blocks"][3]=8
        v["n"]=512
        v["capacity"]=512*3*1024**2
    src_count=(n+527)//528
    src=[[1],[2],list(range(3,3+src_count)),[4],list(range(151,151+src_count))]
    for hit in sorted({0,((n-1)//1056)*1056}):
        amount=n-hit
        count=(amount+1055)//1056
        dst=[[1],[2],list(range(3,3+count)),[4],list(range(151,151+count))]
        segments,total=compile_plan(p,d,src,dst,n,amount,whole=True)
        assert total==(65536 if spec else 49152)+32*128*128*4+9*8192*2+(2240 if spec else 1120)+amount*2048+(amount//4)*256
        pairs=sorted((r,s,t,h) for (w,h,ss,ds),parts in segments.items() if w==1024 and ds==2048 for r,s,t in parts)
        b=3*1024**2
        expected=sorted((head*2,(151+hit//528+j)*b,(151+j//2)*b+(j%2)*528*2048+head*1024,min(528,amount-j*528))
            for j in range((amount+527)//528) for head in (0,1))
        assert pairs==expected
        if n%1056:
            with pytest.raises(ValueError):compile_plan(p,d,src,dst,n,amount)
        if amount>1:
            with pytest.raises(ValueError):compile_plan(p,d,src,dst,n,amount-1,whole=True)


def test_extra_transfer():
    p,d=fake(False),fake(True)
    src=[[0,0,3],[4],[5,6,7],[8],[9,10,11]]
    dst=[[2,1],[4,3],[5,6],[7],[8,9]]
    checkpoint=dict(n=1056,states=[20,21,22,23])
    ops,size=compile_plan(p,d,src,dst,1400,1400,True,checkpoint)
    b=3*1024**2
    assert size==2*(49152+32*128*128*4+9*8192*2)+1120+1400*2048+350*256
    assert ops[524288,1,524288,524288][-1]==(3,20*b+12288,2*b+49152+3*524288)
    assert ops[147456,1,147456,147456][-1]==(0,21*b,4*b)
    with pytest.raises(ValueError):compile_plan(p,d,src,dst,1400,1400,True)
    with pytest.raises(ValueError):compile_plan(p,d,src,dst,1400,1400,True,dict(checkpoint,n=1055))
    with pytest.raises(ValueError):compile_plan(p,d,src,dst,1400,1400,True,dict(checkpoint,states=[3,21,22,23]))
