from collections import defaultdict
from math import prod

def describe(config,views):
    layer={}
    buf=next(iter(views.values()))
    storage=buf.untyped_storage()
    groups=config.kv_cache_groups
    size=config.num_blocks
    blocks=[]
    for gid,g in enumerate(groups):
        blocks.append(g.kv_cache_spec.block_size)
        for name in g.layer_names:
            grouped=g.kv_cache_spec
            spec=getattr(grouped,"kv_cache_specs",{}).get(name,grouped)
            v=views[name]
            e=v.element_size()
            if v.untyped_storage().data_ptr()!=storage.data_ptr() or v.ndim!=4 or v.shape[0]!=size:
                raise ValueError((name,v.shape,size))
            if not v.stride(-1)==1:raise ValueError("strided channel")
            if name.endswith(".linear_attn"):kind="gdn"
            elif name.endswith(".ple"):kind="ple"
            elif name.endswith(".indexer.raw_key_cache"):kind="raw"
            elif name.endswith(".indexer.compressed_key_cache"):kind="index"
            elif name.endswith(".self_attn.attn"):kind="kv"
            else:raise ValueError(("unknown layer",name))
            item=dict(kind=kind,group=gid,offset=v.data_ptr()-storage.data_ptr(),
                stride=v.stride(0)*e,head=v.stride(1)*e,row=v.stride(2)*e,
                count=v.shape[2],heads=v.shape[1],width=v.shape[3]*e,dtype=str(v.dtype))
            if kind in ("gdn","ple"):
                item["shapes"]=[list(t) for t in spec.shapes]
                item["sizes"]=[d.itemsize for d in spec.dtypes]
            layer[name]=item
    counts=tuple(sum(v["kind"]==kind for v in layer.values()) for kind in ("gdn","ple","kv","index","raw"))
    expected={4:(30,1,10,10,10),8:(30,1,11,11,11)}
    if counts!=expected.get(min(blocks)):
        raise ValueError(("bad layer count",counts,blocks))
    return dict(layer=layer,block=max(blocks),blocks=blocks,n=size,capacity=storage.nbytes()),storage

def maps(layout,groups):
    if len(groups)!=len(layout["blocks"]):raise ValueError("wrong group count")
    return [tuple(b for b in xs if b!=0) for xs in groups]

def compile_plan(p,d,src,dst,n,external,whole=False,checkpoint=None):
    pblock,dblock=p["block"],d["block"]
    if not (pblock==528 and dblock%pblock==0 and 0<external<=n and (n-external)%dblock==0
            and (n%dblock==0 or (whole and min(p["blocks"])==min(d["blocks"]) and min(p["blocks"]) in (4,8))) and p["layer"].keys()==d["layer"].keys()):
        raise ValueError((pblock,dblock,n,external))
    by_src=maps(p,src)
    by_dst=maps(d,dst)
    ratio=dblock//pblock
    segments=defaultdict(list)
    placed=0
    def span(layout,desc,bid):
        if not 0<bid<layout["n"]:raise ValueError(("bad physical ID",bid,layout["n"]))
        offset=desc["offset"]+bid*desc["stride"]
        if offset<0:return -1
        return offset
    def add(rank,start,end,width,rows=1,ss=None,ds=None):
        nonlocal placed
        ss=ss or width
        ds=ds or width
        if not (width>0 and rows>0 and ss>=width and ds>=width
            and 0<=start and start+ss*(rows-1)+width<=p["capacity"]
            and 0<=end and end+ds*(rows-1)+width<=d["capacity"]
            and all(v%4==0 for v in (start,end,width,ss,ds))):
            raise ValueError(("out of bounds",rank,start,end,width,rows,ss,ds))
        placed+=width*rows
        segments[(width,rows,ss,ds)].append((rank,start,end))
    for name,a in p["layer"].items():
        b=d["layer"][name]
        kind=a["kind"]
        if kind!=b["kind"] or a["dtype"]!=b["dtype"]:raise ValueError((name,a,b))
        source=by_src[a["group"]]
        target=by_dst[b["group"]]
        if kind in ("kv","index"):
            if len(source)!=(n+pblock-1)//pblock or len(target)!=(external+dblock-1)//dblock:
                raise ValueError((name,len(source),len(target),n,external,pblock,dblock))
            if not (a["width"]==b["width"] and a["count"]*ratio==b["count"] and a["heads"]==1 and
                    b["heads"]==(2 if kind=="kv" else 1)):raise ValueError((name,a,b))
            if a["row"]!=a["width"] or b["row"]!=b["width"]*b["heads"] or b["heads"]==2 and b["head"]!=b["width"]:
                raise ValueError(("BLNHC required",name,a,b))
            factor=4 if kind=="index" else 1
            if a["count"]*factor!=pblock:raise ValueError(("invalid page geometry",name))
            suffix=source[(n-external)//pblock:]
            for j,sid in enumerate(suffix):
                left=span(p,a,sid)
                right=span(d,b,target[j//ratio])+(j%ratio)*a["count"]*b["row"]
                rows=min(pblock,external-j*pblock)//factor
                if kind=="index":
                    if rows==a["count"]:add(0,left,right,rows*a["width"])
                    elif rows:add(0,left,right,a["width"],rows)
                else:
                    for head in (0,1):
                        add(head*2,left,right+head*b["head"],a["width"],rows,a["row"],b["row"])
            continue
        if not source or not target:raise ValueError((kind,len(source),len(target)))
        linked=[(source[-1],target[-1])]
        if len(target)>1:
            if (not whole or kind not in ("gdn","ple") or len(target)!=2 or not checkpoint
                or not 0<checkpoint["n"]<n or checkpoint["n"]!=n//dblock*dblock or checkpoint["n"]<n-external
                or not 0<=a["group"]<4 or len(checkpoint["states"])!=4 or target[0]==target[1]
                or checkpoint["states"][a["group"]]==source[-1]):
                raise ValueError(("invalid state extension",kind,len(target)))
            linked.append((checkpoint["states"][a["group"]],target[0]))
        left=span(p,a,source[-1])
        right=span(d,b,target[-1])
        if kind=="raw":
            if a["width"]!=b["width"] or a["count"]!=b["count"] or a["heads"]!=b["heads"] or a["heads"]!=1:
                raise ValueError((name,a,b))
            add(0,left,right,a["width"],a["count"],a["row"],b["row"])
        elif kind=="ple":
            if a["shapes"]!=b["shapes"] or a["sizes"]!=b["sizes"]:raise ValueError((name,a,b))
            for p_id,d_id in linked:
                add(0,span(p,a,p_id),span(d,b,d_id),sum(prod(sh)*w for sh,w in zip(a["shapes"],a["sizes"])))
        else:
            height={4:3,8:4}.get(min(p["blocks"]))
            if (height is None or min(d["blocks"])!=min(p["blocks"]) or
                a["shapes"]!=[[height,2048],[8,128,128]] or b["shapes"]!=[[height,8192],[32,128,128]] or
                a["sizes"]!=b["sizes"] or len(a["sizes"])!=2):
                raise ValueError(("unsupported GDN state",a,b))
            w,s=a["sizes"]
            ssm=8*128*128*s
            for p_id,d_id in linked:
                left=span(p,a,p_id)
                right=span(d,b,d_id)
                for rank in range(4):
                    for pos,size in ((0,512),(512,512),(1024,1024)):
                        add(rank,left+pos*w,right+(4*pos+rank*size)*w,size*w,height,2048*w,8192*w)
                    add(rank,left+height*2048*w,right+height*8192*w+rank*ssm,ssm)
    return segments,placed
