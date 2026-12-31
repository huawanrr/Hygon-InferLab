def geometry(layout):
    chain,states,ring=layout
    if chain!=5 or tuple(states)!=(0,1,2,3) or tuple(ring)!=(4,):
        raise ValueError(("unexpected speculative layout",layout))

def positive(ids):
    if any(type(x) is not int or x<=0 for x in ids) or len(set(ids))!=len(ids):
        raise ValueError("invalid speculative page list")

def recognized(c):
    marked=[list(g.group_ids) for g in c.attention_groups if g.use_eagle]
    if marked==[[5]]:return True
    flat=sorted(i for g in marked for i in g)
    return (getattr(c,"eagle_group_ids",None)==set(range(6)) and [5] in marked
        and all(g.use_eagle for g in c.attention_groups)
        and flat in ([0,1,2,3,5],[0,1,2,3,4,5]))

class Coverage:
    def __init__(self,page):
        self.page=page
        self.epochs={}

    def record(self,request,blocks,size):
        chain=blocks.blocks[5]
        k=size//self.page
        if len(chain)<k or len(request.block_hashes)<k or len(request.prompt_token_ids)<=k*self.page:return 0
        valid=0
        for i,b in enumerate(chain[:k]):
            h=request.block_hashes[i]+(5).to_bytes(4,"big")
            if (b.is_null or b.block_id<=0 or b.ref_cnt<=0 or b.block_hash!=h
                or b.block_hash_num_tokens!=(i+1)*self.page):break
            token=request.prompt_token_ids[(i+1)*self.page]
            self.epochs[b.block_id]=(b.block_hash,token)
            valid+=1
        return valid

    def contains(self,request,blocks,local):
        k=local//self.page
        if (local<=0 or local%self.page or len(blocks.blocks[5])<k or len(request.block_hashes)<k
                or len(request.prompt_token_ids)<=local):return False
        for i,b in enumerate(blocks.blocks[5][:k]):
            n=(i+1)*self.page
            epoch,token=self.epochs.get(b.block_id,(None,None))
            if (b.is_null or epoch is None or epoch is not b.block_hash or b.block_hash_num_tokens!=n
                    or epoch!=request.block_hashes[i]+(5).to_bytes(4,"big") or request.prompt_token_ids[n]!=token):return False
        return True

    def resident(self,manager,request,result):
        from copy import copy
        p=request.kv_transfer_params or {}
        if p.get("bw_whole"):
            if result[1] or p.get("bw_cut")!=p.get("bw_size") or not p.get("bw_cut"):return result
            from .tail_reuse import eligible
            if not eligible(request,self.page) or not manager.prefix_cache_lookup_enabled(request):return result
            c=manager.coordinator
            if c.full_attention_group_id!=5 or manager.block_pool.hash_block_size!=self.page:return result
            if not recognized(c):return result
            rows,hits=c.find_longest_cache_hit_per_group(request.block_hashes,request.num_tokens-1)
            if len(hits)!=6 or len(rows)!=6:return result
            from .handoff import emit
            n=hits[5]
            chain=rows[5]
            emit("draft_groups",p.get("transfer_id"),hits=list(hits),slots=len(chain),cut=p["bw_cut"])
            if not (0<n<p["bw_cut"] and len(chain)*self.page==n):return result
            blocks=manager.create_kv_cache_blocks(([],[],[],[],[],chain))
            if not self.contains(request,blocks,n):return result
            table=manager.block_pool.cached_block_hash_to_block
            if any(b.block_id<=0 or not table.contain(b.block_hash,b.block_id) for b in chain):return result
            return blocks,n,0,True
        if not (p.get("bw_probe") and p.get("do_remote_prefill") and not p.get("bw_skip")
                and p.get("bw_tier")!="restore" and manager.prefix_cache_lookup_enabled(request)):return result
        c=copy(manager.coordinator)
        if not recognized(c):return result
        c.attention_groups=[g._replace(use_eagle=False) if g.use_eagle else g for g in c.attention_groups]
        rows,n,gap=c.find_longest_cache_hit(request.block_hashes,request.num_tokens-1)
        if n<=result[1] or n>=request.num_prompt_tokens or len(rows)!=6 or rows[4]:return result
        blocks=manager.create_kv_cache_blocks(rows)
        if not self.contains(request,blocks,n):return result
        return blocks,n,n+gap if gap else 0,False

def local_size(p):
    keys=[p[key] for key in ("bw_actual_local","bw_local") if key in p]
    if not keys:return 0
    if any(type(x) is not int or x<0 or x!=keys[0] for x in keys):return None
    return keys[0]

def prefix(request,blocks,p,count,page,pool,coverage=None):
    local=local_size(p)
    if local is None or type(count) is not int or count<0:return 0
    if local and not (coverage and coverage.contains(request,blocks,local)):return 0
    n=local+count
    if not (0<=local<=n<request.num_prompt_tokens and local%page==0 and n>0 and not p.get("bw_skip")):return 0
    if p.get("bw_whole"):
        if p.get("bw_local")!=local or p.get("bw_size")!=n or p.get("bw_cut")!=n or request.num_prompt_tokens!=n+1:return 0
    elif count:
        if not (p.get("bw_origin") and p.get("bw_restore_size")==count and local==0):return 0
    elif not (p.get("bw_probe") and p.get("bw_admitted") and local):return 0
    chain=blocks.blocks[5]
    k=local//page
    if len(chain)<(n+page-1)//page or len(request.block_hashes)<k or pool.hash_block_size!=page:return 0
    for i,b in enumerate(chain[:k]):
        h=request.block_hashes[i]+(5).to_bytes(4,"big")
        if (b.is_null or b.block_id<=0 or b.ref_cnt<=0 or b.block_hash!=h or b.block_hash_num_tokens!=(i+1)*page
            or not pool.cached_block_hash_to_block.contain(h,b.block_id)):return 0
    return n

def source(rows,n,page,layout):
    geometry(layout)
    k=(n+page-1)//page
    if n<=0 or len(rows)!=6 or any(len(r)<k for r in (*rows[:4],rows[5])):
        raise ValueError(("short speculative source",n,page,list(map(len,rows))))
    ring=[i for i in rows[4] if i]
    if len(ring)!=1:raise ValueError("missing speculative ring")
    result=[[r[k-1]] for r in rows[:4]]+[ring,list(rows[5][:k])]
    positive([i for r in result for i in r])
    return result

def destination(blocks,p,count,page,layout):
    geometry(layout)
    rows=blocks.blocks
    local=local_size(p)
    if local is None:raise ValueError("ambiguous local MTP prefix")
    n=local+count
    k=(n+page-1)//page
    if count<=0 or local<0 or local%page or len(rows)!=6 or any(len(r)<k for r in (*rows[:4],rows[5])):
        raise ValueError(("invalid speculative receive",n,page,local,list(map(len,rows))))
    selected=[]
    inserted=p.get("bw_inserted")
    if inserted and (len(inserted)!=4 or not 0<p["bw_boundary"]<n or p["bw_boundary"]%page):
        raise ValueError("invalid speculative checkpoint")
    for g,r in enumerate(rows[:4]):
        selected.append([r[k-1]])
        if inserted:
            prev=r[p["bw_boundary"]//page-1]
            if prev.block_id!=inserted[g]:raise ValueError("checkpoint block changed")
            selected[-1].insert(0,prev)
    ring=[b for b in rows[4] if not b.is_null]
    if len(ring)!=1:raise ValueError("unexpected speculative destination ring")
    selected.extend([ring,rows[5][local//page:k]])
    if any(b.is_null or b.ref_cnt!=1 or b.block_hash is not None for r in selected for b in r):
        raise ValueError("busy speculative destination")
    ids=[[b.block_id for b in r] for r in selected]
    positive([i for r in ids for i in r])
    return ids
