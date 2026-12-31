import os

VALID=(64,96,128,160,192,256,320,384)

def validate_layout(cfg,physical):
    state=[]
    chain=[]
    ring=[]
    layers=[]
    for i,g in enumerate(cfg.kv_cache_groups):
        bs=g.kv_cache_spec.block_size
        names=list(g.layer_names)
        if not names:raise ValueError(("empty packed group",i))
        layers.extend(names)
        if bs==physical and all(n.endswith((".linear_attn",".ple")) for n in names):
            state.append(i)
        elif bs==physical and all(n.endswith((".self_attn.attn",".indexer.compressed_key_cache")) for n in names):
            chain.append(i)
        elif bs in (4,8) and all(n.endswith(".indexer.raw_key_cache") for n in names):
            ring.append(i)
        else:raise ValueError(("unsupported packed group",i,bs,names[:2]))
    kinds={k:sum(x.endswith(k) for x in layers) for k in (".linear_attn",".ple",".self_attn.attn",".indexer.compressed_key_cache",".indexer.raw_key_cache")}
    ring_size=cfg.kv_cache_groups[ring[0]].kv_cache_spec.block_size if len(ring)==1 else 0
    attention={4:10,8:11}.get(ring_size)
    if (not attention or len(set(layers))!=len(layers) or list(kinds.values())!=[30,1]+[attention]*3 or len(chain)!=1):
        raise ValueError(("unsupported packed model",kinds,state,chain,ring))
    return chain[0],tuple(state)

def retain_layout(cfg,physical):
    chain,state=validate_layout(cfg,physical)
    raw=tuple(i for i,g in enumerate(cfg.kv_cache_groups) if g.kv_cache_spec.block_size in (4,8))
    if len(raw)!=1 or raw[0] in state or raw[0]==chain:raise ValueError("QSA raw layout")
    return chain,state,raw

def install(module):
    cls=module.Platform
    original=cls._align_hybrid_block_size.__func__
    page=int(os.environ["BW_PAGE"])
    if page not in VALID:raise ValueError("unsupported experimental page")
    @classmethod
    def apply(platform,cfg,backend_cls):
        conf=cfg.cache_config
        tp=cfg.parallel_config.tensor_parallel_size
        if (cfg.model_config.architecture!="Qwen4ExpForConditionalGeneration" or tp not in (1,4)
            or conf.cache_dtype!="auto" or str(cfg.model_config.dtype)!="torch.bfloat16" or conf.mamba_cache_mode!="align"
            or conf.kv_cache_layout not in (None,"BLNHC") or getattr(cfg,"num_speculative_tokens",0)):
            raise ValueError(("unsupported page configuration",tp,conf.cache_dtype,conf.kv_cache_layout))
        expected,padding={4:(528,540672),1:(1056,2162688)}[tp]
        if conf.block_size==page and conf.mamba_block_size==page and conf.mamba_page_size_padded==padding:return
        original(platform,cfg,backend_cls)
        if conf.block_size!=expected or conf.mamba_block_size!=expected or conf.mamba_page_size_padded!=padding:
            raise ValueError(("unrecognized physical layout",conf.block_size,conf.mamba_block_size,conf.mamba_page_size_padded))
        conf.block_size=page
        conf.mamba_block_size=page
        print("BW_PACKED_PAGE",tp,expected,page,padding,flush=True)
    cls._align_hybrid_block_size=apply
