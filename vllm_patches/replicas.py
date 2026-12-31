def expand(layer,rows,layout,shard):
    cfg=layer.moe_config
    logical=cfg.num_logical_experts
    physical=cfg.num_experts
    if logical==physical:return rows
    if (logical,physical,cfg.ep_size,cfg.num_local_experts)!=(256,260,4,65) or layer.expert_map_manager.num_fused_shared_experts:
        raise ValueError("unsupported fused EPLB layout")
    if len(rows)!=logical or shard not in ("w1","w2","w3"):
        raise ValueError("unexpected fused checkpoint")
    initial=tuple(layout(logical,physical-logical))
    if len(initial)!=physical or initial[:logical]!=tuple(range(logical)) or not all(0<=k<logical for k in initial[logical:]):
        raise ValueError("unknown EPLB initialization")
    return rows+tuple(rows[k] for k in initial[logical:])

def confirm(layer,expert,shard,success):
    if expert<layer.moe_config.num_logical_experts:return
    slot=layer._map_global_expert_id_to_local_expert_id(expert)
    if (slot>=0)!=bool(success):raise ValueError("EPLB replica placement")
    if success:print("BW_REPLICA",layer.layer_name,shard,expert,slot,flush=True)

def inject(source):
    first="                loaded_experts = experts_shard.unbind()"
    second="                    if success:\n                        logger.debug("
    if source.count(first)!=1 or source.count(second)!=1:raise ImportError("unsupported fused loader")
    source=source.replace(first,first+"""
                if is_fused:
                    from vllm_patches.replicas import expand, confirm
                    loaded_experts = expand(self, loaded_experts, EplbState.build_initial_global_physical_to_logical_map, shard_id)""")
    return source.replace(second,"""                    if is_fused:
                        confirm(self, expert_id, shard_id, success)
"""+second)
