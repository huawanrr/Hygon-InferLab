import hashlib
import os
import sys
import importlib.abc
import importlib.machinery

class FixedDraftLoader(importlib.machinery.SourceFileLoader):
    def get_code(self,fullname):
        source=self.get_data(self.path).decode("utf8")
        if hashlib.sha256(source.encode()).hexdigest()!="37c50c5b7ec5e2c1bb6aa8d570482057b3ecca164a16613b1e94778c667f458f":
            raise ImportError("unsupported cudagraph_utils.py revision")
        before="and speculative_config.uses_dynamic_speculative_decoding()"
        if source.count(before)!=1:
            raise ImportError("unknown dynamic speculative decoding implementation")
        source=source.replace(before,before+"\n            and self.decode_query_len > self.vllm_config.num_speculative_tokens")
        if os.getenv("BW_VERIFY_LIMIT") and os.getenv("BW_PEER_PLE")=="1":
            base="decode_query_lens = [self.decode_query_len]"
            if source.count(base)!=1:raise ImportError("unexpected query graph setup")
            source=source.replace(base,"decode_query_lens = [1, 2] if self.decode_query_len == 2 and self.vllm_config.num_speculative_tokens == 1 else [self.decode_query_len]")
            print("BW_DRAFT_GRAPH_LENS",1,2,flush=True)
        print("BW_MTP_FIXED_DRAFT",flush=True)
        return compile(source,self.path,"exec")

class FixedDraftFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname!="vllm.v1.worker.gpu.cudagraph_utils":
            return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or not spec.origin.endswith("cudagraph_utils.py"):
            raise ImportError(fullname)
        spec.loader=FixedDraftLoader(fullname,spec.origin)
        return spec

if os.environ.get("BW_FIXED_DRAFT")=="1" or (os.getenv("BW_VERIFY_LIMIT") and os.getenv("BW_PEER_PLE")=="1"):
    sys.meta_path.insert(0,FixedDraftFinder())

class HostLoader(importlib.machinery.SourceFileLoader):
    def exec_module(self,module):
        if hashlib.sha256(self.get_data(self.path)).hexdigest()!="4266838d1b39a86c06e63654e80a256dc8515ad4aa99b648d875323b4d7119e0":
            raise ImportError("unexpected vendor PLE module")
        super().exec_module(module)
        if os.environ.get("BW_PEER_PLE")=="1":
            from vllm_patches.shard_ple import install
        else:
            from host_ple import install
        install(module)

class HostFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname!="vllm.models.qwen4_exp.common.ple":return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if not spec or not spec.origin.endswith("ple.py"):raise ImportError(fullname)
        spec.loader=HostLoader(fullname,spec.origin)
        return spec

if os.environ.get("BW_HOST_PLE")=="1" or os.environ.get("BW_PEER_PLE")=="1":
    sys.meta_path.insert(0,HostFinder())

class ExperimentLoader(importlib.machinery.SourceFileLoader):
    def get_code(self,fullname):
        if not fullname.endswith(".fused_moe.routed_experts"):
            return super().get_code(fullname)
        from vllm_patches.replicas import inject
        raw=self.get_data(self.path)
        if hashlib.sha256(raw).hexdigest()!=experiments[fullname]:raise ImportError(fullname)
        return compile(inject(raw.decode("utf8")),self.path,"exec")

    def exec_module(self,module):
        name=module.__name__
        if hashlib.sha256(self.get_data(self.path)).hexdigest()!=experiments[name]:
            raise ImportError("Unverified experiment revision "+name)
        super().exec_module(module)
        if name.endswith(".eplb.eplb_state"):
            from vllm_patches.expert_map import install
            install(module)
        elif name.endswith(".device_communicators.all2all"):
            from vllm_patches.ep_accum import install
            install(module)
        elif name.endswith(".gpu.model_runner"):
            if os.getenv("BW_FIRST_GRAPH")=="1":
                from vllm_patches.first_graph import install
                install(module)
            if os.getenv("BW_VERIFY_LIMIT"):
                from vllm_patches.draft_gate import install
                install(module)
        elif name.endswith(".experts.triton_moe"):
            from vllm_patches.ep_dispatch import install
            install(module)
        elif name.endswith(".platforms.interface"):
            from vllm_patches.pages import install
            install(module)
        elif name.endswith(".input_processor"):
            from vllm_patches.first_input import install
            install(module.InputProcessor)
        elif name.endswith(".amd.indexer_qsa"):
            from vllm_patches.qsa_window import install
            install(module)
        elif name.endswith(".ops.qsa"):
            from vllm_patches.qsa_order import install
            install(module,os.environ["BW_TOPK"])
            if os.getenv("BW_QSA_TILE"):
                from vllm_patches.qsa_tile import install as tile
                tile(module)
            if os.getenv("BW_QSA_FIXED"):
                from vllm_patches.qsa_fixed import install as fixed
                fixed(module)
        elif name.endswith(".sequence_parallelism"):
            original=module.SequenceParallelismPass.__call__
            def checked(layer,graph):
                ret=original(layer,graph)
                counts={name:sum(name in str(x.target) for x in graph.nodes) for name in ("reduce_scatter","all_gather","all_reduce")}
                print("BW_SP_PASS",layer.matched_count,counts,flush=True)
                return ret
            module.SequenceParallelismPass.__call__=checked
        print("BW_EXPERIMENT",name,flush=True)

class ExperimentFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname not in experiments:return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if not spec or not spec.origin.endswith(".py"):raise ImportError(fullname)
        spec.loader=ExperimentLoader(fullname,spec.origin)
        return spec

experiments={}
if os.getenv("BW_EPLB")=="1" and os.getenv("BW_PEER_PLE")=="1":
    experiments["vllm.model_executor.layers.fused_moe.routed_experts"]="c3e9b62366695d86f242ac42914037c528c932f31733a14ac89847eab4b533a6"
ep_target=(os.getenv("BW_PEER_PLE") or ("1" if os.getenv("BW_EPLB")=="1" else "0"))=="1"
if os.getenv("BW_EP_ACCUM","") not in ("","bf16","fp32"):raise ValueError("invalid BW_EP_ACCUM")
if os.getenv("BW_EPLB")=="1" and (os.getenv("BW_EP_LOG")=="1" or os.getenv("BW_EP_PLAN")) and ep_target:
    experiments["vllm.distributed.eplb.eplb_state"]="74a18b7c7261912bfd4b2a5017e13beabf475efc2603d086bcebc7052744656b"
if os.getenv("BW_EP_ACCUM")=="fp32" and ep_target:
    experiments["vllm.distributed.device_communicators.all2all"]="9a8850b36a84cc7634bccabe8190dcff686ab2a32fa8d10a1dfd130e05a2882b"
if os.getenv("BW_FIRST_GRAPH")=="1" and os.getenv("BW_PEER_PLE")=="1":
    profile=os.getenv("BW_HET_PROFILE")
    if profile not in ("core","balance") or os.getenv("BW_FIRST")!="1" or os.getenv("BW_VERIFY_LIMIT"):
        raise ValueError("inconsistent speculative graph profile")
if (os.getenv("BW_VERIFY_LIMIT") or os.getenv("BW_FIRST_GRAPH")=="1") and os.getenv("BW_PEER_PLE")=="1":
    experiments["vllm.v1.worker.gpu.model_runner"]="5d6aa0b3dd567b0a3e5d6a32723ffeac5f331ee37b4e35804a7e011120212f48"
if os.getenv("BW_EP_PLAN") and ep_target:
    experiments["vllm.model_executor.layers.fused_moe.experts.triton_moe"]="806fbccfe30f5fbd578acf773add99bdf022b12d617958bd6281aef6de369701"
if os.getenv("BW_PAGE"):
    experiments["vllm.platforms.interface"]="377522c3d6e9c71a69fe74db5137ccc1dbd254f4c486d4342544af06b998b45a"
if os.getenv("BW_FIRST")=="1":
    experiments["vllm.v1.engine.input_processor"]="91dde56a548c09613ee9aaef8c43631481d12dc1bd439fddc12c6569f5e2e799"
if os.getenv("BW_WINDOW")=="1":
    experiments["vllm.models.qwen4_exp.amd.indexer_qsa"]="3429bec22e9d1045b3651fd28757384f527efcd071b4f7e35c95476996ef671e"
if os.getenv("BW_TOPK"):
    experiments["vllm.models.qwen4_exp.amd.ops.qsa"]="5c4537de679cf0ece14f71e8e1eabf474a4a1ea839e979897ad620de453be39b"
if os.getenv("BW_SP")=="1":
    experiments["vllm.compilation.passes.fusion.sequence_parallelism"]="3af7e420dcb35fff0bae0f8f599d0f1bda34445ebe194059892a434b2976d654"
if experiments:sys.meta_path.insert(0,ExperimentFinder())
