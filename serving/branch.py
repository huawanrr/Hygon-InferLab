import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

PLE = "models/qwen4_exp/common/ple.py"
RUNNER = "v1/worker/gpu/model_runner.py"
GRAPH = "v1/worker/gpu/cudagraph_utils.py"
SCHED = "v1/core/sched/scheduler.py"
CACHE = "v1/core/kv_cache_manager.py"
CONNECTOR = "distributed/kv_transfer/kv_connector/v1/base.py"
EXPECTED = {
    PLE: {"PLEVocabParallelEmbedding":{"weight_loader":"param loaded_weight checkpoint_start"}},
    RUNNER: {"GPUModelRunner":{"gather_batch_req_state":"scheduler_output dummy_run",
                               "prepare_inputs":"scheduler_output batch_req_state batch_desc"}},
    CACHE: {"KVCacheManager":{"get_computed_blocks_for_connector":"request","get_computed_blocks":"request",
                              "truncate_computed_blocks":"blocks num_computed_tokens"},
            "KVCacheBlocks":{"get_unhashed_block_ids_all_groups":""}},
    SCHED: {"Scheduler":{"_get_local_prefix_cache_hit":"request",
                         "_mamba_block_aligned_split":"request num_new_tokens num_new_local_computed_tokens num_external_computed_tokens"}},
    CONNECTOR: {"SupportsHMA":{"request_finished_all_groups":"request block_ids"},
                "KVConnectorBase_V1":{"on_new_request":"request","get_num_new_matched_tokens":"request num_computed_tokens",
                                      "bind_gpu_block_pool":"gpu_block_pool",
                                      "update_state_after_alloc":"request blocks num_external_tokens"}}
}

def compatible(text,expected):
    tree=ast.parse(text)
    classes={c.name:c for c in tree.body if isinstance(c,ast.ClassDef)}
    for name,functions in expected.items():
        if name not in classes:raise ValueError(f"Missing class {name}")
        methods={d.name:d for d in classes[name].body if isinstance(d,ast.FunctionDef)}
        for k,fields in functions.items():
            f=methods.get(k)
            if (f is None or [a.arg for a in f.args.posonlyargs+f.args.args]!=["self",*fields.split()]
                    or any(x is None for x in f.args.kw_defaults)):
                raise ValueError(f"Unsupported interface {name}.{k}")
    return classes

def extend(text,cls,mixin):
    node=compatible(text,{cls:{}})[cls]
    lines=text.splitlines(keepends=True)
    idx=node.lineno-1
    if node.decorator_list:raise ValueError("Decorated vendor class needs a reviewed adapter")
    base="_Base"+cls
    if not re.match(rf"class {cls}\s*[\(:]",lines[idx]) or base in text:
        raise ValueError("Unexpected model class definition")
    lines[idx]=lines[idx].replace("class "+cls,"class "+base,1)
    lines.insert(node.end_lineno,f"\n\nfrom serving.adapters import {mixin}\nclass {cls}({mixin}, {base}):\n    pass\n\n")
    result="".join(lines)
    compile(result,cls,"exec")
    return result

def dual_width(text):
    root=ast.parse(text)
    calls=[n for n in ast.walk(root) if isinstance(n,ast.Call) and
           ast.unparse(n.func)=="speculative_config.uses_dynamic_speculative_decoding"]
    suites=[n for n in ast.walk(root) if isinstance(n,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id=="decode_query_lens" for t in n.targets)
            and ast.unparse(n.value)=="[self.decode_query_len]"]
    if len(calls)!=1 or len(suites)!=1:raise ValueError("Cannot identify native MTP capture rules")
    call=calls[0]
    condition=ast.parse("self.decode_query_len > self.vllm_config.num_speculative_tokens",mode="eval").body
    tests=[node for node in ast.walk(root) if isinstance(node,ast.BoolOp) and isinstance(node.op,ast.And) and call in node.values]
    if len(tests)!=1:raise ValueError("Unexpected speculative capture condition")
    tests[0].values.append(condition)
    suites[0].value=ast.parse("[1, 2] if self.decode_query_len == 2 and self.vllm_config.num_speculative_tokens == 1 else [self.decode_query_len]",mode="eval").body
    result=ast.unparse(ast.fix_missing_locations(root))+"\n"
    compile(result,GRAPH,"exec")
    return result


def mtp_dispatch(text):
    tree=ast.parse(text)
    names=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
           and n.func.id=="dispatch_cg_and_sync_dp"]
    if len(names)!=1 or len(names[0].args)!=6:raise ValueError("Unsupported DP dispatch")
    name=names[0].func
    lines=text.splitlines(keepends=True)
    original=lines[name.lineno-1]
    if original[name.col_offset:name.end_col_offset]!=name.id:raise ValueError("Unexpected DP dispatch import")
    lines[name.lineno-1]=original[:name.col_offset]+"self.dispatch_mtp"+original[name.end_col_offset:]
    result="".join(lines)
    compile(result,RUNNER,"exec")
    return result


def installed():
    spec=importlib.util.find_spec("vllm")
    if not spec or not spec.origin:raise ValueError("Cannot locate the installed vLLM")
    return Path(spec.origin).resolve().parent

def check(src):
    files={}
    for path,interfaces in EXPECTED.items():
        raw=(src/path).read_bytes()
        text=raw.decode()
        compatible(text,interfaces)
        files[path]=hashlib.sha256(raw).hexdigest()
    functions=ast.parse((src/PLE).read_text()).body
    if not any(isinstance(f,ast.FunctionDef) and f.name=="copy_ple_embedding_shard_" for f in functions):
        raise ValueError("Missing PLE shard copier")
    return files

WORKER="v1/worker/gpu_worker.py"


def allocator_cleanup(text):
    worker=compatible(text,{"Worker":{"shutdown":""}})["Worker"]
    step,=[n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name=="shutdown"]
    guards=[g for g in step.body if isinstance(g,ast.If) and ast.unparse(g.test)=="current_platform.is_cuda_alike()"
            and len(g.body)==2 and isinstance(g.body[0],ast.ImportFrom)
            and g.body[0].module=="vllm.device_allocator.cumem" and not g.orelse
            and isinstance(g.body[1],ast.If) and ast.unparse(g.body[1].test)=="CuMemAllocator.instance is not None"]
    if len(guards)!=1:raise ValueError("Unknown device allocator release path")
    target=guards[0]
    lines=text.splitlines(keepends=True)
    offset=target.lineno-1
    if lines[offset].strip()!="if current_platform.is_cuda_alike():":raise ValueError("Unexpected cleanup condition")
    indent=lines[offset][:target.col_offset]
    lines[offset]=indent+'import sys\n'+indent+'if current_platform.is_cuda_alike() and "vllm.device_allocator.cumem" in sys.modules:\n'
    output="".join(lines)
    compile(output,WORKER,"exec")
    return output


def materialize(src,dest,edits):
    dest.mkdir(mode=0o700)
    target=dest/"vllm"
    def populate(parent):
        folder=target/parent
        folder.mkdir()
        for f in (src/parent).iterdir():
            if f.name=="__pycache__":continue
            rel=(parent/f.name).as_posix()
            if rel in edits:
                (target/rel).write_text(edits[rel])
            elif any(k.startswith(rel+"/") for k in edits):
                populate(parent/f.name)
            else:
                (target/rel).symlink_to(f,target_is_directory=f.is_dir())
    populate(Path())


def build(src,dest,profile="core"):
    src=src.resolve(strict=True)
    dest=dest.resolve()
    if dest.is_relative_to(src) or dest.exists():raise ValueError("Choose a fresh external branch path")
    hashes=check(src)
    overrides={PLE:("PLEVocabParallelEmbedding","PeerEmbedding"),RUNNER:("GPUModelRunner","JoinRunner")}
    edits={k:extend((src/k).read_text(),*args) for k,args in overrides.items()}
    if profile=="interactive":
        raw=(src/GRAPH).read_bytes()
        hashes[GRAPH]=hashlib.sha256(raw).hexdigest()
        edits[GRAPH]=dual_width(raw.decode())
        edits[RUNNER]=mtp_dispatch(extend((src/RUNNER).read_text(),"GPUModelRunner","MTPRunner"))
    if profile!="core":
        raw=(src/WORKER).read_bytes()
        hashes[WORKER]=hashlib.sha256(raw).hexdigest()
        edits[WORKER]=allocator_cleanup(raw.decode())
        shared=dest.with_name(dest.name+"-prefill")
        materialize(src,shared,{WORKER:edits[WORKER]})
    materialize(src,dest,edits)
    report=dict(base=str(src),original=hashes,branches={k:hashlib.sha256(t.encode()).hexdigest() for k,t in edits.items()},
                connector="serving.connector.AgentConnector",scheduler="serving.scheduler.AgentScheduler",
                decode_scheduler="serving.scheduler.AgentDecodeScheduler",sitecustomize=False)
    if profile!="core":
        report.update(prefill_overrides=[WORKER],profile=profile,connector="serving.stack_connector.StackConnector",scheduler="serving.stack_scheduler.StackPrefillScheduler",
                      decode_scheduler="serving.stack_scheduler.StackDecodeScheduler")
    (dest/"manifest.json").write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("python -m serving.branch DESTINATION | --check")
    src=installed()
    print(json.dumps(check(src) if sys.argv[1]=="--check" else build(src,Path(sys.argv[1])),indent=2))

