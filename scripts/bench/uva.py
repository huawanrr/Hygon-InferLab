import json,torch,time
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding

assert PLEVocabParallelEmbedding.__init__.__name__=="init_host"
rows=1<<18
host=torch.randint(0,128,(rows,128),dtype=torch.bfloat16,pin_memory=True)
view=get_accelerator_view_from_cpu_tensor(host)
out=[]
for batch in (1,16,128,4096):
    ids=torch.randint(0,rows,(batch,16),device="cuda")
    ref=host[ids.cpu()]
    assert torch.equal(torch.nn.functional.embedding(ids,view).cpu(),ref)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            y=torch.nn.functional.embedding(ids,view)
        stream.synchronize()
        start=time.perf_counter()
        for _ in range(40):graph.replay()
        stream.synchronize()
        out.append(dict(batch=batch,mean_us=(time.perf_counter()-start)*25000))
        assert torch.equal(y.cpu(),ref)
print(json.dumps(out))
