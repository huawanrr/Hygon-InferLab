import torch
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

def install(module):
    cls=module.PLEVocabParallelEmbedding
    init=cls.__init__
    load=cls.weight_loader
    def init_host(self,*args,**kwargs):
        with torch.device("cpu"):
            init(self,*args,**kwargs)
        if self.tp_size!=1 or self.weight.dtype!=torch.bfloat16:
            raise ValueError("expected TP1 BF16")
        host=torch.empty_like(self.weight,device="cpu",pin_memory=True)
        view=get_accelerator_view_from_cpu_tensor(host)
        if not view.is_cuda or not host.is_pinned():
            raise RuntimeError("host mapping unavailable")
        self.host_table=host
        self.weight.data=view
        self.weight._vllm_is_uva_offloaded=True
        self.host_rows=0
        print("BW_PLE_HOST",tuple(host.shape),host.numel()*host.element_size(),flush=True)
    def load_host(self,param,loaded_weight,checkpoint_start=None):
        if checkpoint_start is None:
            return load(self,param,loaded_weight)
        self.host_rows+=module.copy_ple_embedding_shard_(self.host_table,loaded_weight,
            checkpoint_start=checkpoint_start,tp_start=0,tp_end=self.org_vocab_size)
        if self.host_rows==self.org_vocab_size:
            ids=torch.tensor([0,17,self.org_vocab_size//2,self.org_vocab_size-1],device="cuda")
            assert torch.equal(self.weight.index_select(0,ids).cpu(),self.host_table.index_select(0,ids.cpu()))
            print("BW_PLE_READY",self.host_rows,flush=True)
    cls.__init__=init_host
    cls.weight_loader=load_host
