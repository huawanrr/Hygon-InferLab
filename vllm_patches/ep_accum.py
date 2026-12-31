import functools

def install(module):
    import torch
    cls=module.AgRsAll2AllManager
    if hasattr(cls,"_bw_accum"):raise RuntimeError("duplicate expert accumulator")
    original=cls.combine
    cls._bw_accum=True
    @functools.wraps(original)
    def reduce(self,hidden_states,is_sequence_parallel=False):
        promote=hidden_states.dtype==torch.bfloat16
        if hidden_states.dtype!=torch.float32 and (not promote or hidden_states.ndim!=2):
            raise ValueError(("unexpected expert format",hidden_states.dtype,hidden_states.shape))
        source=hidden_states.float() if promote else hidden_states
        result=original(self,source,is_sequence_parallel)
        if result.dtype!=torch.float32:raise RuntimeError(("unexpected expert reduction dtype",result.dtype))
        if not promote:return result
        if not hasattr(self,"_bw_mark"):
            print("BW_EP_ACCUM",str(hidden_states.dtype),hidden_states.shape[-1],"result="+str(result.dtype),flush=True)
            self._bw_mark=True
        return result.to(dtype=hidden_states.dtype)
    cls.combine=reduce
