import pytest
from types import SimpleNamespace as S
from vllm_patches.ep_accum import install

def test_accumulator():
    torch=pytest.importorskip("torch")
    class Comm:
        def combine(self,values,is_sequence_parallel=False):
            assert is_sequence_parallel
            assert values.dtype==torch.float32
            return (((values[:1]+values[1:2])+values[2:3])+values[3:])
    module=S(AgRsAll2AllManager=Comm)
    install(module)
    x=torch.tensor([[256.,1.],[1.,2.],[-256.,1.],[1.,2.]],dtype=torch.bfloat16)
    comm=Comm()
    y=comm.combine(x,True)
    assert y.tolist()==[[2.,6.]] and y.dtype==x.dtype
    assert torch.equal(comm.combine(x.flip(0),True),y)
    with pytest.raises(ValueError):comm.combine(x.to(torch.float16),True)
    with pytest.raises(RuntimeError):install(module)

@pytest.mark.parametrize("dtype",["float32","bfloat16"])
def test_downcast_is_not_advertised(dtype,capsys):
    torch=pytest.importorskip("torch")
    class Comm:
        def combine(self,values,is_sequence_parallel=False):
            assert values.dtype==torch.float32
            return values.to(torch.bfloat16)
    install(S(AgRsAll2AllManager=Comm))
    with pytest.raises(RuntimeError,match="unexpected expert reduction dtype"):
        Comm().combine(torch.ones((3,32),dtype=getattr(torch,dtype)))
    assert "BW_EP_ACCUM" not in capsys.readouterr().out

def test_init_error_reaches_caller(tmp_path,monkeypatch):
    import sys
    from eight import ep_accum_check
    torch=pytest.importorskip("torch")
    calls=[]
    error=RuntimeError("bootstrap failed")
    def fail(*args,**kwargs):
        raise error
    stub=S(AgRsAll2AllManager=type("Comm",(),{"combine":lambda *args:None}))
    prefix="vllm.distributed.device_communicators"
    monkeypatch.setitem(sys.modules,prefix,S(all2all=stub))
    monkeypatch.setitem(sys.modules,prefix+".cuda_communicator",S(CudaCommunicator=object))
    monkeypatch.setitem(sys.modules,prefix+".pynccl",S(PyNcclCommunicator=object))
    monkeypatch.setattr(torch.cuda,"set_device",lambda *args:None)
    monkeypatch.setattr(torch.distributed,"init_process_group",fail)
    monkeypatch.setattr(torch.distributed,"destroy_process_group",lambda:calls.append("destroy"))
    with pytest.raises(RuntimeError) as caught:ep_accum_check.run(0,tmp_path)
    assert caught.value is error and not calls
