import torch

def select(ops,mode,x,seq,length,out,rows,leading,delta,k):
    if seq!=1 or rows!=x.shape[0] or length.ndim!=1 or out.shape!=(rows,k):raise ValueError("Unexpected QSA layout")
    if mode=="canonical":
        from .qsa_canonical import canonical
        ops.top_k_per_row_decode(x,seq,length,out,rows,leading,delta,k)
        return canonical(x,length,out)
    if mode=="order":
        ops.top_k_per_row_decode(x,seq,length,out,rows,leading,delta,k)
        col=torch.arange(k,device=x.device)
        masked=out.masked_fill(col>=length[:,None],2147483647)
        indices=masked.sort(dim=1).values
        out.copy_(indices.masked_fill(col>=length[:,None],-1))
        return
    if mode not in ("stable","torch"):raise ValueError(mode)
    n=min(k,x.shape[1])
    cols=torch.arange(n,device=x.device)
    for i in range(0,rows,256):
        a=x[i:i+256]
        idx=(torch.argsort(a,dim=1,descending=True,stable=True)[:,:n]
             if mode=="stable" else a.topk(n,dim=1).indices)
        out[i:i+256,:n].copy_(idx.masked_fill(cols>=length[i:i+256,None],-1))
    if n<k:out[:,n:]=-1

def install(module,mode):
    backend=module.ops
    class Proxy:
        def __getattr__(self,name):
            return getattr(backend,name)
        @staticmethod
        def top_k_per_row_decode(*args):
            return select(backend,mode,*args)
    module.ops=Proxy()
