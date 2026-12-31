import os

def selected(height,warps,settings):
    if (settings.get("NUM_SPLITS")!=1 or settings.get("TOPK")!=2051 or settings.get("HEAD_DIM")!=256 or
        settings.get("BLOCK_M")!=4 or settings["BLOCK_M"]!=settings.get("GROUP_SIZE") or
        settings.get("BLOCK_N")!=64 or settings.get("NUM_TILES")!=33 or settings.get("num_warps")!=2):
        return settings
    if height not in (0,16) or warps not in (1,2,4,8):raise ValueError((height,warps))
    return dict(settings,BLOCK_M=height or settings["BLOCK_M"],num_warps=warps)

class Retile:
    def __init__(self,kernel,height,warps,verify=False):
        self.kernel=kernel
        self.height=height
        self.warps=warps
        self.verify=verify
        self.seen=set()

    def __getitem__(self,grid):
        launch=self.kernel[grid]
        def call(*args,**kwargs):
            changes=selected(self.height,self.warps,kwargs)
            if changes==kwargs:return launch(*args,**kwargs)
            key=(kwargs["GROUP_SIZE"],kwargs["PAGE_SIZE"])
            if key in self.seen:return launch(*args,**changes)
            import torch
            if torch.cuda.is_current_stream_capturing():return launch(*args,**kwargs)
            if self.verify:
                launch(*args,**kwargs)
                baseline=args[8].clone()
            result=launch(*args,**changes)
            if self.verify and not torch.equal(baseline,args[8]):raise ValueError(("QSA retile mismatch",key))
            self.seen.add(key)
            print("BW_QSA_TILE",key,changes["BLOCK_M"],changes["num_warps"],grid,self.verify,flush=True)
            return result
        return call

def install(module):
    height,warps=map(int,os.environ["BW_QSA_TILE"].split(","))
    if height not in (0,16) or warps not in (1,2,4,8):raise ValueError((height,warps))
    module._qsa_sparse_paged_gqa_splitk_kernel=Retile(module._qsa_sparse_paged_gqa_splitk_kernel,
        height,warps,os.getenv("BW_QSA_CHECK")=="1")
