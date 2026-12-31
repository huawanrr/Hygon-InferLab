import torch
from types import SimpleNamespace as S
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts as R
q=torch.arange(256*4*3).reshape(256,4,3)
w=torch.arange(256*3*2).reshape(256,3,2)
for rank in range(4):
 seen={}
 def local(i):return i%65 if i//65==rank else -1
 def capture(*,param,expert_id,shard_id,loaded_weight,**kw):
  if local(expert_id)<0:return False
  assert (expert_id,shard_id) not in seen
  seen[expert_id,shard_id]=loaded_weight
  return True
 ob=S(moe_config=S(num_logical_experts=256,num_experts=260,ep_size=4,num_local_experts=65),
   expert_map_manager=S(num_fused_shared_experts=0),layer_name="m.experts",
   _map_global_expert_id_to_local_expert_id=local,is_fused_checkpoint_transposed=False,
   _orient_fused_weight=R._orient_fused_weight,w13_weight=S(weight_loader=capture),w2_weight=S(weight_loader=capture),
   get_expert_mapping=lambda **kw:R.build_expert_params_mapping("gate_proj","down_proj","up_proj",256,4,routed_experts_prefix="",**kw))
 result=list(R.load_weights(ob,[("gate_up_proj",q),("down_proj",w)]))
 assert len(seen)==len(result)==65*3,(rank,len(seen),len(result))
 for j in range(rank*65,(rank+1)*65):
  for name,expect in zip(("w1","w3","w2"),(q[j%256,:2],q[j%256,2:],w[j%256])):
   assert torch.equal(seen[j,name],expect)
 print("verified",rank,len(seen))
