import json,os,uuid,time,sys
from mooncake.store import MooncakeDistributedStore
from pathlib import Path
p=Path(sys.argv[1]);s=MooncakeDistributedStore()
assert s.setup("127.0.0.1","http://127.0.0.1:19088/metadata",64<<20,32<<20,"tcp","","127.0.0.1:19089")==0
items=["bwlease-"+uuid.uuid4().hex for _ in range(5)]
for key in items:
 assert s.put(key,b'lease'*80)==0 and s.get(key)==b'lease'*80
samples=[]
start=time.monotonic()
def add(event):
 samples.append([round(time.monotonic()-start,3),*event])
 print(samples[-1],flush=True)
def wait(n):time.sleep(max(0,start+n-time.monotonic()))
for tick in (1,3,6,9):
 wait(tick)
 add(["remove_BD",s.batch_remove([items[1],items[3]])])
 add(["exist_CD",s.batch_is_exist(items[2:4])])
wait(12)
add(["remove_ABCD",s.batch_remove(items[:4])])
add(["exist_ABCD",s.batch_is_exist(items[:4])])
wait(23.5)
add(["remove_all",s.batch_remove(items)])
add(["left",s.batch_is_exist(items)])
s.close()
with p.open('x') as f:json.dump(samples,f,indent=1)
