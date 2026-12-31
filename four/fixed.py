import asyncio,json,time,uuid,sys
from pathlib import Path
import aiohttp
from tokenizers import Tokenizer
from run_live_agent_bench import make_code_block
tok=Tokenizer.from_file('/dev/shm/models/qwen4-35b-a3b/tokenizer-compat/tokenizer.json')
async def main():
    directory=Path(sys.argv[1])
    urls=sys.argv[2].split(',')
    results=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        for length,c in ((8192,1),(8192,32),(64000,1)):
            prompts=[tok.encode(make_code_block(7200+i,length*5),add_special_tokens=False).ids[:length] for i in range(c)]
            assert all(len(x)==length for x in prompts)
            async def one(i):
                payload=dict(model='Qwen4-35B-A3B',prompt=prompts[i],temperature=0,seed=42,max_tokens=1024,ignore_eos=True,cache_salt=uuid.uuid4().hex,stream=True,stream_options=dict(include_usage=True))
                start=time.monotonic()
                first=usage=None
                done=False
                async with client.post(urls[i%len(urls)]+'/v1/completions',json=payload) as res:
                    if res.status!=200:raise RuntimeError((await res.text())[:500])
                    async for line in res.content:
                        if not line.startswith(b'data: '):continue
                        if line.strip()==b'data: [DONE]':
                            done=True
                            break
                        chunk=json.loads(line[6:])
                        if chunk.get('usage'):usage=chunk['usage']
                        if any(x.get('text') for x in chunk.get('choices',[])):first=first or time.monotonic()
                end=time.monotonic()
                assert done and first and usage['completion_tokens']==1024 and usage['prompt_tokens']==length
                return dict(ttft=first-start,tpot_ms=(end-first)*1000/1023,usage=usage)
            start=time.monotonic()
            rows=await asyncio.gather(*(one(i) for i in range(c)))
            wall=time.monotonic()-start
            if length==64000:
                value=dict(c=c,wall=wall,output_tps=1024/wall,decode_tps=1000/rows[0]['tpot_ms'],rows=rows)
                print('64k',wall,value['decode_tps'],flush=True)
                (directory/'fixed_64k.json').write_text(json.dumps(value,indent=2))
                continue
            results.append(dict(c=c,wall=wall,output_tps=c*1024/wall,rows=rows))
            print(c,wall,c*1024/wall,flush=True)
            (directory/'fixed_8k1k.json').write_text(json.dumps(results,indent=2))
asyncio.run(main())
