import argparse
import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
import uuid

from aiohttp import ClientSession,ClientTimeout

from .engine import directory,NAME
from .gateway import CHAT
from .protocol import identity
from .config import read_config

GW="http://127.0.0.1:8102"
DIRECT="http://127.0.0.1:8101"
FUNCTION={"name":"lookup_ticket","description":"Read the status of one ticket by number",
          "parameters":{"type":"object","properties":{"ticket":{"type":"integer"}},"required":["ticket"],"additionalProperties":False}}
TOOL={"type":"function","function":FUNCTION}
TOOL_PROMPT="You must call lookup_ticket for ticket number 73 now. Do not answer in text."
FORMAT={"type":"object","properties":{"answer":{"type":"integer","enum":[42]}},"required":["answer"],"additionalProperties":False}

def body(text,**overrides):
    base=dict(model=NAME,temperature=0,max_tokens=40,chat_template_kwargs={"enable_thinking":False},
              messages=[dict(role="user",content=text)])
    base.update(overrides)
    return base

def request(case):
    if case=="plain":return body("What is six times seven? Reply with just the digits.",return_token_ids=True,max_tokens=9)
    if case=="tool_auto":return body(TOOL_PROMPT,tools=[TOOL],tool_choice="auto",max_tokens=96,stream=True)
    if case=="tool_named":return body(TOOL_PROMPT,tools=[TOOL],tool_choice={"type":"function","function":{"name":FUNCTION["name"]}},max_tokens=96)
    if case=="tool_history":
        fn={"name":"lookup_ticket","arguments":json.dumps(dict(ticket=73))}
        chat=[dict(role="user",content="Look up ticket 73 and quote only its status."),
              dict(role="assistant",content="",tool_calls=[dict(id="call_example",type="function",function=fn)]),
              dict(role="tool",tool_call_id="call_example",content='{"status":"COBALT27"}')]
        return body("",messages=chat,tools=[TOOL],tool_choice="auto",max_tokens=24)
    if case=="thinking":return body("What is 2+3? Think briefly and give the answer.",stream=True,
                                 chat_template_kwargs={"enable_thinking":True},max_tokens=192)
    if case in ("stop","stop_stream","no_stop"):
        data=body("Copy this string exactly without quotes, spaces or commentary: ALPHA|BETA|GAMMA",max_tokens=24,
                  stream=case=="stop_stream")
        if case!="no_stop":data["stop"]=["|BETA"] if case=="stop_stream" else "|BETA"
        return data
    if case=="structured":return body("Return a JSON object with the integer answer to six times seven.",structured_outputs={"json":FORMAT},max_tokens=32)
    if case=="format":return body("Return a JSON object with the integer answer to six times seven.",
                                 response_format={"type":"json_schema","json_schema":{"name":"answer","schema":FORMAT}},stream=True,max_tokens=32)
    if case in ("seed","seed_again"):
        return body("List five animals that can swim. Use commas.",temperature=.62,top_p=.9,seed=171,
                    return_token_ids=True,max_tokens=16)
    if case=="multi":return body("Output only the two digits 42.",temperature=.3,n=2,seed=19,max_tokens=8)
    if case=="ignore":return body("Output only 42.",ignore_eos=True,max_tokens=8,return_token_ids=True)
    if case=="one":return body("What is 2+3? A single digit.",max_tokens=1,return_token_ids=True)
    if case in ("cold","warm","rewrite"):
        word="GREEN" if case!="rewrite" else "BLUE"
        text="\n".join(f"ticket_{k} status = {word}" for k in range(360))
        if case=="warm":text+="\nticket_360 status = GREEN"
        return body(text+"\nWhat is ticket_301 status? Answer only its color.",stream=True,max_tokens=16)
    raise ValueError(case)

def affinity(pair,session,salt,rank):
    scope=json.dumps([NAME,salt],ensure_ascii=False)
    for i in range(256):
        sid=f"{session}-{i}"
        if int(identity(pair.key,identity(scope,sid))[:8],16)%4==rank:return sid
    raise ValueError("No rank")

def sequence(events,n):
    rows=[dict(text="",reasoning="",calls={},finish=None,ids=[]) for _ in range(n)]
    usage=None
    for obj in events:
        if obj.get("kv_transfer_params") or "error" in obj:raise ValueError("Internal data or stream error")
        if obj.get("usage"):usage=obj["usage"]
        for item in obj["choices"]:
            row=rows[item["index"]]
            msg=item.get("delta") or item.get("message") or {}
            row["text"]+=msg.get("content") or ""
            row["reasoning"]+=msg.get("reasoning") or msg.get("reasoning_content") or ""
            if item.get("finish_reason") is not None:row["finish"]=item["finish_reason"]
            row["ids"].extend(item.get("token_ids") or [])
            for j,call in enumerate(msg.get("tool_calls") or []):
                val=row["calls"].setdefault(call.get("index",j),dict(id="",name="",arguments=""))
                if call.get("id"):val["id"]=call["id"]
                fn=call.get("function",{})
                for k in ("name","arguments"):val[k]+=fn.get(k) or ""
    if not usage or not usage["prompt_tokens"] or not usage["completion_tokens"]:raise ValueError("Missing usage")
    if any(r["finish"] is None for r in rows):raise ValueError("Missing finish")
    return rows,usage

async def run_case(client,pair,case,salt,rank,direct=False,*,payload=None,controls=None,expect=None):
    sid=affinity(pair,salt,salt,rank)
    data=request(case) if payload is None else dict(payload)
    data["cache_salt"]=salt
    if data.get("stream"):data["stream_options"]={"include_usage":True}
    headers={"X-data-parallel-rank":str(rank)} if direct else {"X-Session":sid}
    if controls and not direct:headers.update(controls)
    begin=time.monotonic()
    first=None
    async with client.post((DIRECT if direct else GW)+CHAT,json=data,headers=headers) as r:
        if r.status!=200:
            msg=(await r.text())[:380]
            raise RuntimeError((case,r.status,msg))
        if not data.get("stream"):
            events=[await r.json()]
        else:
            done=0
            events=[]
            async for line in r.content:
                if not line.startswith(b"data: "):continue
                raw=line[6:].strip()
                if raw==b"[DONE]":
                    done+=1
                    continue
                obj=json.loads(raw)
                if not first and any(any((e.get("delta") or {}).get(k) for k in ("content","tool_calls","reasoning","reasoning_content")) for e in obj.get("choices",[])):
                    first=time.monotonic()
                events.append(obj)
            if done!=1 or first is None:raise ValueError("Incomplete stream")
        rows,usage=sequence(events,data.get("n",1))
        if not direct:
            expected=expect or ("native" if case=="multi" else "pd-native-output")
            if r.headers["X-BW-Route"]!=expected:raise ValueError(("Wrong route",case,expected,r.headers.get("X-BW-Route"),r.headers.get("X-BW-Decision")))
        return dict(case=case,rank=rank,tid=r.headers.get("X-BW-Request"),route=r.headers.get("X-BW-Route","direct"),
            lane=r.headers.get("X-BW-Class"),estimate=r.headers.get("X-BW-Estimated-Prefix"),stream=data.get("stream",False),
            elapsed=round(time.monotonic()-begin,5),ttft=round(first-begin,5) if first else None,
            events=len(events),usage=usage,rows=rows,decision=r.headers.get("X-BW-Decision"),
            stack=r.headers.get("X-BW-Stack"),selected=r.headers.get("X-BW-Local"),archive=r.headers.get("X-BW-Archive"))

def assert_result(record):
    case=record["case"]
    a=record["rows"][0]
    text=a["text"].strip()
    if case=="plain":assert text=="42" and a["ids"]
    if case=="multi":assert len(record["rows"])==2 and all("42" in r["text"] for r in record["rows"])
    if case in ("tool_auto","tool_named"):
        call,=a["calls"].values()
        assert call["name"]=="lookup_ticket" and json.loads(call["arguments"])=={"ticket":73} and call["id"]
        assert a["finish"] in ("tool_calls","stop")
    if case=="tool_history":assert "COBALT27" in text and not a["calls"]
    if case=="thinking":assert a["reasoning"] and "5" in text and "<think>" not in text
    if case=="no_stop":assert "ALPHA|BETA|GAMMA" in text
    if case in ("stop","stop_stream"):assert text=="ALPHA" and a["finish"]=="stop"
    if case in ("format","structured"):assert json.loads(text)=={"answer":42}
    if case in ("seed","seed_again"):assert text and a["ids"]
    if case=="ignore":assert len(a["ids"])==record["usage"]["completion_tokens"]==8 and a["finish"]=="length"
    if case=="one":assert len(a["ids"])==record["usage"]["completion_tokens"]==1
    if case in ("cold","warm","rewrite"):
        assert ("BLUE" if case=="rewrite" else "GREEN") in text.upper()
        if record["route"]!="direct":assert record["lane"]==("warm" if case=="warm" else "cold")

def parse_events(raw):
    decoder=json.JSONDecoder()
    rows=[]
    pending=0
    for line in raw.splitlines():
        if b"BW_TRACE" not in line and not pending:continue
        text=line.decode("utf8")
        index=0
        while index<len(text):
            start=text.find('{"kind":',index)
            stop=start if start>=0 else len(text)
            pending+=text.count("BW_TRACE",index,stop)
            if start<0:break
            if not pending:raise ValueError("Unmarked event")
            row,index=decoder.raw_decode(text,start)
            if not isinstance(row.get("kind"),str) or "tid" not in row or "stamp" not in row:
                raise ValueError("Incomplete event")
            rows.append(row)
            pending-=1
    if pending:raise ValueError("Truncated trace")
    return rows

def traces(d):
    by_id=defaultdict(lambda:defaultdict(list))
    for port in (8100,8101):
        for row in parse_events((d/f"{port}.log").read_bytes()):
            ids=row["tid"] if isinstance(row["tid"],list) else [row["tid"]]
            for tid in ids:by_id[tid][row["kind"]].append(row)
    return by_id

def audit(rows,g):
    result=[]
    for row in rows:
        assert_result(row)
        if row["route"]!="pd-native-output":continue
        t=g[row["tid"]]
        def single(k):
            if len(t[k])!=1:raise ValueError((row["case"],k,len(t[k])))
            return t[k][0]
        assert not any(t[k] for k in ("agent_recompute","agent_reject","D_recompute","D_fallback","transfer_error"))
        n=row["usage"]["prompt_tokens"]
        p=single("P_in")
        assert p["cut"]==p["n"]==n-1 and single("P_out")["published"]
        assert single("D_in")["cut"]==n-1 and single("agent_import")["rank"]==row["rank"]
        assert not single("release")["expired"]
        if row.get("stack")=="interactive":
            assert single("draft_witness")["ok"]
            assert single("draft_import")["tokens"]==[n-1]
            join=single("draft_join")
        else:join=single("agent_join")
        assert join["graph"] and join["n"]==1
        local=t["D_hit"][0]["local"]
        if local<n-1:
            x=single("hetero")
            assert x["dp_rank"]==row["rank"] and x["external"]+local==x["n"]==n-1 and x["bytes"]>0
            moved=x["bytes"]
        else:
            assert local==n-1 and not t["hetero"]
            moved=0
        hits=t["P_hit"]
        assert hits
        widths=[e["counts"][e["tid"].index(row["tid"])] for e in t["P_batch"]]
        if row["lane"]=="cold":assert all(v<=1584 for v in widths)
        if row["case"]=="warm":assert hits[-1]["local"]>0 and p["priority"]==-1
        result.append(dict(case=row["case"],tid=row["tid"],rank=row["rank"],prompt=n,p_local=hits[-1]["local"],d_local=local,
                           p_steps=widths,bytes=moved,graph=join["graph"],released=True))
    named={r["case"]:r["rows"][0] for r in rows}
    if {"seed","seed_again"}<=set(named):assert named["seed"]["ids"]==named["seed_again"]["ids"]
    return result

SUITES={"probe":["plain"],"tools":["tool_auto","tool_named","tool_history","thinking"],
        "output":["no_stop","stop","stop_stream","structured","format","seed","seed_again","multi","ignore","one"],
        "pages":["cold","warm","rewrite"]}

@asynccontextmanager
async def file_context(path):
    with path.open("x",encoding="utf8") as out:yield out

async def run(args):
    if not __debug__:raise RuntimeError("Enable Python assertions to run verification")
    d=directory(args.tag)
    pair,=read_config(d/"pools.json")
    cases=SUITES.get(args.suite,[args.suite])
    stem=(args.out or args.suite)+("_direct" if args.direct else "")
    if not stem.replace("_","").isalnum():raise ValueError("Invalid result name")
    file=d/(stem+".jsonl")
    rows=[]
    failures=[]
    async with ClientSession(timeout=ClientTimeout(total=140)) as client,file_context(file) as log:
        env={}
        for i,case in enumerate(cases):
            group="pages" if case in SUITES["pages"] else "seed" if case.startswith("seed") else case
            salt,rank=env.setdefault(group,(uuid.uuid4().hex,i%4))
            try:
                row=await run_case(client,pair,case,salt,rank,args.direct,controls={"X-BW-PPD":"off"})
                rows.append(row)
                print(json.dumps(row,ensure_ascii=False),file=log,flush=True)
                print("response",case,row["rank"],row["usage"]["prompt_tokens"],row["usage"]["completion_tokens"],row["rows"][0]["finish"],row["elapsed"],flush=True)
                assert_result(row)
            except (RuntimeError,ValueError,AssertionError,KeyError,TypeError) as exc:
                failures.append(case)
                print("failed",case,repr(exc)[:480],flush=True)
                async with client.get(GW+"/health") as alive:
                    if alive.status!=200:break
    if failures:raise ValueError(failures)
    if args.direct:return
    for _ in range(40):
        g=traces(d)
        if all(g[row["tid"]]["release"] for row in rows if row["route"]=="pd-native-output"):break
        await asyncio.sleep(.25)
    report=audit(rows,g)
    with file.with_suffix(".audit.json").open("x") as out:json.dump(report,out,indent=1)
    print("verified",len(rows),len(report),sum(r["bytes"] for r in report),flush=True)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("suite",choices=[*SUITES,*sum(SUITES.values(),[])])
    cli.add_argument("--direct",action="store_true")
    cli.add_argument("--out")
    asyncio.run(run(cli.parse_args()))

if __name__=="__main__":main()
