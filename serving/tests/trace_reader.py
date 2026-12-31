import argparse
import json
from serving.engine import directory
from serving.smoke import audit,traces

def main():
    if not __debug__:raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("suite",choices=("probe","tools","output","pages"))
    args=cli.parse_args()
    d=directory(args.tag)
    records=[json.loads(v) for v in (d/(args.suite+".jsonl")).read_bytes().splitlines()]
    result=audit(records,traces(d))
    out=d/(args.suite+".audit.json")
    if out.exists():assert json.loads(out.read_bytes())==result
    else:
        with out.open("x") as f:json.dump(result,f,indent=1)
    print("verified",len(records),len(result),sum(r["bytes"] for r in result),flush=True)

if __name__=="__main__":main()
