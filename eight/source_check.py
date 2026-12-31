from hashlib import sha256
import json
from pathlib import Path
from report import root,load,link

def compare(folder):
    name=folder.name.removeprefix("source_")
    d=root/name
    file=d/"manifest.json"
    manifest=load(file)
    sources=manifest["sources"]
    if not sources:raise ValueError(("empty manifest",name))
    for f,h in sources.items():
        p=folder/f
        if not p.resolve().is_relative_to(folder.resolve()) or not p.is_file() or sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError((name,f,"manifest mismatch"))
    env=manifest["env"]
    return dict(deployment=name,identity=sha256(file.read_bytes()).hexdigest(),count=len(sources),created=manifest["created"],
        profile=env.get("BW_HET_PROFILE"),gate=env.get("BW_VERIFY_LIMIT"),graph=env.get("BW_FIRST_GRAPH"),
        stages=sorted(p.stem for p in d.glob("long*.done") if p.with_suffix(".jsonl").exists() and p.with_suffix(".history.json").exists()),stopped=(d/"stopped.done").is_file())

def main():
    runs=[compare(d) for d in sorted((root/"snapshots").glob("source_*")) if d.is_dir()]
    lines=["# 八卡运行版本核对","","逐项核对每次启动的 manifest 与单独留存的源码。表中的数量只统计启动清单列明的文件。长测列要求回放完成标记、请求记录和历史核验文件同时存在。自由回写使用[单独冻结的客户端](snapshots/ready_hold6/eight)及其[回归记录](cpu_hold6.json)。性能、输出与审核结论另见验收表。","","|部署|启动时间|配置|源码文件数|清单 SHA-256 前缀|完整长测|已停服务|","|---|---|---|---:|---|---|---|"]
    for r in runs:
        name=r["deployment"]
        lines.append("|"+"|".join((link(root/name/"manifest.json",name),r["created"],str(r["profile"]),
            link(root/"snapshots"/("source_"+name),str(r["count"])),r["identity"][:12],
            "、".join(r["stages"]) or "—","是" if r["stopped"] else "未记录"))+"|")
    (root/"source_check.json").write_text(json.dumps(runs,indent=1)+"\n",encoding="utf8")
    (root/"VERSIONS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("verified source snapshots",len(runs),sum(r["count"] for r in runs))

if __name__=="__main__":main()
