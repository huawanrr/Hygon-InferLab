import argparse
import json
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def check_case(case, client):
    mode = client["mode"]
    require(mode in {"active", "park"} and mode == case["case"], "Unknown session mode")
    name, arguments = client["tool"].split(" ", 1)
    require(name == "lookup_ticket" and json.loads(arguments) == {"ticket": 73}, "Bad tool call")
    require(client["answer"] == case["case_result"] == "COBALT27", "Tool answer mismatch")
    first, follow = case["requests"]
    source, target = case["call"], case["continuation"]
    for req, headers, tid in ((first, client["call"], source), (follow, client["result"], target)):
        require(req["ok"] and req["id"] == headers["X-BW-Request"] == tid, "Request ID mismatch")
        require(req["route"] == headers["X-BW-Route"], "Gateway route mismatch")
        require(req["decision"] == headers["X-BW-Decision"], "Gateway decision mismatch")
    require(first["route"] == "pd-native-output" and source != target, "Invalid handoff")

    def event(kind, tid=target):
        matches = [e for e in case["events"] if e["kind"] == kind and e["tid"] in (tid, [tid])]
        require(len(matches) == 1, f"Expected one {kind} for {tid}")
        return matches[0]

    require(not event("release", source)["expired"], "Expired source ticket")
    require(event("draft_witness", source)["ok"], "Missing MTP boundary witness")
    put = event("store_put", source)
    commit = event("tier_commit", source)
    require(put["verified"] and commit["success"] and commit["current"], "Snapshot not committed")
    require(put["bytes"] == case["written"] > 0, "Archive size mismatch")
    decision = event("agent_decision")
    local = decision["local"]
    require(put["rank"] == case["rank"] == decision["rank"], "Rank changed")
    require(local == int(client["result"]["X-BW-Local"]) == follow["selected_prefix"] == case["local"],
            "Prefix length mismatch")
    require(local == put["n"] and local % 1056 == 0 and local > 0, "Invalid snapshot boundary")
    require(event("draft_import")["tokens"] == [local], "MTP prefix mismatch")
    n = follow["n"]
    require(n == case["n"] == decision["n"] and n - local == case["suffix"], "Bad token count")
    require(0 < n - local <= 1024 and local * 4 >= n * 3, "Bypass outside guard")
    require(follow["route"] == case["route"] and decision["reason"] == follow["decision"], "Route conflict")
    if mode == "active":
        require(case["route"] == "guarded-ppd" and decision["route"] == "ppd", "Expected resident bypass")
        hit = event("protected_return")
        require(hit["origin"] == source and hit["side"] == "D" and hit["matched"] == case["protected_pages"] > 0,
                "Missing protected pages")
        require(not any(e["kind"] == "store_get" for e in case["events"]), "Unnecessary read")
        detail = f"{hit['matched']} protected pages"
    else:
        require(case["route"] == "mooncake-restore" and decision["route"] == "restore", "Expected restore")
        require(event("agent_park", source)["removed"] == case["removed"] > 0, "No pages evicted")
        get, restore, gc = event("store_get"), event("agent_restore"), event("tier_gc")
        require(get["origin"] == restore["origin"] == gc["origin"] == source, "Snapshot origin mismatch")
        require(get["verified"] and restore["ok"] and case["verified"], "Unverified snapshot")
        require(put["bytes"] == get["bytes"] == gc["bytes"] == case["read"], "Readback size mismatch")
        require(put["objects"] == get["objects"] == gc["count"] == case["reclaimed"] > 0, "Object count mismatch")
        require(gc["remaining"] == case["remaining"] == 0, "Restore did not release all keys")
        detail = f"{get['bytes']:,} bytes verified, {gc['count']} objects reclaimed"
    mtp = client["spec_decode"]
    require(mtp == case["mtp"] and 0 < mtp["num_accepted_tokens"] <= mtp["num_draft_tokens"], "Bad MTP counts")
    return dict(mode=mode, route=follow["route"], prompt=n, reused=local, suffix=n-local,
                tool=name, answer=client["answer"], detail=detail, elapsed_ms=follow["elapsed_ms"],
                accepted=mtp["num_accepted_tokens"], proposed=mtp["num_draft_tokens"])


def replay(folder=EVIDENCE):
    session = json.loads((folder / "live01.json").read_bytes())
    require(session["profile"] == "interactive" and session["ready"], "Wrong deployment")
    require(session["published"] == session["released"] == 2 and not session["pending"], "Unreleased ticket")
    require(len(session["cases"]) == 2 and {c["case"] for c in session["cases"]} == {"active", "park"},
            "Incomplete evidence")
    require(len({r["id"] for c in session["cases"] for r in c["requests"]}) == 4, "Repeated request")
    return [check_case(c, json.loads((folder / f"demo_{c['case']}.json").read_bytes())) for c in session["cases"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check recorded client responses and engine events without a model.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = replay()
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("Recorded BW1000 run / live01 / lookup_ticket(73) / offline verification")
        for r in results:
            print(f"\n{r['mode']:6} -> {r['route']} -> {r['answer']}")
            print(f"  {r['prompt']} tokens = {r['reused']} reused + {r['suffix']} new | {r['detail']}")
            print(f"  Follow-up response {r['elapsed_ms']:.3f} ms | MTP accepted {r['accepted']}/{r['proposed']} over two turns")
