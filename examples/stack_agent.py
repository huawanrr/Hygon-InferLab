import argparse
import json
import urllib.request
import uuid


def run(park=False):
    session=uuid.uuid4().hex
    origin="http://127.0.0.1:8102"
    messages=[dict(role="system",content="Use the available tools. Ignore the padding below.\n"+" log"*3050),
              dict(role="user",content="Call lookup_ticket for ticket 73 now. After the tool replies, output only its status.")]
    tool=dict(type="function",function=dict(name="lookup_ticket",description="Read the status of one ticket by number",
         parameters=dict(type="object",properties={"ticket":{"type":"integer"}},required=["ticket"],additionalProperties=False)))
    def ask(mode):
        body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=96,chat_template_kwargs=dict(enable_thinking=False),
                  cache_salt=session,messages=messages,tools=[tool],tool_choice="auto")
        req=urllib.request.Request(origin+"/v1/chat/completions",data=json.dumps(body).encode(),
            headers={"Content-Type":"application/json","X-Session":session,"X-BW-Cache":mode})
        with urllib.request.urlopen(req,timeout=120) as response:
            data=json.load(response)
            h=response.headers
            print(json.dumps({k:h[k] for k in ("X-BW-Request","X-BW-Stack","X-BW-Route","X-BW-Decision",
                                                "X-BW-Local","X-BW-Archive") if k in h}))
            return data["choices"][0]["message"]
    first=ask("park" if park else "auto")
    call,=first["tool_calls"]
    fn=call["function"]
    if fn["name"]!="lookup_ticket" or json.loads(fn["arguments"])!={"ticket":73}:
        raise ValueError("Unexpected tool request")
    print(fn["name"],fn["arguments"])
    messages.append(dict(role="assistant",content="",tool_calls=[dict(id=call["id"],type="function",function=fn)]))
    messages.append(dict(role="tool",tool_call_id=call["id"],content=json.dumps({"status":"COBALT27"},separators=(",",":"))))
    answer=ask("wake" if park else "auto")["content"]
    if answer.strip()!="COBALT27":raise ValueError("Unexpected tool result")
    print(answer)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--park",action="store_true")
    run(parser.parse_args().park)
