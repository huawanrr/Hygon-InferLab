from copy import deepcopy


def _first(p, request):
    choice, = p["choices"]
    content = choice["message"]["content"]
    if not content or "\ufffd" in content or len(choice.get("token_ids") or []) != 1:
        raise ValueError("Expected one complete, visible first token")
    if request.get("logprobs") and len((choice.get("logprobs") or {}).get("content") or []) != 1:
        raise ValueError("Missing logprobs for first token")
    return choice, content


def _clean(data, request):
    result = deepcopy({k: v for k, v in data.items()
                       if k not in ("kv_transfer_params", "prompt_token_ids")})
    for choice in result.get("choices", []):
        choice.pop("kv_transfer_params", None)
        if not request.get("return_token_ids"):
            choice.pop("token_ids", None)
        if not request.get("logprobs"):
            choice["logprobs"] = None
    return result


def _adjust(result):
    usage = result.get("usage")
    if usage is not None:
        usage["prompt_tokens"] -= 1
        usage["completion_tokens"] += 1
        details = usage.get("prompt_tokens_details") or {}
        if details.get("cached_tokens") is not None:
            details["cached_tokens"] = min(details["cached_tokens"], usage["prompt_tokens"])
    return result


def merge(p, d, request):
    first, content = _first(p, request)
    result = _adjust(_clean(d, request))
    choice, = result["choices"]
    message = choice["message"]
    message["content"] = content + (message.get("content") or "")
    if request.get("return_token_ids"):
        choice["token_ids"] = first["token_ids"] + (choice.get("token_ids") or [])
        if p.get("prompt_token_ids") is not None:
            result["prompt_token_ids"] = list(p["prompt_token_ids"])
    if request.get("logprobs"):
        logprobs = choice.get("logprobs") or {}
        logprobs["content"] = deepcopy(first["logprobs"]["content"]) + (logprobs.get("content") or [])
        choice["logprobs"] = logprobs
    return result


def begin(p, request, rid):
    first, content = _first(p, request)
    choice = dict(index=0, delta=dict(role="assistant", content=content), finish_reason=None,
                  logprobs=deepcopy(first["logprobs"]) if request.get("logprobs") else None)
    result = dict(id=rid, object="chat.completion.chunk", created=p["created"],
                  model=p["model"], choices=[choice])
    if request.get("return_token_ids"):
        choice["token_ids"] = list(first["token_ids"])
        if p.get("prompt_token_ids") is not None:
            result["prompt_token_ids"] = list(p["prompt_token_ids"])
    opts = request.get("stream_options") or {}
    if opts.get("include_usage"):
        result["usage"] = deepcopy(p.get("usage")) if opts.get("continuous_usage_stats") else None
    return result


def follow(chunk, request, rid):
    result = _adjust(_clean(chunk, request))
    if "error" in result:
        return result
    result["id"] = rid
    kept = []
    for choice in result["choices"]:
        delta = choice.get("delta") or {}
        delta.pop("role", None)
        choice["delta"] = delta
        if (any(delta.values()) or choice.get("finish_reason") is not None
                or choice.get("stop_reason") is not None or choice.get("token_ids")
                or (choice.get("logprobs") or {}).get("content")):
            kept.append(choice)
    result["choices"] = kept
    return result if kept or result.get("usage") is not None else None
