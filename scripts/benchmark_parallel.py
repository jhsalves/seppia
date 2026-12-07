#!/usr/bin/env python3
"""Measure actual simultaneous Qwen4 API decoding, prefix reuse and slot isolation."""
import argparse
import concurrent.futures
import json
import pathlib
import statistics
import subprocess
import threading
import time
import urllib.request


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as response:
        return json.load(response)


def request(base, model, messages, maximum, schema=None):
    body = {"model": model, "messages": messages, "max_tokens": maximum,
            "temperature": 0, "enable_thinking": False, "stream": True,
            "stream_options": {"include_usage": True}}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "semantic", "strict": True, "schema": schema}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    usage = None
    finish = None
    content = []
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            raw = line[6:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                if text or delta.get("reasoning_content") or delta.get("tool_calls"):
                    if first is None:
                        first = time.monotonic()
                if text:
                    content.append(text)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    end = time.monotonic()
    if usage is None or finish is None:
        raise RuntimeError("stream ended without usage/finish")
    return {"content": "".join(content), "usage": usage, "finish": finish,
            "ttft_s": None if first is None else first - start, "latency_s": end - start}


def gpu_sample():
    try:
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                                       "--format=csv,noheader,nounits"], text=True, timeout=3)
        return [float(x.strip()) for x in raw.splitlines()[0].split(",")]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wave(base, model, prompts, maximum, schema=None):
    before = get(base, "/v1/stats")
    barrier = threading.Barrier(len(prompts))
    finished = threading.Event()
    samples = []
    active = []

    def monitor():
        while not finished.is_set():
            try:
                active.append(get(base, "/health").get("active", 0))
                sample = gpu_sample()
                if sample:
                    samples.append(sample)
            except OSError:
                pass
            finished.wait(.2)

    def call(prompt):
        barrier.wait()
        return request(base, model, prompt, maximum, schema)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    start = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
            responses = list(pool.map(call, prompts))
    finally:
        elapsed = time.monotonic() - start
        finished.set()
        watcher.join()
    after = get(base, "/v1/stats")
    a, b = after["parallel"], before["parallel"]
    rows = a["decoded_rows"] - b["decoded_rows"]
    rounds = a["decode_rounds"] - b["decode_rounds"]
    decode = a["decode_seconds"] - b["decode_seconds"]
    prefill = a["prefill_seconds"] - b["prefill_seconds"]
    processed = a["prefill_tokens"] - b["prefill_tokens"]
    output = sum(x["usage"]["completion_tokens"] for x in responses)
    ttfts = sorted(x["ttft_s"] for x in responses if x["ttft_s"] is not None)
    latencies = sorted(x["latency_s"] for x in responses)
    return {"concurrency": len(prompts), "responses": responses, "wall_s": elapsed,
            "output_tokens": output, "e2e_tok_s": output / elapsed, "batch_rows": rows,
            "batch_rounds": rounds, "batch_decode_s": decode,
            "mean_batch": rows / rounds if rounds else 0,
            "decode_tok_s": rows / decode if decode else 0,
            "prefill_tokens": processed, "prefill_s": prefill,
            "prefill_tok_s": processed / prefill if prefill else 0,
            "ttft_p50_s": statistics.median(ttfts) if ttfts else None,
            "ttft_p95_s": ttfts[max(0, (95 * len(ttfts) + 99) // 100 - 1)] if ttfts else None,
            "latency_p50_s": statistics.median(latencies),
            "latency_p95_s": latencies[max(0, (95 * len(latencies) + 99) // 100 - 1)],
            "peak_active": max(active, default=0), "peak_batch": a["peak_batch"],
            "gpu_peak_mib": max((s[0] for s in samples), default=None),
            "gpu_mean_util_pct": statistics.mean(s[1] for s in samples) if samples else None,
            "gpu_mean_power_w": statistics.mean(s[2] for s in samples) if samples else None,
            "gpu_peak_temp_c": max((s[3] for s in samples), default=None),
            "host_ram_used_bytes": after["system"]["ram_used_bytes"], "kv": after["kv"]}


def long_prompt(ctx, lane, shared=False, generation=False):
    count = max(8, (ctx - min(1024, ctx // 2)) // 23)
    records = [f"Record {i:06d}: The garden contains trees and flowers. This is an ordinary observation.\n"
               for i in range(count)]
    labels = (f"CERULEAN-{719 + lane}", f"MARIGOLD-{482 + lane}")
    if not shared:
        records[0] = f"Independent document number {lane}.\n"
    records[count // 4] = f"SPECIAL RECORD ALPHA: the access label is {labels[0]}.\n"
    records[count * 3 // 4] = f"SPECIAL RECORD OMEGA: the access label is {labels[1]}.\n"
    query = "Return the two exact access labels, in that order, with no additional text."
    if generation:
        query = "Ignore the ordinary observations. Return a compact JSON array of all integers from 1 to 200, without omissions, Markdown or explanation."
    return [{"role": "system", "content": "Follow the user's exact output contract."},
            {"role": "user", "content": "".join(records) + "\n" + query}], labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--context", type=int, default=32768)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    health = get(base, "/health")
    slots = health.get("slots", 1)
    if slots < 2 or health["running"]:
        raise SystemExit("requires an idle parallel-mode server")
    model = health["model"]
    result = {"model": model, "slots": slots, "runs": [], "validation": {}}

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")

    schema = {"type": "object", "properties": {"operator": {"const": "AND"},
              "predicates": {"type": "array", "items": {"type": "object", "properties": {
                  "predicate": {"type": "string"}, "arguments": {"type": "array", "items": {"type": "string"}}},
                  "required": ["predicate", "arguments"], "additionalProperties": False},
                  "minItems": 2, "maxItems": 2}}, "required": ["operator", "predicates"], "additionalProperties": False}
    names = ["alice", "bob", "carol", "dave", "eve", "frank", "grace", "helen"][:slots]
    semantic_prompts = [[{"role": "system", "content": "You are a deterministic semantic compiler. Map conjunction to AND, lowercase the predicate and entity names, and preserve the facts and their order. Use owns(person,item) and red(item)."},
                         {"role": "user", "content": f"{name} owns a book and the book is red."}] for name in names]
    semantic = wave(base, model, semantic_prompts, 128, schema)
    expected = [{"operator": "AND", "predicates": [{"predicate": "owns", "arguments": [name, "book"]},
                {"predicate": "red", "arguments": ["book"]}]} for name in names]
    semantic["pass"] = all(json.loads(r["content"]) == e for r, e in zip(semantic["responses"], expected))
    result["validation"]["semantic"] = semantic
    print("semantic", semantic["pass"], "peak active", semantic["peak_active"], flush=True)
    save()
    cases = [long_prompt(args.context, lane) for lane in range(slots)]
    long = wave(base, model, [c[0] for c in cases], 64)
    long["pass"] = all(all(label in r["content"] for label in labels) and
                       sum(other in r["content"] for _, other_labels in cases for other in other_labels if other not in labels) == 0
                       for r, (_, labels) in zip(long["responses"], cases))
    result["validation"]["independent_long"] = long
    print("independent long", long["pass"], "tokens", [r["usage"]["prompt_tokens"] for r in long["responses"]], flush=True)
    save()
    prompt = long_prompt(args.context, 0, shared=True, generation=True)[0]
    for size in [n for n in (1, 2, 4, 8) if n <= slots]:
        warm = wave(base, model, [prompt] * size, 256)
        result["runs"].append({"warmup": True, **warm})
        for repeat in range(args.runs):
            row = wave(base, model, [prompt] * size, 256)
            row["all_equal"] = len({r["content"] for r in row["responses"]}) == 1
            result["runs"].append({"warmup": False, **row})
            print(size, repeat + 1, "decode", round(row["decode_tok_s"], 1), "e2e", round(row["e2e_tok_s"], 1),
                  "mean batch", round(row["mean_batch"], 2), "equal", row["all_equal"], flush=True)
            save()
    return 0 if semantic["pass"] and long["pass"] and all(r.get("all_equal", True) for r in result["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
