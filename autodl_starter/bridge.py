"""Export blinded packets for an authorized n8n workflow or probe a local vLLM with fiction."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from panel import DOMAINS, dumps, prompt, valid
from prepare import read_jsonl, unique


def packet(case, domain, model, run):
    if set(case) != {"case_id", "profile"} or not isinstance(case["profile"], str):
        raise ValueError("Only blind profile rows can enter the bridge")
    user = prompt(domain) + "\n" + case["profile"]
    key = dumps([run, case["case_id"], model, domain])
    return {"case_id": case["case_id"], "condition": model, "domain": domain, "memory_key": key,
            "body": {"model": model, "messages": [{"role": "user", "content": user}],
                     "temperature": 0, "max_tokens": 512, "stream": False}}


def export(blind, out, run):
    seen = set()
    with out.open("x", encoding="utf-8") as target:
        for case in read_jsonl(blind):
            if not case["case_id"] or case["case_id"] in seen:
                raise ValueError("Missing or duplicate case")
            seen.add(case["case_id"])
            for domain in DOMAINS:
                for arm in ("charls-base", "charls-full"):
                    target.write(dumps(packet(case, domain, arm, run)) + "\n")
    if not seen:
        raise ValueError("No cases")
    print(f"Exported {len(seen) * 10} requests. No model was called.")


def probe(adapter):
    base = "http://127.0.0.1:8000/v1"
    with urlopen(base + "/models", timeout=20) as response:
        names = {x["id"] for x in json.load(response)["data"]}
    models = ("charls-base", adapter)
    if not names.issuperset(models):
        raise ValueError("Requested model aliases missing")
    case = {"case_id": "fiction", "profile": "虚构访谈对象，72岁，与家人同住。"}
    for model in models:
        body = packet(case, "pain", model, "probe")["body"]
        req = Request(base + "/chat/completions", data=dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as res:
            result = json.load(res)
        if result.get("model") != model:
            raise ValueError("Unexpected model in server response")
        try:
            value = json.loads(result["choices"][0]["message"]["content"], object_pairs_hook=unique)
            ok = isinstance(value, dict) and valid("pain", value.get("answers"))
        except (ValueError, KeyError, IndexError, TypeError):
            ok = False
        print(model, "route=ok", f"pain_format={ok}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="command", required=True)
    check = modes.add_parser("probe")
    check.add_argument("--adapter", choices=["charls-smoke", "charls-full"], required=True)
    make = modes.add_parser("export")
    make.add_argument("--blind", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--run", required=True)
    args = cli.parse_args()
    if args.command == "probe":
        probe(args.adapter)
    else:
        export(args.blind, args.out, args.run)
