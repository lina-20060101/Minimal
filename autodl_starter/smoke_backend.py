"""Check a synthetic QLoRA run and optionally expose two local, test-only routes."""

import argparse
import json
import math
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from panel import dumps, prompt

ARMS = ("charls-base", "charls-smoke")
SAMPLE = [{"role": "user", "content": prompt("pain") + "\n虚构人物，70岁，与家人同住。"}]


def check_run(folder):
    state = json.loads((folder / "trainer_state.json").read_text(encoding="utf-8"))
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    if state["global_step"] != 10 or state.get("max_steps") != 10:
        raise ValueError("Expected 10 completed optimizer steps")
    losses = [r["loss"] for r in state["log_history"] if "loss" in r]
    if len(losses) != 10 or not all(math.isfinite(x) for x in losses) or max(losses) <= 0:
        raise ValueError("Expected 10 finite step losses")
    if config["peft_type"] != "LORA" or config["r"] != 16 or config["lora_alpha"] != 16:
        raise ValueError("Unexpected adapter config")
    if not (folder / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("Missing saved adapter")
    print(f"10 steps | first loss {losses[0]:.5g} | last loss {losses[-1]:.5g}")


def load_model(base, folder):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    core = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    ).to("cuda:0")
    model = PeftModel.from_pretrained(core, str(folder), is_trainable=False,
                                      local_files_only=True).eval()
    return tok, model


def encode(tok, model, messages, budget):
    batch = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt", return_dict=True)
    # Qwen2 has no token-type embeddings. Generic fast tokenizers can emit these.
    batch.pop("token_type_ids", None)
    if batch["input_ids"].shape[1] + budget > 4096:
        raise ValueError("Context budget exceeded")
    return batch.to(model.device)


def verify(tok, model):
    import torch
    batch = encode(tok, model, SAMPLE, 1)
    with torch.inference_mode():
        with model.disable_adapter():
            before = model(**batch, use_cache=False).logits[:, -1].float()
        after = model(**batch, use_cache=False).logits[:, -1].float()
    delta = (after - before).abs().max().item()
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("No finite, measurable adapter effect on the fixed probe")
    print(f"ADAPTER_RELOAD_OK | max logit delta {delta:.6g}")
    return delta


def complete(tok, model, body):
    import torch
    from transformers import GenerationConfig
    if not isinstance(body, dict) or body.get("model") not in ARMS:
        raise ValueError("Only charls-base and charls-smoke are available")
    if body.get("stream", False) is not False or body.get("temperature", 0) != 0:
        raise ValueError("Use stream=false and temperature=0")
    messages, budget = body.get("messages"), body.get("max_tokens", 128)
    if type(budget) is not int or not 1 <= budget <= 512:
        raise ValueError("Choose 1 to 512 output tokens")
    if not isinstance(messages, list) or not messages or not all(
        isinstance(m, dict) and m.get("role") in ("user", "system", "assistant")
        and isinstance(m.get("content"), str) for m in messages
    ):
        raise ValueError("Expected a nonempty array of text chat messages")
    if messages[-1]["role"] != "user":
        raise ValueError("End the conversation with a user message")
    batch = encode(tok, model, messages, budget)
    cfg = GenerationConfig(max_new_tokens=budget, do_sample=False, pad_token_id=tok.pad_token_id,
                           eos_token_id=model.generation_config.eos_token_id)
    route = model.disable_adapter() if body["model"] == ARMS[0] else nullcontext()
    with torch.inference_mode(), route:
        ids = model.generate(**batch, generation_config=cfg)
    out = ids[0, batch["input_ids"].shape[1]:]
    reply = tok.decode(out, skip_special_tokens=True).strip()
    return {"model": body["model"], "choices": [{"index": 0, "message": {
        "role": "assistant", "content": reply}, "finish_reason": "length" if len(out) == budget else "stop"}]}


def handler(tok, model):
    class LocalHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, value):
            data = dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/v1/models":
                return self.respond(404, {})
            self.respond(200, {"object": "list", "data": [{"id": arm, "object": "model"} for arm in ARMS]})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.respond(404, {})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 65536:
                    raise ValueError("Invalid body length")
                answer = complete(tok, model, json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, KeyError):
                return self.respond(400, {"error": "Check request, route and token budget"})
            except RuntimeError:
                return self.respond(500, {"error": "Model inference failed"})
            self.respond(200, answer)
    return LocalHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=["check", "verify", "serve"])
    args = parser.parse_args()
    check_run(args.folder)
    tok, model = load_model(args.base, args.folder)
    verify(tok, model)
    if args.mode == "serve":
        # Serial execution prevents simultaneous changes to the active adapter.
        with HTTPServer(("127.0.0.1", 8000), handler(tok, model)) as server:
            print("SMOKE_API_READY | http://127.0.0.1:8000/v1 | synthetic tests only", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("Stopped")
    elif args.mode == "verify":
        print("QLORA_SMOKE_OK | previously saved run")


if __name__ == "__main__":
    main()
