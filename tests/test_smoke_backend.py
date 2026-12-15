"""Optional CPU integration check using a tiny randomly initialized model."""

import json
import sys
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "autodl_starter"))
from smoke_backend import ARMS, SAMPLE, check_run, handler, verify


class SmokeTest(unittest.TestCase):
    def test_incomplete_training_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "trainer_state.json").write_text('{"global_step": 9}', encoding="utf8")
            (folder / "adapter_config.json").write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                check_run(folder)

    def test_cpu_reload_and_routes(self):
        try:
            import torch
            from peft import LoraConfig, PeftModel, get_peft_model
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("Optional torch/transformers/peft test")
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cfg = Qwen2Config(vocab_size=16, hidden_size=32, num_hidden_layers=1,
                          intermediate_size=48, num_attention_heads=2, num_key_value_heads=2,
                          bos_token_id=1, eos_token_id=2, pad_token_id=0)
        core = Qwen2ForCausalLM(cfg)
        raw = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "hello": 3}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]",
                                      unk_token="[UNK]", eos_token="[EOS]")
        tok.chat_template = "{{ messages[-1]['content'] }} hello"
        lora = LoraConfig(r=16, lora_alpha=16, target_modules=["v_proj"], task_type="CAUSAL_LM")
        with tempfile.TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "base", Path(tmp) / "adapter"
            core.save_pretrained(base)
            model = get_peft_model(core, lora)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
            x = torch.tensor([[1, 3, 1, 3]])
            history = []
            for _ in range(10):
                opt.zero_grad()
                loss = model(x, labels=x).loss
                loss.backward()
                opt.step()
                history.append({"loss": loss.item()})
            model.save_pretrained(out, save_embedding_layers=False)
            state = {"global_step": 10, "max_steps": 10, "log_history": history}
            (out / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
            check_run(out)
            reloaded = PeftModel.from_pretrained(Qwen2ForCausalLM.from_pretrained(base), out).eval()
            self.assertGreater(verify(tok, reloaded), 0)
            with HTTPServer(("127.0.0.1", 0), handler(tok, reloaded)) as api:
                worker = threading.Thread(target=api.serve_forever, daemon=True)
                worker.start()
                try:
                    url = f"http://127.0.0.1:{api.server_port}/v1"
                    with urlopen(url + "/models", timeout=10) as res:
                        self.assertEqual([item["id"] for item in json.load(res)["data"]], list(ARMS))
                    for arm in ARMS:
                        body = {"model": arm, "messages": SAMPLE, "max_tokens": 3}
                        req = Request(url + "/chat/completions", data=json.dumps(body).encode())
                        with urlopen(req, timeout=10) as res:
                            self.assertEqual(json.load(res)["model"], arm)
                    with self.assertRaises(HTTPError) as caught:
                        urlopen(url + "/chat/completions", data=b'{"model":"charls-full"}', timeout=10)
                    self.assertEqual(caught.exception.code, 400)
                finally:
                    api.shutdown()
                    worker.join(5)
