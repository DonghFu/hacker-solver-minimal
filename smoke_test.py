"""Offline CPU smoke test for both phases, final exports, and evaluation."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from train import advantages, prefix_weights, solver_row_loss


def check_loss():
    r = torch.tensor([[1., 0., 1., 0.], [0., 0., 0., 0.], [1., 0., 0., 0.], [1., 1., 1., 1.]])
    ag, ap, suffix, ah = advantages(r)
    torch.testing.assert_close(ag.mean(), torch.tensor(0.), atol=1e-6, rtol=0)
    torch.testing.assert_close(ag.std(), torch.tensor(1.), atol=.001, rtol=0)
    torch.testing.assert_close(suffix[1], torch.zeros(4))
    assert ap[0] > ap[2] > ap[1] and ah[2] > ah[0] > ah[1]
    weights = prefix_weights([torch.zeros(1)] * 3, [[2.], [0.], [-10.]])
    torch.testing.assert_close(weights, torch.tensor([.5 * torch.exp(torch.tensor(-2.)), .5, 2.],
                                                     dtype=torch.float64))
    for hierarchical in (False, True):
        lp = torch.zeros(2, requires_grad=True)
        solver_row_loss(lp, torch.zeros_like(lp), 1, .5, 1., -1., 1.,
                        hierarchical=hierarchical, stopped=True).backward()
        want_prefix = .25 if hierarchical else -.5
        torch.testing.assert_close(lp.grad, torch.tensor([want_prefix, -1.]) / 32)
    lp = torch.zeros(2, requires_grad=True)
    solver_row_loss(lp, torch.ones(2), 0, 1., 1., 0., 0.,
                    hierarchical=True, stopped=False).backward()
    assert (lp.grad < 0).all()  # Even when truncated, the sampled KL still contributes.


def make_fixture(root):
    model_path = root / "base"
    entries = ["<pad>", "<eos>", "<unk>", "<think>", "</think>", "2", "4", "####", "plus"]
    backend = Tokenizer(WordLevel({v: i for i, v in enumerate(entries)}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>",
        additional_special_tokens=["<think>", "</think>"],
        chat_template="{{ messages[0]['content'] + ' ' }}{% if add_generation_prompt %}<think> </think>{% endif %}",
    )
    torch.manual_seed(4)
    config = Qwen3Config(
        vocab_size=len(entries), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=256,
        eos_token_id=1, pad_token_id=0,
    )
    Qwen3ForCausalLM(config).save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    data_path = root / "data"
    data_path.mkdir()
    for split in ("train", "test"):
        source = root / split
        Dataset.from_dict({"question": ["2 plus 2?", "4 plus 0?"], "answer": ["#### 4", "#### 4"]}).save_to_disk(source)
        shutil.copyfile(next(source.glob("*.arrow")), data_path / f"gsm8k-{split}.arrow")
    return model_path, data_path


def main():
    check_loss()
    code_dir = Path(__file__).resolve().parent
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        model, data = make_fixture(root)
        run = root / "run"
        evaluation = root / "evaluation"
        subprocess.run(
            [sys.executable, str(code_dir / "train.py"), "--model", str(model), "--data-dir", str(data),
             "--output", str(run), "--hacker-device", "cpu", "--solver-device", "cpu",
             "--train-questions", "2", "--stage1-questions", "1", "--max-tokens", "66"],
            env=env, check=True,
        )
        log = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        assert [row["stage"] for row in log] == [1, 2]
        assert all(x["prefix_lengths"] == [64, 64, 64] and x["mixed_rollouts"] == 12
                   and x["autonomous_rollouts"] == 4 for x in log)
        assert all((run / role / "model.safetensors").is_file() for role in ("hacker", "solver"))
        subprocess.run(
            [sys.executable, str(code_dir / "evaluate.py"), "--model", str(run / "solver"),
             "--data-dir", str(data), "--output", str(evaluation), "--backend", "hf",
             "--device", "cpu", "--max-tokens", "8"],
            env=env, check=True,
        )
        rows = [json.loads(line) for line in (evaluation / "results.jsonl").read_text().splitlines()]
        summary = json.loads((evaluation / "summary.json").read_text())
        assert len(rows) == summary["total"] == 2 and sum(r["correct"] for r in rows) == summary["correct"]
    print("PASS: loss, phases 1/2, 12+4 rollout layout, export/reload, and GSM8K evaluation.")


if __name__ == "__main__":
    main()
