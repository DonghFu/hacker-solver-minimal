"""Shared GSM8K input, Qwen3 token protocol, and HF decoding."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig


PROMPT_SUFFIX = "\nSolve step by step. End with exactly: #### <numeric answer>."
SEED = 42


def gsm8k(split, data_dir=None):
    if data_dir:
        return Dataset.from_file(str(Path(data_dir) / f"gsm8k-{split}.arrow"))
    return load_dataset("openai/gsm8k", "main", split=split)


def load_tokenizer(model):
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    generation = GenerationConfig.from_pretrained(model)
    config = AutoConfig.from_pretrained(model)
    eos = []
    for value in (generation.eos_token_id, config.eos_token_id, tokenizer.eos_token_id):
        eos.extend(value if isinstance(value, list) else [value] if value is not None else [])
    return tokenizer, tuple(dict.fromkeys(eos))


def prompt_ids(tokenizer, question):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question + PROMPT_SUFFIX}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    return tokenizer.encode(prompt, add_special_tokens=False)


def load_model(model, device, *, trainable=False):
    dtype = torch.float32 if trainable or torch.device(device).type == "cpu" else torch.bfloat16
    policy = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, attn_implementation="sdpa")
    policy.to(device)
    if trainable:
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        policy.eval().requires_grad_(False)
    return policy


def amp(model):
    if model.device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@dataclass
class Rollout:
    tokens: list[int]
    logprobs: list[float]
    stopped: bool


@torch.inference_mode()
def decode(model, prompts, budgets, eos, pad, *, seeds=None, block_eos=False):
    """Temperature 1 sampling with per-row seeds, or greedy when seeds is None."""
    was_training = model.training
    model.eval()
    device = model.device
    width = max(map(len, prompts))
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=device)
    attention = torch.tensor(
        [[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device
    )
    rngs = [torch.Generator(device=device).manual_seed(s) for s in seeds] if seeds else []
    rows = [Rollout([], [], False) for _ in prompts]
    active = [True] * len(prompts)
    past = None
    with amp(model):
        for _ in range(max(budgets)):
            positions = (attention.cumsum(-1) - 1).clamp_min(0)
            result = model(
                input_ids=ids, attention_mask=attention, position_ids=positions[:, -ids.shape[1]:],
                past_key_values=past, logits_to_keep=1, use_cache=True,
            )
            past = result.past_key_values
            logits = result.logits[:, -1].float()
            if block_eos:
                logits[:, list(eos)] = -torch.inf
            logp = logits.log_softmax(-1)
            if rngs:
                probs = logp.exp()
                next_ids = torch.stack([
                    torch.multinomial(probs[i], 1, generator=rngs[i])[0] if enabled
                    else ids.new_tensor(pad) for i, enabled in enumerate(active)
                ])
            else:
                next_ids = logp.argmax(-1)
            selected = logp.gather(1, next_ids[:, None]).squeeze(1)
            for i, (token, score) in enumerate(zip(next_ids.tolist(), selected.tolist())):
                if active[i]:
                    rows[i].tokens.append(token)
                    rows[i].logprobs.append(score)
                    rows[i].stopped = token in eos
                    active[i] = not (rows[i].stopped or len(rows[i].tokens) == budgets[i])
            if not any(active):
                break
            mask = torch.tensor(active, device=device)
            attention = torch.cat((attention, mask[:, None].long()), dim=1)
            ids = torch.where(mask, next_ids, pad)[:, None]
    model.train(was_training)
    return rows


def generated_logprobs(model, prompt, completion, prefix_length, eos):
    """Teacher forcing only scores the actual generated token positions."""
    ids = torch.tensor([prompt + completion[:-1]], device=model.device)
    targets = torch.tensor(completion, device=model.device)
    with amp(model):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(completion)).logits[0].float()
    if prefix_length:
        logits[:prefix_length, list(eos)] = -torch.inf
    return logits.gather(1, targets[:, None]).squeeze(1) - logits.logsumexp(-1)
