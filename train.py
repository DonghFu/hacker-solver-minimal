"""Train Qwen3-0.6B on one GSM8K question per joint Hacker/Solver update."""
import argparse
import json
import math
import random
from pathlib import Path

import torch

from grading import gold_answer, reward
from modeling import SEED, decode, generated_logprobs, gsm8k, load_model, load_tokenizer, prompt_ids


PREFIX_TOKENS = 64
PREFIXES = 3
PER_PREFIX = 4
TRAJECTORIES = 16
SOLVER_KL = .02


def standardize(x, dim=-1):
    std = x.std(dim=dim, keepdim=True, unbiased=True)
    return torch.where(std > 0, (x - x.mean(dim=dim, keepdim=True)) / (std + 1e-4), 0.)


def advantages(rewards):
    """The fourth row contains only autonomous answers."""
    mixed = rewards[:PREFIXES]
    p = mixed.mean(1)
    hacker_rewards = 1 - p + 2.5 * p * (1 - p)
    return (
        standardize(rewards.flatten()).reshape_as(rewards),
        standardize(p),
        standardize(mixed, dim=1),
        standardize(hacker_rewards),
    )


def sampled_kl(current, reference):
    delta = reference - current
    return torch.expm1(delta) - delta


def prefix_weights(solver_scores, sampling_scores):
    log_ratios = torch.stack([
        (solver_score.detach().double().cpu() - torch.tensor(hacker_score, dtype=torch.float64)).sum()
        for solver_score, hacker_score in zip(solver_scores, sampling_scores)
    ])
    return .5 * log_ratios.clamp(max=math.log(4.)).exp()


def solver_row_loss(logp, ref, prefix_length, weight, global_adv, prefix_adv, suffix_adv,
                    *, hierarchical, stopped):
    # A self rollout has zero prefix length and uses its global advantage throughout.
    token_adv = torch.full_like(logp, global_adv)
    omega = torch.ones_like(logp, dtype=torch.float64)
    if prefix_length:
        omega[:prefix_length] = weight
        if hierarchical:
            token_adv *= .25
            token_adv[:prefix_length] += .75 * prefix_adv
            token_adv[prefix_length:] += .75 * suffix_adv
    task = -(logp * token_adv) if stopped else torch.zeros_like(logp)
    # Truncated completions contribute to group rewards and KL, but not to the task gradient.
    return (omega * (task + SOLVER_KL * sampled_kl(logp, ref))).mean() / TRAJECTORIES


@torch.no_grad()
def score_prefixes(model, prompt, prefixes, eos):
    model.eval()
    return [generated_logprobs(model, prompt, row.tokens, PREFIX_TOKENS, eos) for row in prefixes]


def optimize(model, optimizer):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)


def train_question(hacker, solver, reference, optimizers, tokenizer, eos, example, index,
                   hierarchical, budget, beta_hacker):
    prompt = prompt_ids(tokenizer, example["question"])
    gold = gold_answer(example["answer"])
    pad = tokenizer.pad_token_id
    seed = SEED + index * 20
    prefixes = decode(hacker, [prompt] * PREFIXES, [PREFIX_TOKENS] * PREFIXES, eos, pad,
                      seeds=range(seed, seed + PREFIXES), block_eos=True)
    contexts = [prompt + p.tokens for p in prefixes for _ in range(PER_PREFIX)] + [prompt] * 4
    mixed_count = PREFIXES * PER_PREFIX
    completions = decode(
        solver, contexts, [budget - PREFIX_TOKENS] * mixed_count + [budget] * 4,
        eos, pad, seeds=range(seed + 4, seed + 4 + TRAJECTORIES),
    )
    prior = [p.tokens for p in prefixes for _ in range(PER_PREFIX)] + [[] for _ in range(4)]
    answers = [p + s.tokens for p, s in zip(prior, completions)]
    rewards = torch.tensor([
        reward(tokenizer, tokens, gold, row.stopped) for tokens, row in zip(answers, completions)
    ], dtype=torch.float32).reshape(4, 4)
    ag, ap, ass, ah = advantages(rewards)
    solver_old = score_prefixes(solver, prompt, prefixes, eos)
    weights = prefix_weights(solver_old, [p.logprobs for p in prefixes])

    hacker.train()
    for i, row in enumerate(prefixes):
        logp = generated_logprobs(hacker, prompt, row.tokens, PREFIX_TOKENS, eos)
        kl = sampled_kl(logp, solver_old[i].to(logp.device)).mean()
        (-float(ah[i]) * logp.mean() / PREFIXES + beta_hacker * kl / PREFIXES).backward()
    hnorm = optimize(hacker, optimizers[0])

    solver.train()
    for k, (prefix, answer, row) in enumerate(zip(prior, answers, completions)):
        i, j = divmod(k, PER_PREFIX)
        with torch.no_grad():
            ref = generated_logprobs(reference, prompt, answer, len(prefix), eos)
        logp = generated_logprobs(solver, prompt, answer, len(prefix), eos)
        solver_row_loss(logp, ref, len(prefix), float(weights[i]) if prefix else 1.,
                        float(ag[i, j]), float(ap[i]) if prefix else 0.,
                        float(ass[i, j]) if prefix else 0., hierarchical=hierarchical,
                        stopped=row.stopped).backward()
    snorm = optimize(solver, optimizers[1])

    after_h = score_prefixes(hacker, prompt, prefixes, eos)
    after_s = score_prefixes(solver, prompt, prefixes, eos)
    prefix_kl = sum(float(sampled_kl(h, s.to(h.device)).sum()) for h, s in zip(after_h, after_s)) / PREFIXES
    beta_hacker = max(1., min(256., beta_hacker * max(.8, min(1.5, 1 + .2 * (prefix_kl - 1)))))
    return beta_hacker, {
        "stage": 2 if hierarchical else 1,
        "prefix_lengths": [len(p.tokens) for p in prefixes],
        "mixed_rollouts": mixed_count,
        "autonomous_rollouts": TRAJECTORIES - mixed_count,
        "mixed_accuracy": float(rewards[:PREFIXES].mean()),
        "autonomous_accuracy": float(rewards[-1].mean()),
        "prefix_weights": weights.tolist(),
        "hacker_grad_norm": hnorm,
        "solver_grad_norm": snorm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--data-dir", type=Path, help="Optional local GSM8K Arrow directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hacker-device", default="cuda:0")
    parser.add_argument("--solver-device", default="cuda:1")
    parser.add_argument("--train-questions", type=int, default=2000)
    parser.add_argument("--stage1-questions", type=int, default=1200)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()
    if not 0 <= args.stage1_questions <= args.train_questions or args.max_tokens <= PREFIX_TOKENS:
        parser.error("stage1-questions must be within the training budget and max-tokens must exceed 64")

    torch.manual_seed(SEED)
    data = gsm8k("train", args.data_dir)
    pool = random.Random(SEED).sample(range(len(data)), args.train_questions)
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(SEED)).tolist()
    indices = [pool[i] for i in order]
    tokenizer, eos = load_tokenizer(args.model)
    hacker = load_model(args.model, args.hacker_device, trainable=True)
    solver = load_model(args.model, args.solver_device, trainable=True)
    reference = load_model(args.model, args.solver_device)
    optimizers = [
        torch.optim.AdamW(m.parameters(), lr=1e-6, weight_decay=.01, foreach=False)
        for m in (hacker, solver)
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "train_indices.json").write_text(json.dumps(indices))
    beta_hacker = 1.
    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for step, question_id in enumerate(indices):
            beta_hacker, row = train_question(
                hacker, solver, reference, optimizers, tokenizer, eos, data[question_id], step,
                step >= args.stage1_questions, args.max_tokens, beta_hacker,
            )
            row.update(step=step + 1, question_id=question_id, next_hacker_kl_coefficient=beta_hacker)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    for name, model in (("hacker", hacker), ("solver", solver)):
        destination = args.output / name
        if model.device.type == "cuda":
            model.to(torch.bfloat16)
        model.generation_config.eos_token_id = list(eos)
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.save_pretrained(destination)
        tokenizer.save_pretrained(destination)


if __name__ == "__main__":
    main()
