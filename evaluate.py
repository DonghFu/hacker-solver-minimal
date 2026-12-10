"""Evaluate the trained Solver alone on the official GSM8K test split."""
import argparse
import json
from pathlib import Path

from grading import answer_region, gold_answer, numeric_label
from modeling import SEED, decode, gsm8k, load_model, load_tokenizer, prompt_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Saved Solver model directory")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--device", default="cuda:0", help="HF device; set CUDA_VISIBLE_DEVICES for vLLM")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="Evaluate a subset for a smoke test")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("generation, batch, and optional subset sizes must be positive")

    data = gsm8k("test", args.data_dir)
    if args.limit is not None:
        data = data.select(range(min(args.limit, len(data))))
    tokenizer, eos = load_tokenizer(args.model)
    if args.backend == "vllm":
        from vllm import LLM, SamplingParams

        model = LLM(
            model=args.model, dtype="bfloat16", enforce_eager=True, generation_config="vllm",
            max_model_len=args.max_tokens + 1024, max_num_seqs=args.batch_size,
            gpu_memory_utilization=.10, kv_cache_memory_bytes=4 * 1024**3, seed=SEED,
            hf_overrides={"eos_token_id": list(eos), "pad_token_id": tokenizer.pad_token_id,
                          "bos_token_id": tokenizer.bos_token_id},
        )
        sampling = SamplingParams(
            temperature=0, top_p=1, n=1, max_tokens=args.max_tokens, seed=SEED,
            stop_token_ids=list(eos),
        )
    else:
        model = load_model(args.model, args.device)

    args.output.mkdir(parents=True, exist_ok=False)
    correct = truncated = 0
    with (args.output / "results.jsonl").open("w", encoding="utf-8") as file:
        for start in range(0, len(data), args.batch_size):
            examples = data[start:start + args.batch_size]
            prompts = [prompt_ids(tokenizer, question) for question in examples["question"]]
            if args.backend == "vllm":
                outputs = model.generate(
                    [{"prompt_token_ids": p} for p in prompts], sampling, use_tqdm=False
                )
                generations = [(list(row.outputs[0].token_ids), row.outputs[0].finish_reason == "stop")
                               for row in outputs]
            else:
                rows = decode(model, prompts, [args.max_tokens] * len(prompts), eos, tokenizer.pad_token_id)
                generations = [(row.tokens, row.stopped) for row in rows]
            for index, (reference, (tokens, stopped)) in enumerate(zip(examples["answer"], generations), start):
                gold = gold_answer(reference)
                answer, label = numeric_label(answer_region(tokenizer, tokens), gold, stopped)
                correct += label
                truncated += not stopped
                row = dict(test_index=index, gold_answer=gold, extracted_answer=answer, correct=label,
                           finish_reason="stop" if stopped else "length", output_tokens=len(tokens),
                           output=tokenizer.decode(tokens, skip_special_tokens=True))
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
    summary = dict(total=len(data), correct=correct, accuracy_percent=100 * correct / len(data),
                   truncated=truncated, backend=args.backend, max_tokens=args.max_tokens)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
