"""Inspect KV-cache behavior with a small causal language model.

The model receives one unpadded sequence at a time. No serving system is
simulated: cache timing and allocation depend on the actual model and device.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, StaticCache

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"


@dataclass
class Run:
    tokens: list[int]
    processed_positions: int
    seconds: float
    cache_length: int
    cache_bytes: int
    step_lengths: list[int]


def cache_storage_bytes(cache: DynamicCache | StaticCache) -> int:
    """Count K/V tensor storage, including unused static capacity.

    This is not total process or GPU memory. The cache allocates per-layer
    tensors on first use. Model weights and temporary tensors are not included.
    """
    total = 0
    for layer in cache.layers:
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if isinstance(tensor, torch.Tensor):
                total += tensor.numel() * tensor.element_size()
    return total


def check_input(input_ids: torch.Tensor, max_new_tokens: int, max_context: int) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError("Expected one nonempty, unpadded input sequence.")
    if max_new_tokens < 1:
        raise ValueError("--steps must be at least 1.")
    if input_ids.shape[1] + max_new_tokens > max_context:
        raise ValueError(f"Prompt plus generated tokens exceeds model context ({max_context}).")


@torch.inference_mode()
def greedy_run(model, input_ids: torch.Tensor, steps: int, mode: str) -> Run:
    """Prefill the prompt, then decode greedily with a cache or full replay."""
    if mode not in {"none", "dynamic", "static"}:
        raise ValueError(f"Unknown cache mode: {mode}")
    max_context = getattr(model.config, "max_position_embeddings", 2048)
    check_input(input_ids, steps, max_context)
    prompt_len = input_ids.shape[1]
    cache = None
    if mode == "dynamic":
        cache = DynamicCache(config=model.config)
    elif mode == "static":
        # Capacity is reserved in positions, not populated with future tokens.
        cache = StaticCache(config=model.config, max_cache_len=prompt_len + steps)

    all_tokens = input_ids.clone()
    generated: list[int] = []
    sizes: list[int] = []
    if input_ids.device.type == "cuda":
        torch.cuda.synchronize(input_ids.device)
    start = perf_counter()
    for step in range(steps):
        # At prefill all prompt tokens are new. Afterwards only the newly
        # generated token is uncached. Without a cache, replay the entire prefix.
        new_ids = all_tokens if mode == "none" or step == 0 else all_tokens[:, -1:]
        start_position = 0 if mode == "none" or step == 0 else all_tokens.shape[1] - 1
        positions = torch.arange(start_position, start_position + new_ids.shape[1], device=input_ids.device)
        mask = torch.ones_like(all_tokens)
        result = model(input_ids=new_ids, attention_mask=mask,
                       past_key_values=cache, use_cache=(mode != "none"),
                       cache_position=positions)
        if mode != "none":
            cache = result.past_key_values
        next_id = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(int(next_id.item()))
        sizes.append(new_ids.shape[1])
        all_tokens = torch.cat((all_tokens, next_id), dim=1)
    if input_ids.device.type == "cuda":
        torch.cuda.synchronize(input_ids.device)
    elapsed = perf_counter() - start
    return Run(generated, sum(sizes), elapsed,
               int(cache.get_seq_length()) if cache is not None else 0,
               cache_storage_bytes(cache) if cache is not None else 0, sizes)


def common_prefix_length(first: list[int], second: list[int]) -> int:
    """Return the number of matching token IDs from the beginning."""
    count = 0
    for left, right in zip(first, second):
        if left != right:
            break
        count += 1
    return count


@torch.inference_mode()
def prefix_comparison(model, first_ids: torch.Tensor, second_ids: torch.Tensor):
    """Compare fresh logits with logits from a copied shared-prefix cache."""
    if first_ids.ndim != 2 or second_ids.ndim != 2 or first_ids.shape[0] != 1 or second_ids.shape[0] != 1:
        raise ValueError("Expected two single, unpadded sequences.")
    if first_ids.device != second_ids.device:
        raise ValueError("Both sequences must be on the same device.")
    common = common_prefix_length(first_ids[0].tolist(), second_ids[0].tolist())
    # Each branch needs at least one uncached token to produce final logits.
    if common == 0 or common >= min(first_ids.shape[1], second_ids.shape[1]):
        raise ValueError("Choose prompts with a shared token prefix and different nonempty endings.")
    prefix = first_ids[:, :common]
    cache = DynamicCache(config=model.config)
    cache = model(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                  cache_position=torch.arange(common, device=prefix.device),
                  past_key_values=cache, use_cache=True).past_key_values
    rows = []
    for ids in (first_ids, second_ids):
        fresh = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, -1, :]
        # The forward pass mutates its cache; each branch needs its own copy.
        branch = copy.deepcopy(cache)
        suffix = ids[:, common:]
        cached = model(input_ids=suffix, attention_mask=torch.ones_like(ids),
                       cache_position=torch.arange(common, ids.shape[1], device=ids.device),
                       past_key_values=branch, use_cache=True).logits[:, -1, :]
        rows.append((float((fresh - cached).abs().max().item()),
                     int(fresh.argmax(dim=-1).item()), int(cached.argmax(dim=-1).item()),
                     int(suffix.shape[1])))
    return common, rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face causal LM ID (default: %(default)s)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=8, help="Greedy tokens to generate (default: 8)")
    sub = parser.add_subparsers(dest="experiment", required=True)
    compare = sub.add_parser("compare", help="Replay the prompt versus dynamic and static caches")
    compare.add_argument("--prompt", default="A model can reuse earlier calculations when")
    prefix = sub.add_parser("prefix", help="Compare two requests with an identical token prefix")
    prefix.add_argument("--first", default="The maintenance log says the pump is running normally.")
    prefix.add_argument("--second", default="The maintenance log says the pump needs inspection.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Use --device cpu, or install a compatible CUDA build of PyTorch.")
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1.")
    print(f"Loading {args.model} on {args.device} (the first run downloads model files)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device).eval()
    if args.experiment == "compare":
        ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"].to(args.device)
        runs = {mode: greedy_run(model, ids, args.steps, mode) for mode in ("none", "dynamic", "static")}
        print(f"\nPrompt: {args.prompt!r} ({ids.shape[1]} tokens)")
        for name, run in runs.items():
            print(f"\n{name}: {run.seconds:.3f}s; processed positions={run.processed_positions}; "
                  f"cached positions={run.cache_length}; K/V tensor storage={run.cache_bytes:,} bytes")
            print(f"  New input positions per forward pass: {run.step_lengths}")
            print(f"  Continuation: {tokenizer.decode(run.tokens)!r}")
        match = runs['none'].tokens == runs['dynamic'].tokens == runs['static'].tokens
        print(f"\nGreedy tokens match across modes: {match}")
        print("Timing is a single un-warmed run, not a benchmark. Model weights, temporary memory, and allocator overhead are excluded from cache bytes.")
        print("The last predicted token has not yet been fed back, so it is not in the cache.")
    else:
        first = tokenizer(args.first, return_tensors="pt")["input_ids"].to(args.device)
        second = tokenizer(args.second, return_tensors="pt")["input_ids"].to(args.device)
        common, rows = prefix_comparison(model, first, second)
        print(f"\nShared leading token IDs: {common}")
        print(f"Shared decoded text: {tokenizer.decode(first[0, :common])!r}")
        for label, ids, (difference, fresh, cached, suffix_len) in zip(("First", "Second"), (first, second), rows):
            print(f"{label}: {ids.shape[1]} total tokens; {suffix_len} processed after cache reuse; "
                  f"max logit difference={difference:.8g}; same next token={fresh == cached}")
        print("Each branch gets its own copy; the shared prefix cache is not mutated by a request.")
        print("This measures computational reuse, not a change to sampling or model behavior.")


if __name__ == "__main__":
    main()
