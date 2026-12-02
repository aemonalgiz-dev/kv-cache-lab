# KV Cache Lab

Language models process a sequence of tokens to predict what comes next. As the sequence grows, the model needs information from the tokens it has already seen. A KV cache keeps the keys and values calculated in the attention layers, so the model can reuse them during generation.

This repository accompanies **KV-Caching - How it Impacts Your Agents**. You can inspect the cache on a small language model, compare it with a run that processes the full sequence each time, and see how a shared prefix can be reused. A separate simulation shows how a server might organize cached positions into blocks.

## Get started

You need Python 3.10 or newer. The model examples use PyTorch and Hugging Face Transformers. They run on a CPU; the first run downloads the `HuggingFaceTB/SmolLM2-135M` model from Hugging Face and stores it in your local model cache.

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Then install the requirements:

```bash
python -m pip install -r requirements.txt
```

## Follow the tokens

```bash
python kv_lab.py compare
```

The experiment runs the same prompt three times: without a cache, with a dynamic cache, and with a static cache. It prints the number of input positions processed on each forward pass, the number of positions in the cache, the storage occupied by the key and value tensors, and the generated continuation. The greedy continuations should match; small numerical differences between implementations are possible.

Try a different prompt or generate more tokens:

```bash
python kv_lab.py --steps 16 compare --prompt "A language model generates text by"
```

A dynamic cache grows as positions are added. A static cache reserves a maximum number of positions, so short sequences can leave some capacity unused. The reported K/V tensor storage is not the total memory used by the model or process. The printed time is one un-warmed run, useful for exploring the code but not a performance benchmark.

The first forward pass processes the prompt. Each later cached forward pass receives only the latest generated token. The last predicted token has not yet been sent back through the model, so it is not in the reported cache.

## Reuse a prefix

```bash
python kv_lab.py prefix
```

The program tokenizes two complete prompts, finds the matching token IDs at the beginning, and builds a cache for that shared prefix. It makes a separate copy for each request, processes the rest of the prompt, and compares the resulting logits with a fresh run. You can change the prompts:

```bash
python kv_lab.py prefix --first "The log says the pump is running." --second "The log says the pump needs inspection."
```

The match is based on token IDs, not characters. Tokenization at the boundary can change the tokens, so a shared phrase does not always produce the prefix you expect. Matching text in the middle of two requests is not enough: the earlier context affects the cached values. Reuse also depends on using compatible model weights, positions, adapters, and appropriate isolation between users.

Caching keeps intermediate attention state. It does not cache a completed answer or change the sampling settings.

## Explore paged allocation

```bash
python paged_cache.py
```

This example uses strings in place of tokens and allocates them in fixed-size blocks from a small pool. Follow the block numbers as requests grow, share complete matching prefix blocks, and release them. Try changing the block size or pool capacity and see what happens when the pool fills up.

This is a teaching simulation, not a GPU implementation of PagedAttention. It does not run a model, measure performance, or implement every policy used by an inference server. Paging describes how the cache is allocated; sharing a prefix is a separate feature that can be built on top of it.

## Try it with a GPU or another model

The default runs on the CPU. If PyTorch detects a CUDA GPU, you can select it before the experiment name:

```bash
python kv_lab.py --device cuda compare
```

You can also try `--model MODEL_ID` with a compatible causal language model. Different models and Transformers versions may support caches differently; the example is tested with the default model and the versions in `requirements.txt`.

## Run the checks

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The model tests use a small, randomly initialized model and do not download weights.

## Read more

- [How caching works in Transformers](https://huggingface.co/docs/transformers/v4.57.1/cache_explanation)
- [Transformers cache strategies](https://huggingface.co/docs/transformers/v4.57.1/kv_cache)
- [Automatic prefix caching in vLLM](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

## License

MIT. See [LICENSE](LICENSE).
