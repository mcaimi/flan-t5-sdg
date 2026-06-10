# SDG Hub Example
## Generate Italian PII anonymization synthetic pairs

This repository includes an [SDG Hub](https://github.com/Red-Hat-AI-Innovation-Team/sdg_hub) **flow** that generates additional **Italian** `source` / `target` training pairs: the source line contains plausible personal or sensitive details, and the target line is the same utterance with those spans replaced by bracketed placeholders (for example `[NOME]`, `[TELEFONO]`), consistent with the seed dataset in `datasets/ita_dataset/1/ita_dataset.json`.

The project is intended to be a companion example for the finetuning demo found [here](http://codeberg.org/mcaimi/flan-t5-finetune-ita)

## Layout

| Path | Role |
|------|------|
| `sdg_hub_flows/ita_pii_synthetic/flow.yaml` | Flow definition (block chain + metadata). |
| `sdg_hub_flows/ita_pii_synthetic/prompts/generate_pair.yaml` | Jinja chat template: system rules + user message with `seed_source` / `seed_target`. |
| `main.py` | CLI: load seeds, run `Flow.from_yaml`, write JSON. |

## Pipeline (blocks)

Execution order:

1. **`RowMultiplierBlock`** (`expand_seeds`) — Duplicates each input row `num_samples` times (default **3** in YAML). Each duplicate shares the same seed but gets an independent LLM sample (non-zero temperature), so diversity comes from sampling, not from different seeds alone.

2. **`PromptBuilderBlock`** (`build_generation_prompt`) — Renders the prompt YAML using columns `seed_source` and `seed_target`. Paths such as `prompts/generate_pair.yaml` are resolved **relative to the flow YAML directory** by SDG Hub.

3. **`LLMChatBlock`** (`generate_pair`) — Calls the configured model using LiteLLM SDK with `async_mode: true`. The completion uses **`response_format`** JSON schema so the model returns an object with `source` and `target` strings (minimum length 8 in schema). API Keys and Endpoints are configurable using the CLI.

4. **`LLMResponseExtractorBlock`** (`extract_llm_text`) — Pulls assistant **content** from the raw completion into `extract_llm_text_content`.

5. **`JSONParserBlock`** (`parse_pair_json`) — Parses JSON from that text and expands fields into columns **`gen_source`** and **`gen_target`** (`field_prefix: "gen_"`), then drops the extracted text column.

### Data contract

- **Input to the flow** (after the runner prepares it): a table with **`seed_source`** and **`seed_target`**.
- **Runner input file**: JSON **array** of objects with **`source`** and **`target`** (same meaning as the hand-built dataset); the script renames them to `seed_*` before calling the flow.

## Installation

SDG Hub is an **optional** dependency so the core finetuning stack stays smaller:

```bash
uv sync
```

You also need **credentials** for the inference provider. See [LiteLLM environment variables](https://docs.litellm.ai/docs/proxy/quick_start#environment-variables) for information on how to connect to supported public endpoints (e.g. OpenAI, Anthropic)

To use locally hosted models either set env variables or use the CLI to specify the model name, the optional api_key and the inference endpoint.

### ENV VARS:

1. **SDG_MODEL**: The name of the model. Use LiteLLM convention for the name. (e.g. ollama/llama-3:3b)
2. **API_KEY**: The optional api_key to use while making calls to the inference api endpoint.
3. **API_BASE**: The API endpoint itself (e.g. http://localhost:11434 for Ollama)

## Usage

### Full generation (remote, OpenAI)

```bash
export OPENAI_API_KEY=...          # or the env vars for your provider
export SDG_MODEL=openai/gpt-4o-mini  # optional; script default if unset

uv run main.py \
  --num-samples 5 \
  --max-seeds 50 \
  --max-concurrency 8
```

### Full generation (local, Ollama)

```bash
uv run main.py \
  --model ollama/qwen3-coder:64k-ctx \
  --api_base http://localhost:11434 \
  --num-samples 5 \
  --max-seeds 50 \
  --max-concurrency 8
```

### Dry run

Runs SDG Hub's `dry_run` on a small slice (useful before a large billed job):

```bash
uv run main.py --dry-run --max-seeds 2 --dry-sample-size 2 \
  --api_base http://localhost:11434 --model ollama/qwen3-coder:64k-ctx
```

### CLI reference

| Flag | Meaning |
|------|---------|
| `--seeds PATH` | Seed JSON list (`source`, `target`). Default: `datasets/ita_dataset/1/ita_dataset.json`. |
| `--flow PATH` | Alternate `flow.yaml`. |
| `--output PATH` | Output JSON path. Default: `outputs/ita_dataset/1/ita_dataset_synthetic_sdg.json`. |
| `--model NAME` | LiteLLM model id (default: `SDG_MODEL` env or `openai/gpt-4o-mini`). |
| `--num-samples N` | Overrides `RowMultiplierBlock`'s `num_samples` at runtime. |
| `--max-seeds N` | Only first *N* seed rows. |
| `--max-concurrency N` | Passed through to `Flow.generate` / `dry_run`. |
| `--dry-run` | Use `dry_run` instead of full `generate`. |
| `--dry-sample-size K` | Subset size for dry run. |
| `--drop-seed-columns` | Omit `seed_source` / `seed_target` from the written JSON (when not using `--keep-metadata`). |
| `--keep-metadata` | Write **all** columns returned by the flow (prompts, raw response, `gen_*`, seeds, etc.). Default export keeps a slim table. |
| `--api_key` | Set the optional API Key. |
| `--api_base` | Use this address as the Inference Endpoint. |
| `--verbose` | Enable detailed logging (DEBUG level). |
| `--quiet` | Suppress progress bars and non-essential output. |
| `--validate-output` | Run quality checks on generated data (nulls, length, duplicates). |


### Default output shape

Unless `--keep-metadata` is set, the script writes records with:

- **`source`** / **`target`**: values from **`gen_source`** / **`gen_target`** produced by the flow.
- **`seed_source`** / **`seed_target`**: the seed pair used for that row (handy for auditing), unless **`--drop-seed-columns`** is set.

## Tuning the flow

- **More synthetic rows per seed**: raise `num_samples` in `flow.yaml` or pass `--num-samples` at runtime (maps to block name `expand_seeds` via `runtime_params` in the script).
- **Creativity vs consistency**: edit `temperature` / `max_tokens` on `generate_pair` in `flow.yaml`.
- **Prompt and placeholder vocabulary**: edit `prompts/generate_pair.yaml` (system message lists example placeholders; align with your training convention).
- **Schema strictness**: `flow.yaml` sets `json_schema.strict: false` for broader provider compatibility; you can try `true` if your backend supports it.

## Operational notes

- **Cost**: total LLM calls scale roughly as *(number of seed rows after `--max-seeds`) × (`num_samples`)*.
- **Rate limits**: use `--max-concurrency` to throttle when `async_mode` is enabled on the LLM block.
- **Content**: outputs are **synthetic** training text; review quality and policy before mixing into production datasets.

## Further reading

- SDG Hub docs: [https://ai-innovation.team/sdg_hub/](https://ai-innovation.team/sdg_hub/)
- Package: [sdg-hub on PyPI](https://pypi.org/project/sdg-hub/)
