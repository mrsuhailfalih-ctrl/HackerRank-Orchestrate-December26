# Campaign planning agent

This Python agent reads campaign briefs, requests, SQLite reports, the ad catalog, and creative assets, then writes one plan per request. With no model configuration it is deterministic, offline, and uses only the standard library.

## Run

From the challenge repository root with Python 3.10 or later:

```bash
python3 code/main.py
python3 code/evaluation/main.py
```

The agent writes `output.csv` and one retrieval/decision trace per request to `agent-trace/scored_cases.jsonl`. The evaluator writes one verdict per scored request to `code/evaluation/evaluation.md`. Use `--dataset`, `--requests`, `--output`, `--trace-output`, and `--usage-report` to select alternate paths.

The code ZIP stores its entrypoint at its root. Extract it alongside the challenge `dataset/` directory and run `python3 main.py`; otherwise pass `--dataset /path/to/dataset --requests /path/to/requests.csv --output /path/to/output.csv`. Paths are discovered for both the repository layout and the extracted ZIP layout.

## Optional language and visual review

The default run makes no model calls. To enable multilingual question translation/localization and review of signed still-image or sampled video-frame constraints, configure an OpenAI-compatible Chat Completions endpoint:

```text
CAMPAIGN_MODEL_API_KEY
CAMPAIGN_MODEL_BASE_URL   (defaults to https://api.openai.com/v1)
CAMPAIGN_MODEL_NAME      (must support JSON responses and image input for visual review)
CAMPAIGN_MODEL_PROVIDER  (optional display name for usage reporting)
```

Video frame review additionally requires `ffmpeg` on `PATH` or `CAMPAIGN_FFMPEG`. Configured model errors are surfaced; there is no success-shaped fallback. Usage counts come from provider responses. Set `CAMPAIGN_MODEL_INPUT_COST_PER_1M` and `CAMPAIGN_MODEL_OUTPUT_COST_PER_1M` to estimate model cost; otherwise costs are marked unknown. Credentials are never written to submission files.

Without a configured model, non-English input is flagged in its trace and rationale. Structured request fields are still used, but the agent does not claim to understand prompt-specific intent in that language. The offline creative rules remain deterministic fallbacks and cannot independently verify every visual requirement. Human review is needed when a visual constraint is not established by catalog text or available delivery evidence. The offline mode does not claim arbitrary-language understanding or general computer vision.

## Evidence and comparisons

`CampaignAgent` retrieves briefs, performance, and creative metadata. It joins deliveries to ads by `ad_id`, applies case-specific scope eligibility, uses reports visible and settled by `as_of`, aggregates qualifying outcomes, and computes secondary rates from their counts. Missing or invalid secondary limits are unproven and cannot authorize spend. Allocation respects request budgets, shared scope caps, ad-specific caps, and remaining capacity; unsupported money stays unallocated.

Completed comparisons are reconstructed from delivery IDs assigned to each A/B arm. Proposed tests describe the changed variable, held-fixed conditions, and decision rule; signed prices and timing are included when present. Optional vision review compares supplied image/video frames with the current signed note. Without a configured model, visual inspection uses catalog copy, filenames, signed notes, and timestamped segment metrics, and may need human confirmation.

## Evaluation and reproducibility

The evaluator independently recomputes data metrics and checks all case IDs for output shape, budget reconciliation, eligibility, campaign/ad identity, report cutoffs, primary/secondary metric arithmetic, citations, comparison structure, and per-case trace coverage. It also verifies traced evidence and allocations match the CSV. A PASS is a deterministic contract-and-evidence audit, not a proof of an optimal strategy.

With model support disabled, identical inputs produce identical output. Enabled model translations and visual reviews can vary; usage reports include returned token counts, and cost estimates require configured token rates. Regenerate `output.csv` with the agent; do not hand-edit rows. Per-request agent retrieval traces are generated locally. A structured export of the hosted coding conversation itself was not available, so no such chat trace is fabricated.
