# Funnel-GPT

A local CLI tool that trains a PyTorch Transformer on converting user sessions and ranks unusual abandoned sessions for product investigation.

## Why build this

Funnel charts measure drop-off between steps you already defined. Crash tools like Sentry fire when code throws an exception. Neither tells you which of your 50,000 abandoned sessions in FullStory or Hotjar are worth watching after a release.

Most teams treat GPT models as text generators, yet a Transformer is just a sequence model. A user journey has its own sequence of actions and wait times:

```text
page_view  --(12s)-->  view_item  --(2m)-->  add_to_cart  --(18s)-->  begin_checkout  --(25s)-->  purchase
```

Feed any 3-column CSV (`session_id`, `timestamp`, `event_name`) from Amplitude, Mixpanel, or GA4 into `funnel-debug`. The tool learns the sequence and pacing of sessions that reach your goal event (`purchase`, `workspace_created`, `loan_approved`), then scores abandoned sessions step by step and writes a standalone `report.html` showing the most unusual mid-funnel transitions and sample session traces.

## How it works

The pipeline splits converting sessions chronologically into 80% train, 10% validation, and 10% untouched future test.

1. Tokenization (`src/tokenizer.py`): Sorts events per session and pairs each event name with a discrete wait-time bucket (`<5s`, `<1m`, `<10m`, `10m+`). The vocabulary is fit on the 80% training split alone.
2. Training (`src/train.py`): Trains a pure PyTorch GPT (`LayerNorm`, `GELU`, `FeedForward`, causal `MultiHeadAttention`, `TransformerBlock`) with cosine learning-rate decay and gradient clipping. Best weights are selected on the 10% validation split.
3. Session-level calibration: On the validation buyers, the script takes each session's peak mid-session cross-entropy loss (surprisal) and sets the 95th percentile as the alarm threshold. Calibrating per session keeps healthy false alarms near 5% across different session lengths.
4. Scoring and reporting (`src/score.py`, `src/report.py`): Runs abandoned sessions through the frozen model, skipping Click #0 landing pages by default so entry traffic does not dominate the table. The first mid-session step above the session-level P95 threshold is recorded as `(prev_event -> time_delta -> flagged_event)`. If zero sessions exceed the threshold, the report states zero anomalies.

## Evaluation and findings

### 1. Real e-commerce clickstream (REES46)

I streamed the first 150 MB of the public REES46 dataset and dropped 7,895 sessions active in the final 30 minutes to avoid mislabeling in-progress buyers as abandoned. That left 166,629 complete sessions (16,425 converting, 150,204 abandoned, 1,011,903 events) across 97 subcategory tokens (87 tokens in the training-only vocabulary).

I trained the 830,464-parameter `mini` model for 8 epochs on Apple Silicon (`mps`, `best_val_loss = 0.8675`, session-level `P95 = 3.8375`), then evaluated it on the untouched final 10% chronological test window (`>= 2019-11-01T14:50:03Z`, 1,643 future converting sessions, 11,492 clicks, zero sessions excluded):

- Test cross-entropy: `0.8495` (uniform random baseline: `ln(87) = 4.4659`)
- Test perplexity: `2.34` (uniform random baseline: `87.0`)
- Next time-gap (`DT`) Top-1 accuracy: `65.19%` vs. `55.73%` most-frequent baseline

Next-click accuracy on identical test clicks and timing inputs (`uv run python scripts/eval_heldout.py`):

| Model | Inputs used | Next-click Top-1 | Next-click Top-3 |
| :--- | :--- | :---: | :---: |
| Most-frequent event | none | `27.54%` | `n/a` |
| 1-step Markov table | `prev_event` | `63.71%` | `91.82%` |
| 1-step timing-aware Markov | `(prev_event, observed_dt)` | `64.02%` | `91.64%` |
| 2-step timing-aware Markov | `(prev2, prev1, observed_dt)` | **`69.00%`** | `93.33%` |
| Funnel-GPT (830k params) | full history + `observed_dt` | `68.41%` | **`93.52%`** |

Session-level calibration on the untouched future window:

- Healthy converting sessions flagged (FPR): `84 / 1,643` (`5.11%`, matching the 5% target)
- Abandoned sessions flagged: `2,250 / 21,974` (`10.24%`, 2.0x the healthy rate)
- Pre-purchase max-surprisal ROC-AUC (`purchase` stripped, 1,159 future buyers vs. 1,159 future abandoners): `0.518` (mean `1.303` vs. `1.548`)

#### What this experiment showed (and did not show)

A 2-step timing-aware Markov table matched the Transformer on Top-1 (`69.00%` vs. `68.41%`). REES46 only logs `view`, `cart`, and `purchase` without checkout, form, or error events, so two steps of history capture most next-click signal. Transformers earn their complexity on deeper funnels with richer event schemas where n-gram tables become sparse.

High-surprisal transitions are leads for replay triage, not proven UX bugs. In [`examples/report_real.html`](examples/report_real.html), the top flagged transitions (`view:uncategorized -> DT_SEC/DT_MIN -> view:furniture.living_room`, `0.24%-0.33%` of all drop-offs each) are category sequences that rarely appear among buyers. Because the zero-PII schema strips product IDs, rapid views in the same category can represent comparison shopping. Terminal stalls where a user freezes and never clicks again produce no follow-up event token for the scorer to flag.

### 2. Noisy synthetic sanity check

`data/generate_sample.py` generates 5,000 sessions: 3,500 converting paths, 1,050 normal window-shopping abandoners, and 450 buggy sessions (150 each of a payment error loop, a shipping-to-homepage bounce, and a 10+ minute cart stall).

Session-level P95 (`1.0267`) flagged all 450 buggy sessions with zero false positives across the 1,050 harmless abandoners ([`examples/report_synthetic.html`](examples/report_synthetic.html)):

```text
Top 3 Unusual Mid-Funnel Transitions (Worth Investigating):
  1. add_shipping -> DT_INSTANT -> page_view       (150 sessions | 33.3% of flagged | 10.00% of all drop-offs | mean surprisal 7.095)
  2. begin_checkout -> DT_INSTANT -> error_payment (150 sessions | 33.3% of flagged | 10.00% of all drop-offs | mean surprisal 6.162)
  3. add_to_cart -> DT_LONG -> begin_checkout      (150 sessions | 33.3% of flagged | 10.00% of all drop-offs | mean surprisal 3.927)
```

These planted anomalies have conspicuous signatures, making this a pipeline sanity check on known bugs.

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync --extra dev

# Train once on healthy traffic, then score new exports without retraining
uv run funnel-debug train last_month.csv --goal purchase --model-size mini --epochs 8 --artifacts-dir artifacts
uv run funnel-debug score this_week.csv --artifacts-dir artifacts --out report.html

# Reproduce the right-censored REES46 run and chronological test scorecard
uv run python data/fetch_real_data.py --mb 150 --granularity subcategory --out data/real_ecommerce_events.csv
uv run funnel-debug run data/real_ecommerce_events.csv --goal purchase --model-size mini --epochs 8 --batch-size 128 --out examples/report_real.html
uv run python scripts/eval_heldout.py --csv data/real_ecommerce_events.csv --artifacts-dir artifacts

# Run the noisy synthetic check and unit tests
uv run python data/generate_sample.py
uv run funnel-debug run data/sample_events.csv --goal purchase --epochs 5 --out examples/report_synthetic.html
uv run pytest
```

## Input CSV schema

| Column | Type | Example |
| :--- | :--- | :--- |
| `session_id` | string | `sess_00001` |
| `timestamp` | ISO-8601 datetime | `2026-01-15T10:00:00Z` |
| `event_name` | string | `add_to_cart` |

## Project layout

Pure PyTorch (`mini`: ~830k params; `medium`: ~4.8M params), auto-detecting `mps`, `cuda`, or `cpu`, with zero `transformers`, `tiktoken`, or external API dependencies.

```text
├── data/
│   ├── fetch_real_data.py    # Right-censored slice loader for REES46
│   └── generate_sample.py    # Synthetic generator (70% harmless abandoners, 30% planted bugs)
├── examples/
│   ├── report_real.html      # Sample report (166k complete REES46 sessions)
│   └── report_synthetic.html # Sample report (5k noisy synthetic sessions)
├── scripts/
│   └── eval_heldout.py       # Chronological test-set and timing-aware baseline evaluation
├── src/
│   ├── tokenizer.py          # Chronological sorting and [DT_BUCKET, event_name] tokenizer
│   ├── dataset.py            # Sliding-window next-token Dataset and padded DataLoader
│   ├── model.py              # From-scratch PyTorch GPTModel (mini and medium presets)
│   ├── train.py              # Chronological 80/10/10 split and session-level P95 calibration
│   ├── score.py              # Batched surprisal scoring and mid-funnel clustering
│   ├── report.py             # Standalone HTML/CSS report generator
│   └── cli.py                # `funnel-debug` CLI (`run`, `train`, `score`)
└── tests/
    ├── test_tokenizer.py
    ├── test_model.py
    └── test_pipeline.py
```
