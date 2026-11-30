# Funnel-GPT

**A zero-PII session-triage prototype for product conversion funnels, powered by a from-scratch PyTorch Transformer. No text, no PII, no external APIs.**

## The Product Problem

Every product team knows *where* users drop off ("38% abandoned checkout"). Far fewer know *which sessions to investigate first* to understand what went wrong.

- **Funnel charts** only measure drop-off between steps you already defined.
- **Crash tools (Sentry, Datadog)** only fire when code throws an error. They miss non-crashing friction like long hesitation gaps or unusual navigation loops.
- **Session replays (FullStory, Hotjar)** bury unusual journeys inside tens of thousands of ordinary window-shopping sessions.

Plugged into any 3-column event export (`session_id`, `timestamp`, `event_name`) from Amplitude, Mixpanel, Segment, or GA4, Funnel-GPT helps a team:
1. **Prioritize unusual abandoned sessions for investigation** without writing manual SQL or regex rules up front.
2. **Surface both sequence and timing anomalies** by modeling what users click alongside how long they wait between clicks.
3. **Export a standalone `report.html`** ranking the top unusual mid-funnel transitions and highlighting the exact flagged step in sample session traces.

Nothing in `src/` is hardcoded to e-commerce. It runs on any multi-step flow: checkout (`--goal purchase`), SaaS onboarding (`--goal workspace_created`), or loan applications (`--goal loan_approved`).

## How It Works

Underneath, a Transformer is a general-purpose **sequence model** that learns the grammar of any ordered event stream:

```text
page_view  --(12s)-->  view_item  --(2m)-->  add_to_cart  --(18s)-->  begin_checkout  --(25s)-->  purchase
```

Funnel-GPT turns next-token prediction into an unsupervised session-triage scorer:

1. **Learn healthy journeys:** Split converting sessions chronologically **80% train / 10% validation / 10% untouched future test**. Fit the vocabulary and train a pure PyTorch GPT *exclusively* on the chronological 80% converting train split. Each step is encoded as its elapsed wait-time bucket (`<5s`, `<1m`, `<10m`, `10m+`) paired with the event name.
2. **Calibrate a session-level alarm line (P95):** On the 10% validation converting sessions, take each session's maximum mid-session per-event cross-entropy loss (**surprisal**) and set the 95th percentile as the session-level threshold. Calibrating per *session* (rather than per event) targets a ~5% false-alarm rate on healthy sessions regardless of session length.
3. **Flag unusual mid-funnel transitions:** Score abandoned sessions step-by-step (skipping Click #0 landing pages by default so entry traffic does not mask mid-session transitions). The first mid-session event crossing the session-level P95 threshold is flagged as `(prev_event -> time_delta -> flagged_event)`. If 0 sessions exceed P95, the report explicitly states 0 anomalies rather than clustering ordinary sessions.
4. **Render a standalone report:** Cluster the **Top 5 Unusual Mid-Funnel Transitions (Worth Investigating)** showing both `% of Flagged` and `% of All Drop-Offs`, and export a zero-dependency `report.html`.

## Evaluation & Honest Findings

### 1. Real E-Commerce Clickstream (1.01M Events, 166,629 Complete REES46 Sessions)
Streamed the first 150 MB of the public REES46 clickstream dataset with a 30-minute right-censoring buffer (dropping 7,895 incomplete sessions active at the end of the slice so in-progress buyers are not mislabeled as abandoned), yielding **166,629 complete sessions** (`16,425` converting, `150,204` abandoned; `97` subcategory tokens overall, **`87` tokens** in the training-only vocabulary).

Trained the **830,464-parameter (`mini`)** pure PyTorch GPT for 8 epochs on Apple Silicon (`mps`) using the chronological 80/10/10 split (`best_val_loss = 0.8675`, session-level `P95 = 3.8375`), then evaluated on the **strictly untouched final 10% chronological test window** (`>= 2019-11-01T14:50:03Z`, `1,643` future converting sessions, `11,492` clicks, `0` sessions excluded):

- **Test Cross-Entropy:** `0.8495` (uniform random baseline: `ln(87) = 4.4659`)
- **Test Perplexity:** `2.34` (uniform random baseline: `87.0`)

#### Fair Baseline Comparison (Identical Untouched Test Clicks & Timing Inputs)
Evaluated via `uv run python scripts/eval_heldout.py`:

| Model | Inputs Used | Next-Click Top-1 | Next-Click Top-3 |
| :--- | :--- | :---: | :---: |
| Most-Frequent Event | none | `27.54%` | `n/a` |
| 1-Step Markov Table | `prev_event` | `63.71%` | `91.82%` |
| 1-Step Timing-Aware Markov | `(prev_event, observed_dt)` | `64.02%` | `91.64%` |
| 2-Step Timing-Aware Markov | `(prev2, prev1, observed_dt)` | **`69.00%`** | `93.33%` |
| **Funnel-GPT (830k params)** | full preceding history + `observed_dt` | `68.41%` | **`93.52%`** |

- **Next Time-Gap (`DT`) Top-1 Accuracy:** `65.19%` vs. `55.73%` most-frequent baseline.
- **Session-level calibration on the untouched future window:**
  - Healthy converting sessions flagged (FPR): **`84 / 1,643` (`5.11%`**, matching the ~5% target).
  - Abandoned sessions flagged: **`2,250 / 21,974` (`10.24%`**, 2.0x the healthy rate).
  - Pre-purchase max-surprisal ROC-AUC (`purchase` stripped, `1,159` future buyers vs. `1,159` future abandoners): **`0.518`** (`1.303` vs. `1.548`).

#### Key Takeaways & Known Limitations
1. **A 2-step timing-aware Markov table matches the Transformer on REES46 Top-1 (`69.00%` vs `68.41%`).** Because REES46 only logs 3 raw actions (`view`, `cart`, `purchase`) without checkout/form/error steps, short 2-step history already captures most next-click signal. Transformers become more compelling on deeper multi-step funnels with richer event schemas where n-gram tables grow sparse.
2. **Unusual transitions are hypotheses for triage, not confirmed UX bugs.** In the REES46 report (`examples/report_real.html`), the top flagged transitions (`view:uncategorized -> DT_SEC/DT_MIN -> view:furniture.living_room / bedroom`, `0.24%-0.33%` of all drop-offs each) reflect category-level sequences that rarely occur among buyers, not proven broken pages. Product IDs are stripped in the zero-PII schema, and terminal stalls (where a user freezes and never clicks again) produce no subsequent event token to score.
3. **Sample visual reports:** Open [`examples/report_real.html`](examples/report_real.html) (166k complete REES46 sessions) or [`examples/report_synthetic.html`](examples/report_synthetic.html) (noisy synthetic benchmark) in any browser.

### 2. Noisy Synthetic Sanity Benchmark (5,000 Sessions: 70% Harmless Abandoners + 30% Planted Bugs)
To verify end-to-end anomaly recovery under realistic background noise, `data/generate_sample.py` generates 3,500 converting sessions, **1,050 harmless window-shopping abandoners**, and **450 buggy abandoned sessions** (150 each of a payment error loop, a shipping-to-homepage bounce, and a 10+ minute cart stall):

- **Result:** Session-level P95 (`1.0267`) flagged **exact 450 / 1,500** abandoned sessions (**100% precision, 100% recall, 0 false positives** across the 1,050 harmless abandoners):
  ```text
  Top 3 Unusual Mid-Funnel Transitions (Worth Investigating):
    1. add_shipping -> DT_INSTANT -> page_view       (150 sessions | 33.3% of flagged | 10.00% of all drop-offs | mean surprisal 7.095)
    2. begin_checkout -> DT_INSTANT -> error_payment (150 sessions | 33.3% of flagged | 10.00% of all drop-offs | mean surprisal 6.162)
    3. add_to_cart -> DT_LONG -> begin_checkout      (150 sessions | 33.3% of flagged | 10.00% of all drop-offs | mean surprisal 3.927)
  ```
  *(Note: These planted anomalies have strong signatures and serve as a pipeline sanity check rather than proof of superiority over simple rule-based detectors.)*

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync --extra dev

# 2. Train once on healthy traffic, then score new releases without retraining
uv run funnel-debug train last_month.csv --goal purchase --model-size mini --epochs 8 --artifacts-dir artifacts
uv run funnel-debug score this_week.csv --artifacts-dir artifacts --out report.html

# 3. Reproduce the right-censored REES46 run + untouched chronological test scorecard
uv run python data/fetch_real_data.py --mb 150 --granularity subcategory --out data/real_ecommerce_events.csv
uv run funnel-debug run data/real_ecommerce_events.csv --goal purchase --model-size mini --epochs 8 --batch-size 128 --out examples/report_real.html
uv run python scripts/eval_heldout.py --csv data/real_ecommerce_events.csv --artifacts-dir artifacts

# 4. Run the noisy synthetic sanity benchmark + unit tests
uv run python data/generate_sample.py
uv run funnel-debug run data/sample_events.csv --goal purchase --epochs 5 --out examples/report_synthetic.html
uv run pytest
```

## Input CSV Schema

Zero PII required. Point `funnel-debug` at any 3-column CSV:

| Column | Type | Example |
| :--- | :--- | :--- |
| `session_id` | string | `sess_00001` |
| `timestamp` | ISO-8601 datetime | `2026-01-15T10:00:00Z` |
| `event_name` | string | `add_to_cart` |

## Architecture & Project Structure

Pure PyTorch implementation (`LayerNorm`, `GELU`, `FeedForward`, causal `MultiHeadAttention`, `TransformerBlock`, `GPTModel`) with two presets (`mini`: ~830k params; `medium`: ~4.8M params), cosine LR decay, gradient clipping, and best-validation checkpointing. Auto-detects Apple Silicon (`mps`), CUDA, or CPU, with zero `transformers`, `tiktoken`, or external LLM API dependencies.

```text
├── data/
│   ├── fetch_real_data.py    # Right-censored slice loader for the public REES46 dataset
│   └── generate_sample.py    # Noisy synthetic benchmark (70% harmless abandoners + 30% planted bugs)
├── examples/
│   ├── report_real.html      # Sample diagnostic report (166k complete REES46 sessions)
│   └── report_synthetic.html # Sample diagnostic report (5k noisy synthetic sessions)
├── scripts/
│   └── eval_heldout.py       # Untouched chronological test-set & timing-aware baseline evaluation
├── src/
│   ├── tokenizer.py          # Chronological sorting + [DT_BUCKET, event_name] tokenizer
│   ├── dataset.py            # Sliding-window next-token Dataset & padded DataLoader
│   ├── model.py              # From-scratch PyTorch GPTModel (mini & medium presets)
│   ├── train.py              # Chronological 80/10/10 split + session-level P95 calibration
│   ├── score.py              # Batched surprisal scoring & mid-funnel transition clustering
│   ├── report.py             # Standalone HTML/CSS report generator
│   └── cli.py                # `funnel-debug` CLI (`run`, `train`, `score`)
└── tests/
    ├── test_tokenizer.py
    ├── test_model.py
    └── test_pipeline.py
```
