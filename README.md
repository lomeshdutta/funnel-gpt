# Funnel-GPT

**An automated QA and session-replay triage engine for product conversion funnels, powered by a from-scratch PyTorch Transformer. No text, no PII, no external APIs.**

## The Product Problem

Every product team knows *where* users drop off ("38% abandoned checkout"). Far fewer know *what actually broke* right before they left.

- **Funnel charts** only measure drop-off between steps you already defined.
- **Crash tools (Sentry, Datadog)** only fire when code throws an error. They miss silent UX friction like a confusing form that freezes users for 10 minutes, or a broken page causing rapid rage-clicking.
- **Session replays (FullStory, Hotjar)** bury real bugs inside tens of thousands of boring window-shopping sessions.

If a product team plugs Funnel-GPT into their event export (Amplitude, Mixpanel, Segment, or GA4), it does **three concrete jobs**:
1. **Catches unknown-unknown funnel bugs after a release** (payment loops, broken redirects, dead-end onboarding screens) without writing brittle rules.
2. **Catches silent latency and rage-click friction** by modeling *both* what users click and how long they wait between clicks.
3. **Triages session replays automatically**, filtering out normal drop-offs to surface the exact broken transitions and top 10 most abnormal sessions in a standalone HTML report.

Nothing in the codebase is hardcoded to e-commerce. Point it at any 3-column CSV (`session_id`, `timestamp`, `event_name`) from a checkout flow (`--goal purchase`), SaaS onboarding (`--goal workspace_created`), or loan application (`--goal loan_approved`).

## How It Works

Most people think of GPT models as text generators. Underneath, a Transformer is a general-purpose **sequence model** that learns the grammar of any ordered event stream:

```text
page_view  --(12s)-->  view_item  --(2m)-->  add_to_cart  --(18s)-->  begin_checkout  --(25s)-->  purchase
```

Funnel-GPT flips next-token prediction into an unsupervised UX debugger:

1. **Learn the healthy funnel:** Train a pure PyTorch GPT *exclusively* on **converting** sessions. Under the hood, each step is encoded as its elapsed wait-time bucket (`<5s`, `<1m`, `<10m`, `10m+`) paired with the event name.
2. **Set the normal alarm line (P95):** Measure the 95th-percentile per-event cross-entropy loss (**surprisal**) on held-out converting sessions. By definition, 95% of normal buyer clicks stay below this line.
3. **Pinpoint mid-funnel breaks:** Score every **abandoned** session click-by-click (skipping Click #0 landing pages by default so marketing/entry traffic does not mask mid-session friction). The first click that crosses the P95 alarm line flags the exact broken transition: `(prev_event -> time_delta -> breakpoint_event)`.
4. **Render an actionable report:** Cluster the **Top 5 Broken Funnel Transitions** across anomalous drop-offs (`> P95`) and export a zero-dependency `report.html` with color-coded session traces any PM or engineer can open in a browser.

## Real-World Results

### 1. Real E-Commerce Clickstream (1.07M Events, 174,524 REES46 Sessions)
Trained the **4.81M-parameter (`medium`)** pure PyTorch GPT (6 layers, 8 heads, 256 emb_dim) on **16,895 converting sessions** across **97 subcategory event tokens** for 5 epochs on Apple Silicon (`mps`):
- **Convergence:** `val_loss` dropped smoothly from `0.9024` (Epoch 1) to **`0.8251`** (Epoch 5, perplexity `2.28` across 106 tokens vs. `4.66` random guessing; `train_loss = 0.8441`, zero overfitting).
- **Mid-funnel friction surfaced (`41,329 / 157,629` abandoned sessions exceeded the `2.4068` P95 baseline):**
  ```text
  Top 5 Broken Funnel Transitions:
    1. view:electronics.smartphone -> DT_INSTANT (<5s) -> view:electronics.smartphone  (1,708 sessions | 4.1% | surprisal 2.978)
    2. view:electronics.smartphone -> DT_LONG (10m+)   -> view:electronics.smartphone  (1,646 sessions | 4.0% | surprisal 2.664)
    3. view:uncategorized          -> DT_LONG (10m+)   -> view:uncategorized           (1,462 sessions | 3.5% | surprisal 2.527)
    4. view:electronics.smartphone -> DT_MIN (<10m)    -> view:uncategorized           (1,243 sessions | 3.0% | surprisal 3.118)
    5. view:uncategorized          -> DT_INSTANT (<5s) -> view:uncategorized           (1,226 sessions | 3.0% | surprisal 2.646)
  ```
  Skipping Click #0 landing pages cleanly isolated real behavioral friction: rapid `<5s` pogo-sticking on smartphone pages (`#1`), 10+ minute hesitation stalls (`#2`, `#3`), and dead-end navigation dropping out of smartphones into uncategorized catalog pages (`#4`).
- **Attention specialization:** Inspecting attention weights confirmed automatic head specialization: one head focused primarily on timing tokens (`DT_MIN`, `DT_SEC`, `[START]`) while other heads tracked product category continuity.

### 2. Held-Out Evaluation Scorecard (1,685 Unseen Buyers, 11,142 Clicks)
Evaluated via `uv run python scripts/eval_heldout.py` on the 10% held-out validation buyers against two simple baselines:

| Model | Next-Click Top-1 | Next-Click Top-3 | Next Time-Gap (`DT`) Top-1 |
| :--- | :---: | :---: | :---: |
| Most-Frequent Token Baseline | `26.78%` | `n/a` | `55.31%` |
| 1-Step Markov Table (last click only) | `61.44%` | `91.80%` | `n/a` |
| **Funnel-GPT (4.81M params)** | **`67.04%`** (+5.6 pts) | **`93.80%`** | **`65.89%`** (+10.6 pts) |

- **Honest scope check (leak-free pre-purchase separation):** Comparing 1,214 held-out buyers (with `purchase` stripped) against 1,214 unseen abandoners gives `ROC-AUC = 0.593` on max surprisal (`1.572` vs. `1.989`). Most real-world abandoners are normal window-shoppers rather than bug victims, which confirms why Funnel-GPT is best used as a **tail-anomaly UX debugger (`> P95`)** rather than a supervised buy/no-buy classifier.
- **Sample visual reports:** Open [`examples/report_real.html`](examples/report_real.html) (174k REES46 sessions) or [`examples/report_synthetic.html`](examples/report_synthetic.html) (5k synthetic sessions) in any browser.

### 3. Synthetic Benchmark (5,000 Sessions, 3 Planted UX Bugs)
On a controlled synthetic dataset (3,500 converting sessions, 1,500 abandoned sessions with 3 planted bugs: a payment error loop, a shipping-to-homepage bounce, and a 10+ minute cart stall), the `mini` model surfaces all three bugs as **#1, #2, and #3**:

```text
Top 5 Broken Funnel Transitions:
  1. add_to_cart -> DT_LONG -> begin_checkout      (475 sessions | 31.7% | mean surprisal 4.077)
  2. begin_checkout -> DT_INSTANT -> error_payment (463 sessions | 30.9% | mean surprisal 6.672)
  3. add_shipping -> DT_INSTANT -> page_view       (388 sessions | 25.9% | mean surprisal 7.634)
```

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync --extra dev

# 2. Train once on healthy traffic, then score new releases without retraining
uv run funnel-debug train last_month.csv --goal purchase --model-size medium --epochs 5 --artifacts-dir artifacts
uv run funnel-debug score this_week.csv --artifacts-dir artifacts --out report.html

# 3. Or run end-to-end on the public REES46 e-commerce slice (~1.07M events / 174k sessions)
uv run python data/fetch_real_data.py --mb 150 --granularity subcategory --out data/real_ecommerce_events.csv
uv run funnel-debug run data/real_ecommerce_events.csv --goal purchase --model-size medium --epochs 5 --batch-size 128 --out report_real.html

# 4. Or run on the synthetic 3-bug benchmark + unit tests
uv run python data/generate_sample.py
uv run funnel-debug run data/sample_events.csv --goal purchase --epochs 5 --out report.html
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

Pure PyTorch implementation (`LayerNorm`, `GELU`, `FeedForward`, causal `MultiHeadAttention`, `TransformerBlock`, `GPTModel`) with cosine LR decay, gradient clipping, and best-validation checkpointing. Auto-detects Apple Silicon (`mps`), CUDA, or CPU, with zero `transformers`, `tiktoken`, or external LLM API dependencies.

```text
├── data/
│   ├── fetch_real_data.py    # Streams a zero-PII slice of the public REES46 dataset
│   └── generate_sample.py    # Generates 5,000 synthetic sessions with 3 planted UX bugs
├── examples/
│   ├── report_real.html      # Sample diagnostic report (174k REES46 sessions)
│   └── report_synthetic.html # Sample diagnostic report (5k synthetic sessions)
├── scripts/
│   └── eval_heldout.py       # Reproducible held-out accuracy & ROC-AUC evaluation
├── src/
│   ├── tokenizer.py          # Chronological sorting + [DT_BUCKET, event_name] tokenizer
│   ├── dataset.py            # Sliding-window next-token Dataset & padded DataLoader
│   ├── model.py              # From-scratch PyTorch GPTModel (mini & medium presets)
│   ├── train.py              # Happy-path training loop + cosine LR + validation P95 threshold
│   ├── score.py              # Batched surprisal scoring & mid-funnel breakpoint clustering
│   ├── report.py             # Standalone HTML/CSS report generator
│   └── cli.py                # `funnel-debug` CLI (`run`, `train`, `score`)
└── tests/
    ├── test_tokenizer.py
    ├── test_model.py
    └── test_pipeline.py
```
