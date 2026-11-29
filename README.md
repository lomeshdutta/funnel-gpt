# Funnel-GPT

**Debugging product conversion funnels with a from-scratch PyTorch Transformer. No text, no PII, no external APIs.**

## The Thesis

Most people think of GPT models as text generators. Underneath, a Transformer is a general-purpose **sequence model**: it learns the statistical grammar of *any* ordered stream of events.

A product journey is a sequence with its own grammar:

```text
page_view  --(12s)-->  view_item  --(2m)-->  add_to_cart  --(18s)-->  begin_checkout  --(25s)-->  purchase
```

Every product team knows *where* users drop off ("38% abandoned at checkout"). Far fewer know *what actually broke* right before they left: a payment retry loop, a redirect back to the homepage, rapid rage-clicking, or a 10-minute stall between two normal steps. Today, finding those failure modes means writing brittle SQL/regex rules for bugs you already suspect, or manually watching hours of session replays.

**Funnel-GPT flips next-token prediction into an unsupervised UX debugger:**
1. **Learn the healthy funnel:** Train a purpose-built PyTorch GPT *exclusively* on **converting** sessions ("happy paths"). Under the hood, each step is encoded as its elapsed wait-time bucket (`<5s`, `<1m`, `<10m`, `10m+`) paired with the event name.
2. **Calibrate "normal":** Measure the 95th-percentile per-event cross-entropy loss (**surprisal**) on held-out converting sessions.
3. **Pinpoint breakpoints:** Score every **abandoned** session step-by-step. The first event whose surprisal spikes above the healthy P95 baseline flags the exact broken transition: `(prev_event -> time_delta -> breakpoint_event)`.
4. **Make it actionable:** Cluster the **Top 5 Broken Funnel Transitions** across anomalous drop-offs (`> P95`) and render a standalone, zero-dependency `report.html` with color-coded session traces any PM or engineer can inspect directly in a browser.

## Key Design Decisions

- **Purpose-built & local, not an LLM API:** A product funnel has ~15-150 event types, not a 50,000-word English vocabulary. The repo includes two pure PyTorch presets (`mini`: ~812k params; `medium`: ~4.8M params, 6 layers, 8 heads, 256 emb_dim) with cosine LR decay, gradient clipping, and best-validation checkpointing. Auto-detects Apple Silicon (`mps`), CUDA, or CPU, with zero `transformers`, `tiktoken`, or external API dependencies.
- **Zero-PII by design:** Requires only three columns (`session_id`, `timestamp`, `event_name`). No user IDs, emails, or payloads ever enter the pipeline.
- **Time-aware tokenization:** Encoding wait times alongside clicks lets the model catch *latency stalls* (`DT_LONG`, >=10m) and *rapid rage-clicks / bounce loops* (`DT_INSTANT`, <5s), not just broken event sequences.

## Findings

### 1. Real E-Commerce Clickstream (1.07M Events, 174,524 REES46 Sessions)
Trained the **4.81M-parameter (`medium`)** model on **16,895 converting sessions** across **97 subcategory event tokens** (`view:electronics.smartphone`, `cart:appliances.kitchen`, `purchase`, etc.) for 5 epochs on Apple Silicon (`mps`):
- **Convergence:** `val_loss` dropped smoothly from `0.9024` (Epoch 1) to **`0.8251`** (Epoch 5, perplexity `2.28` across 106 tokens vs. `4.66` random baseline; `train_loss = 0.8441`, zero overfitting).
- **Anomaly detection:** Flagged **59,229 / 157,629** abandoned sessions exceeding the validation P95 surprisal threshold (`2.4068`), surfacing two distinct product signals:
  1. **Category conversion gaps** (high-surprisal entry points like `view:apparel.shoes` and `view:furniture.living_room`, where traffic enters heavily but rarely converts compared to core electronics).
  2. **Rapid comparison friction** (`view:electronics.smartphone -> DT_INSTANT -> view:electronics.smartphone`, 1,706 sessions, mean surprisal `2.978`): shoppers bouncing between smartphone pages in under 5 seconds before abandoning, unlike converting buyers who pause to evaluate before adding to cart.
- **Attention specialization:** Inspecting the attention heads directly confirmed automatic specialization: one head focused primarily on session timing tokens (`DT_MIN`, `DT_SEC`, `[START]`) while other heads locked onto product category continuity.

### Held-Out Evaluation Scorecard (1,685 Unseen Buyers, 11,142 Clicks)

Evaluated via `uv run python scripts/eval_heldout.py` on the 10% held-out validation buyers (never seen during training) against two simple baselines:

| Model | Next-Click Top-1 | Next-Click Top-3 | Next Time-Gap (`DT`) Top-1 |
| :--- | :---: | :---: | :---: |
| Most-Frequent Token Baseline | `26.78%` | `n/a` | `55.31%` |
| 1-Step Markov Table (last click only) | `61.44%` | `91.80%` | `n/a` |
| **Funnel-GPT (4.81M params)** | **`67.04%`** (+5.6 pts) | **`93.80%`** | **`65.89%`** (+10.6 pts) |

- **Leak-free pre-purchase separation (1,214 held-out buyers with `purchase` stripped vs. 1,214 unseen abandoners):** Max surprisal averages `1.572` for buyers vs. `1.989` for abandoners (`ROC-AUC = 0.593`, with zero abandoners seen during training). Most real-world abandoners are normal window-shoppers rather than bug victims, so unsupervised surprisal is best used as a **tail-anomaly UX debugger (`> P95`)** rather than a supervised conversion classifier.
- **Sample visual reports:** Download and open [`examples/report_real.html`](examples/report_real.html) (174k REES46 sessions) or [`examples/report_synthetic.html`](examples/report_synthetic.html) (5k synthetic sessions with 3 planted UX bugs) directly in any browser.

### 2. Synthetic Benchmark (5,000 Sessions, 3 Planted UX Bugs)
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

# 2. Run on a real public e-commerce clickstream slice (REES46, ~1.07M events / 174k sessions, no account needed)
uv run python data/fetch_real_data.py --mb 150 --granularity subcategory --out data/real_ecommerce_events.csv
uv run funnel-debug run data/real_ecommerce_events.csv --goal purchase --model-size medium --epochs 5 --batch-size 128 --out report_real.html

# 3. Or run on the synthetic benchmark (5,000 sessions with 3 planted UX bugs)
uv run python data/generate_sample.py
uv run funnel-debug run data/sample_events.csv --goal purchase --epochs 5 --out report.html

# 4. Run unit & end-to-end tests
uv run pytest
```

## Input CSV Schema

Point `funnel-debug run` at any 3-column CSV:

| Column | Type | Example |
| :--- | :--- | :--- |
| `session_id` | string | `sess_00001` |
| `timestamp` | ISO-8601 datetime | `2026-01-15T10:00:00Z` |
| `event_name` | string | `add_to_cart` |

## Project Structure

```text
├── data/
│   ├── fetch_real_data.py    # Streams a zero-PII slice of the public REES46 dataset
│   └── generate_sample.py    # Generates 5,000 synthetic sessions with 3 planted UX bugs
├── src/
│   ├── tokenizer.py          # Chronological sorting + [DT_BUCKET, event_name] tokenizer
│   ├── dataset.py            # Sliding-window next-token Dataset & padded DataLoader
│   ├── model.py              # From-scratch PyTorch GPTModel (mini & medium presets)
│   ├── train.py              # Happy-path training loop + cosine LR + validation P95 threshold
│   ├── score.py              # Per-event surprisal scoring & high-surprisal breakpoint clustering
│   ├── report.py             # Standalone HTML/CSS report generator
│   └── cli.py                # `funnel-debug` CLI entrypoint
└── tests/
    ├── test_tokenizer.py
    ├── test_model.py
    └── test_pipeline.py
```

## Generated Artifacts

Each run writes:
- `artifacts/tokenizer.json`: learned event + time-delta vocabulary
- `artifacts/model.pt`: trained PyTorch weights, model config, and validation P95 threshold
- `artifacts/metrics.json`: session stats, parameter count, epoch loss history, and P95 threshold
- `report.html`: standalone visual diagnostic report
