"""Reproducible held-out evaluation of a trained Funnel-GPT checkpoint vs. simple baselines.

Usage:
    uv run python scripts/eval_heldout.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import random

import numpy as np
import torch

from src.model import GPTModel
from src.score import compute_event_surprisals_batch
from src.tokenizer import EventTokenizer, load_sessions_from_csv
from src.train import split_sessions_by_goal


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC (higher y_score -> positive class y_true=1) via rank sum."""
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    n = len(sorted_scores)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = n - n_pos
    sum_pos_ranks = float(ranks[pos].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def evaluate(
    csv_path: str = "data/real_ecommerce_events.csv",
    artifacts_dir: str = "artifacts",
    goal: str = "purchase",
    seed: int = 42,
) -> None:
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    ckpt = torch.load(f"{artifacts_dir}/model.pt", map_location="cpu", weights_only=False)
    tok = EventTokenizer.load(f"{artifacts_dir}/tokenizer.json")
    model = GPTModel(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ctx_len = ckpt["config"]["context_length"]

    all_sessions = load_sessions_from_csv(csv_path)
    converting, non_converting = split_sessions_by_goal(all_sessions, goal)

    conv_sids = sorted(converting.keys())
    rng = random.Random(seed)
    rng.shuffle(conv_sids)
    val_size = max(1, int(round(0.1 * len(conv_sids))))
    val_sids = conv_sids[:val_size]
    train_sids = conv_sids[val_size:]

    event_freq: Counter[int] = Counter()
    dt_freq: Counter[int] = Counter()
    markov: dict[int, Counter[int]] = defaultdict(Counter)

    for sid in train_sids:
        enc = tok.encode_session(converting[sid])
        n_ev = (len(enc) - 2) // 2
        for i in range(n_ev):
            dt_id = enc[1 + 2 * i]
            ev_id = enc[2 + 2 * i]
            dt_freq[dt_id] += 1
            event_freq[ev_id] += 1
            prev_ev = enc[0] if i == 0 else enc[2 + 2 * (i - 1)]
            markov[prev_ev][ev_id] += 1

    most_common_ev = event_freq.most_common(1)[0][0]
    most_common_dt = dt_freq.most_common(1)[0][0]
    markov_top1 = {k: v.most_common(1)[0][0] for k, v in markov.items()}
    markov_top3 = {k: [x for x, _ in v.most_common(3)] for k, v in markov.items()}

    val_encoded = [
        tok.encode_session(converting[sid])
        for sid in val_sids
        if 4 <= len(tok.encode_session(converting[sid])) <= ctx_len + 1
    ]

    total_ev = 0
    total_dt = 0
    freq_ev_correct = 0
    freq_dt_correct = 0
    markov_ev_top1 = 0
    markov_ev_top3 = 0
    gpt_ev_top1 = 0
    gpt_ev_top3 = 0
    gpt_dt_top1 = 0

    batch_size = 128
    with torch.no_grad():
        for start in range(0, len(val_encoded), batch_size):
            seqs = val_encoded[start : start + batch_size]
            max_len = max(len(s) - 1 for s in seqs)
            inp = torch.full((len(seqs), max_len), tok.pad_id, dtype=torch.long, device=device)
            for r, s in enumerate(seqs):
                inp[r, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long, device=device)

            logits = model(inp)
            top3_preds = torch.topk(logits, k=3, dim=-1).indices.cpu().numpy()

            for r, s in enumerate(seqs):
                n_ev = (len(s) - 2) // 2
                for i in range(n_ev):
                    dt_pos = 2 * i
                    ev_pos = 2 * i + 1
                    true_dt = s[1 + 2 * i]
                    true_ev = s[2 + 2 * i]
                    prev_ev = s[0] if i == 0 else s[2 + 2 * (i - 1)]

                    total_dt += 1
                    total_ev += 1
                    if most_common_dt == true_dt:
                        freq_dt_correct += 1
                    if most_common_ev == true_ev:
                        freq_ev_correct += 1
                    if markov_top1.get(prev_ev, most_common_ev) == true_ev:
                        markov_ev_top1 += 1
                    if true_ev in markov_top3.get(prev_ev, [most_common_ev]):
                        markov_ev_top3 += 1

                    if int(top3_preds[r, dt_pos, 0]) == true_dt:
                        gpt_dt_top1 += 1
                    if int(top3_preds[r, ev_pos, 0]) == true_ev:
                        gpt_ev_top1 += 1
                    if true_ev in top3_preds[r, ev_pos]:
                        gpt_ev_top3 += 1

    print(f"=== HELD-OUT EVALUATION ({len(val_encoded):,} UNSEEN BUYERS, {total_ev:,} CLICKS) ===")
    print(f"Next-Event Top-1 Accuracy:")
    print(f"  Most Frequent Event: {100.0 * freq_ev_correct / total_ev:5.2f}%")
    print(f"  1-Step Markov Table: {100.0 * markov_ev_top1 / total_ev:5.2f}%")
    print(f"  Funnel-GPT:          {100.0 * gpt_ev_top1 / total_ev:5.2f}%")
    print(f"Next-Event Top-3 Accuracy:")
    print(f"  1-Step Markov Table: {100.0 * markov_ev_top3 / total_ev:5.2f}%")
    print(f"  Funnel-GPT:          {100.0 * gpt_ev_top3 / total_ev:5.2f}%")
    print(f"Next Time-Delta (DT) Top-1 Accuracy:")
    print(f"  Most Frequent DT:    {100.0 * freq_dt_correct / total_dt:5.2f}%")
    print(f"  Funnel-GPT:          {100.0 * gpt_dt_top1 / total_dt:5.2f}%")

    # Leak-free pre-purchase separation: strip goal event from held-out buyers
    buyer_prefixes = []
    for sid in val_sids:
        pre = []
        for ts, ev in converting[sid]:
            if ev == goal:
                break
            pre.append((ts, ev))
        if len(pre) >= 2:
            enc = tok.encode_session(pre)
            if len(enc) <= ctx_len + 1:
                buyer_prefixes.append(enc)

    rng2 = random.Random(seed)
    non_conv_sids = sorted(non_converting.keys())
    rng2.shuffle(non_conv_sids)
    abandon_sample = []
    for sid in non_conv_sids:
        enc = tok.encode_session(non_converting[sid])
        if 6 <= len(enc) <= ctx_len + 1:
            abandon_sample.append(enc)
        if len(abandon_sample) >= len(buyer_prefixes):
            break

    buyer_surps = compute_event_surprisals_batch(model, buyer_prefixes, tok.pad_id, ctx_len, device)
    abandon_surps = compute_event_surprisals_batch(model, abandon_sample, tok.pad_id, ctx_len, device)

    buyer_mean = [float(np.mean(s)) for s in buyer_surps if s]
    abandon_mean = [float(np.mean(s)) for s in abandon_surps if s]
    buyer_max = [float(np.max(s)) for s in buyer_surps if s]
    abandon_max = [float(np.max(s)) for s in abandon_surps if s]

    y_true = np.array([0] * len(buyer_mean) + [1] * len(abandon_mean))
    auc_mean = roc_auc_score_np(y_true, np.array(buyer_mean + abandon_mean))
    auc_max = roc_auc_score_np(y_true, np.array(buyer_max + abandon_max))

    print(
        f"\n=== LEAK-FREE PRE-PURCHASE SEPARATION "
        f"({len(buyer_mean):,} HELD-OUT BUYERS vs {len(abandon_mean):,} UNSEEN ABANDONERS) ==="
    )
    print(
        f"  Mean surprisal: Buyers {np.mean(buyer_mean):.3f} | Abandoners {np.mean(abandon_mean):.3f} "
        f"| ROC-AUC: {auc_mean:.3f}"
    )
    print(
        f"  Max  surprisal: Buyers {np.mean(buyer_max):.3f} | Abandoners {np.mean(abandon_max):.3f} "
        f"| ROC-AUC: {auc_max:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Funnel-GPT on held-out sessions vs. baselines.")
    parser.add_argument("--csv", default="data/real_ecommerce_events.csv", help="Input CSV path")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory containing model.pt and tokenizer.json")
    parser.add_argument("--goal", default="purchase", help="Goal event name")
    parser.add_argument("--seed", type=int, default=42, help="Split seed (must match training)")
    args = parser.parse_args()
    evaluate(csv_path=args.csv, artifacts_dir=args.artifacts_dir, goal=args.goal, seed=args.seed)


if __name__ == "__main__":
    main()
