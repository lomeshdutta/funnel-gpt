"""Reproducible chronological test-set evaluation of Funnel-GPT vs. timing-aware baselines.

Evaluates strictly on the untouched final 10% chronological test slice (never used for
gradient updates, checkpoint selection, or P95 calibration).

Usage:
    uv run python scripts/eval_heldout.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from src.model import GPTModel
from src.score import compute_event_surprisals_batch
from src.tokenizer import EventTokenizer, load_sessions_from_csv
from src.train import select_device, split_sessions_by_goal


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


@torch.no_grad()
def _predict_top3_and_ce_all_sessions(
    model: GPTModel,
    encoded_sessions: list[list[int]],
    pad_id: int,
    ctx_len: int,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[list[np.ndarray], float]:
    """Return top-3 predicted token IDs for every target position in every session (including >ctx_len) and mean token CE."""
    model.eval()
    all_top3: list[np.ndarray] = [np.empty((0, 3), dtype=np.int64) for _ in range(len(encoded_sessions))]
    total_ce_sum = 0.0
    total_tokens = 0

    short_idxs = [i for i, s in enumerate(encoded_sessions) if 4 <= len(s) <= ctx_len + 1]
    long_idxs = [i for i, s in enumerate(encoded_sessions) if len(s) > ctx_len + 1]

    # Batched short sessions
    for start in range(0, len(short_idxs), batch_size):
        idxs = short_idxs[start : start + batch_size]
        seqs = [encoded_sessions[i] for i in idxs]
        max_len = max(len(s) - 1 for s in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        tgt = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            L = len(s) - 1
            inp[r, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            tgt[r, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
        logits = model(inp)
        top3 = torch.topk(logits, k=3, dim=-1).indices.cpu().numpy()
        ce = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            tgt.view(-1),
            ignore_index=pad_id,
            reduction="sum",
        )
        total_ce_sum += float(ce.item())
        total_tokens += sum(len(s) - 1 for s in seqs)
        for r, orig_i in enumerate(idxs):
            L = len(encoded_sessions[orig_i]) - 1
            all_top3[orig_i] = top3[r, :L]

    # Batched strided windows for long sessions (no session excluded!)
    if long_idxs:
        stride = max(1, ctx_len // 2)
        chunks: list[tuple[int, list[int], list[int], int, int]] = []
        for orig_i in long_idxs:
            s = encoded_sessions[orig_i]
            n_t = len(s) - 1
            chunks.append((orig_i, s[:ctx_len], s[1 : ctx_len + 1], 0, ctx_len))
            pos = ctx_len
            while pos < n_t:
                end = min(pos + stride, n_t)
                win_start = end - ctx_len
                keep_len = end - pos
                keep_offset = ctx_len - keep_len
                chunks.append((orig_i, s[win_start:end], s[win_start + 1 : end + 1], keep_offset, keep_len))
                pos = end

        assembled: dict[int, list[np.ndarray]] = {i: [] for i in long_idxs}
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            inp = torch.full((len(batch), ctx_len), pad_id, dtype=torch.long, device=device)
            tgt = torch.full((len(batch), ctx_len), pad_id, dtype=torch.long, device=device)
            for r, (_, inp_s, tgt_s, _, _) in enumerate(batch):
                inp[r, : len(inp_s)] = torch.tensor(inp_s, dtype=torch.long, device=device)
                tgt[r, : len(tgt_s)] = torch.tensor(tgt_s, dtype=torch.long, device=device)
            logits = model(inp)
            top3 = torch.topk(logits, k=3, dim=-1).indices.cpu().numpy()
            tok_ce = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                tgt.view(-1),
                reduction="none",
            ).view(len(batch), ctx_len).cpu().numpy()
            for r, (orig_i, _, _, keep_offset, keep_len) in enumerate(batch):
                assembled[orig_i].append(top3[r, keep_offset : keep_offset + keep_len])
                total_ce_sum += float(tok_ce[r, keep_offset : keep_offset + keep_len].sum())
                total_tokens += keep_len
        for orig_i, parts in assembled.items():
            all_top3[orig_i] = np.concatenate(parts, axis=0)

    mean_ce = total_ce_sum / max(1, total_tokens)
    return all_top3, mean_ce


def evaluate(
    csv_path: str = "data/real_ecommerce_events.csv",
    artifacts_dir: str = "artifacts",
    goal: str = "purchase",
    seed: int = 42,
) -> None:
    device = select_device()
    ckpt = torch.load(f"{artifacts_dir}/model.pt", map_location="cpu", weights_only=False)
    tok = EventTokenizer.load(f"{artifacts_dir}/tokenizer.json")
    model = GPTModel(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ctx_len = ckpt["config"]["context_length"]
    p95_session = float(ckpt.get("p95_session_threshold", ckpt["p95_threshold"]))

    all_sessions = load_sessions_from_csv(csv_path)
    converting, non_converting = split_sessions_by_goal(all_sessions, goal)

    # Reconstruct exact chronological 80/10/10 split from train.py
    conv_sids_chrono = sorted(converting.keys(), key=lambda sid: (converting[sid][0][0], sid))
    n_conv = len(conv_sids_chrono)
    train_end = max(1, int(round(0.8 * n_conv)))
    val_end = max(train_end + 1, int(round(0.9 * n_conv)))
    train_sids = conv_sids_chrono[:train_end]
    test_sids = conv_sids_chrono[val_end:]
    test_cutoff_dt = converting[test_sids[0]][0][0]

    # Fit baselines strictly on the chronological 80% TRAIN split:
    event_freq: Counter[int] = Counter()
    dt_freq: Counter[int] = Counter()
    markov_ev: dict[int, Counter[int]] = defaultdict(Counter)
    markov_ev_dt: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    markov_2_dt: dict[tuple[int, int, int], Counter[int]] = defaultdict(Counter)

    for sid in train_sids:
        enc = tok.encode_session(converting[sid])
        n_ev = (len(enc) - 2) // 2
        for i in range(n_ev):
            dt_id = enc[1 + 2 * i]
            ev_id = enc[2 + 2 * i]
            dt_freq[dt_id] += 1
            event_freq[ev_id] += 1
            prev1 = enc[0] if i == 0 else enc[2 + 2 * (i - 1)]
            prev2 = enc[0] if i <= 1 else enc[2 + 2 * (i - 2)]
            markov_ev[prev1][ev_id] += 1
            markov_ev_dt[(prev1, dt_id)][ev_id] += 1
            markov_2_dt[(prev2, prev1, dt_id)][ev_id] += 1

    most_common_ev = event_freq.most_common(1)[0][0]
    most_common_dt = dt_freq.most_common(1)[0][0]

    def _top_k_lookup(table: dict, key, fallback_table: dict | None, fallback_key, k: int) -> list[int]:
        if key in table:
            return [x for x, _ in table[key].most_common(k)]
        if fallback_table is not None and fallback_key in fallback_table:
            return [x for x, _ in fallback_table[fallback_key].most_common(k)]
        return [most_common_ev]

    # Evaluate on ALL untouched chronological TEST converting sessions (zero sessions dropped!)
    test_encoded = [tok.encode_session(converting[sid]) for sid in test_sids if len(converting[sid]) >= 1]
    all_top3, test_ce = _predict_top3_and_ce_all_sessions(
        model=model,
        encoded_sessions=test_encoded,
        pad_id=tok.pad_id,
        ctx_len=ctx_len,
        device=device,
    )

    total_ev = 0
    total_dt = 0
    freq_ev_1 = 0
    freq_dt_1 = 0
    m1_ev_1 = m1_ev_3 = 0
    m1dt_ev_1 = m1dt_ev_3 = 0
    m2dt_ev_1 = m2dt_ev_3 = 0
    gpt_ev_1 = gpt_ev_3 = 0
    gpt_dt_1 = 0

    for s, top3 in zip(test_encoded, all_top3):
        n_ev = (len(s) - 2) // 2
        for i in range(n_ev):
            dt_pos = 2 * i
            ev_pos = 2 * i + 1
            true_dt = s[1 + 2 * i]
            true_ev = s[2 + 2 * i]
            prev1 = s[0] if i == 0 else s[2 + 2 * (i - 1)]
            prev2 = s[0] if i <= 1 else s[2 + 2 * (i - 2)]

            total_dt += 1
            total_ev += 1
            if most_common_dt == true_dt:
                freq_dt_1 += 1
            if most_common_ev == true_ev:
                freq_ev_1 += 1

            p_m1 = _top_k_lookup(markov_ev, prev1, None, None, 3)
            if p_m1[0] == true_ev:
                m1_ev_1 += 1
            if true_ev in p_m1:
                m1_ev_3 += 1

            p_m1dt = _top_k_lookup(markov_ev_dt, (prev1, true_dt), markov_ev, prev1, 3)
            if p_m1dt[0] == true_ev:
                m1dt_ev_1 += 1
            if true_ev in p_m1dt:
                m1dt_ev_3 += 1

            p_m2dt = _top_k_lookup(markov_2_dt, (prev2, prev1, true_dt), markov_ev_dt, (prev1, true_dt), 3)
            if p_m2dt[0] == true_ev:
                m2dt_ev_1 += 1
            if true_ev in p_m2dt:
                m2dt_ev_3 += 1

            if int(top3[dt_pos, 0]) == true_dt:
                gpt_dt_1 += 1
            if int(top3[ev_pos, 0]) == true_ev:
                gpt_ev_1 += 1
            if true_ev in top3[ev_pos]:
                gpt_ev_3 += 1

    V = tok.vocab_size
    print(f"=== UNTOUCHED CHRONOLOGICAL TEST SET ({len(test_encoded):,} FUTURE CONVERTING SESSIONS, {total_ev:,} CLICKS) ===")
    print(f"Test cutoff timestamp: {test_cutoff_dt.isoformat()}  |  Vocab size: {V}")
    print(
        f"Test Cross-Entropy: {test_ce:.4f} (uniform random: {math.log(V):.4f})  |  "
        f"Test Perplexity: {math.exp(test_ce):.2f} (uniform random: {V:.1f})"
    )
    print("\nNext-Click Accuracy (same test clicks, fair timing-aware baselines):")
    print(f"  1. Most-Frequent Event:                       Top-1 {100.0 * freq_ev_1 / total_ev:5.2f}%")
    print(f"  2. 1-Step Markov (prev_event):                Top-1 {100.0 * m1_ev_1 / total_ev:5.2f}%  |  Top-3 {100.0 * m1_ev_3 / total_ev:5.2f}%")
    print(f"  3. 1-Step Timing-Aware Markov (prev, dt):     Top-1 {100.0 * m1dt_ev_1 / total_ev:5.2f}%  |  Top-3 {100.0 * m1dt_ev_3 / total_ev:5.2f}%")
    print(f"  4. 2-Step Timing-Aware Markov (p2, p1, dt):   Top-1 {100.0 * m2dt_ev_1 / total_ev:5.2f}%  |  Top-3 {100.0 * m2dt_ev_3 / total_ev:5.2f}%")
    print(f"  5. Funnel-GPT ({model.count_parameters():,} params):           Top-1 {100.0 * gpt_ev_1 / total_ev:5.2f}%  |  Top-3 {100.0 * gpt_ev_3 / total_ev:5.2f}%")
    print("\nNext Time-Gap (DT) Top-1 Accuracy:")
    print(f"  Most-Frequent DT: {100.0 * freq_dt_1 / total_dt:5.2f}%  |  Funnel-GPT: {100.0 * gpt_dt_1 / total_dt:5.2f}%")

    # Session-level False-Positive Rate on untouched future converting sessions vs future abandoners
    test_buyer_surps = compute_event_surprisals_batch(model, test_encoded, tok.pad_id, ctx_len, device)
    buyer_flagged = sum(
        1 for s in test_buyer_surps if s and max(s[1:] if len(s) > 1 else s) > p95_session
    )
    buyer_fpr = 100.0 * buyer_flagged / max(1, len(test_buyer_surps))

    future_abandon_sids = [
        sid for sid, evs in non_converting.items() if evs[0][0] >= test_cutoff_dt
    ]
    future_abandon_enc = [tok.encode_session(non_converting[sid]) for sid in future_abandon_sids]
    abandon_surps_all = compute_event_surprisals_batch(model, future_abandon_enc, tok.pad_id, ctx_len, device)
    abandon_flagged = sum(
        1 for s in abandon_surps_all if s and max(s[1:] if len(s) > 1 else s) > p95_session
    )
    abandon_flag_rate = 100.0 * abandon_flagged / max(1, len(abandon_surps_all))

    print(f"\n=== SESSION-LEVEL CALIBRATION ON UNTOUCHED FUTURE WINDOW (>= {test_cutoff_dt.isoformat()}) ===")
    print(f"  Session-level P95 threshold (calibrated on Val): {p95_session:.4f}")
    print(f"  Untouched Future Converting Sessions FPR:        {buyer_flagged:,} / {len(test_buyer_surps):,} ({buyer_fpr:.2f}%, target ~5%)")
    print(f"  Untouched Future Abandoned Sessions Flag Rate:   {abandon_flagged:,} / {len(abandon_surps_all):,} ({abandon_flag_rate:.2f}%)")

    # Leak-free pre-purchase ROC-AUC on untouched future window
    buyer_prefixes = []
    for sid in test_sids:
        pre = []
        for ts, ev in converting[sid]:
            if ev == goal:
                break
            pre.append((ts, ev))
        if len(pre) >= 2:
            buyer_prefixes.append(tok.encode_session(pre))

    rng = random.Random(seed)
    rng.shuffle(future_abandon_sids)
    abandon_sample_enc = [
        tok.encode_session(non_converting[sid])
        for sid in future_abandon_sids[: len(buyer_prefixes)]
    ]
    b_surps = compute_event_surprisals_batch(model, buyer_prefixes, tok.pad_id, ctx_len, device)
    a_surps = compute_event_surprisals_batch(model, abandon_sample_enc, tok.pad_id, ctx_len, device)
    b_max = [float(max(s[1:] if len(s) > 1 else s)) for s in b_surps if s]
    a_max = [float(max(s[1:] if len(s) > 1 else s)) for s in a_surps if s]
    y_true = np.array([0] * len(b_max) + [1] * len(a_max))
    auc_max = roc_auc_score_np(y_true, np.array(b_max + a_max))
    print(
        f"  Pre-Purchase Max-Surprisal ROC-AUC ({len(b_max):,} future buyers vs {len(a_max):,} future abandoners): "
        f"{auc_max:.3f} (buyers mean {np.mean(b_max):.3f} vs abandoners {np.mean(a_max):.3f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Funnel-GPT on untouched chronological test split.")
    parser.add_argument("--csv", default="data/real_ecommerce_events.csv", help="Input CSV path")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory containing model.pt and tokenizer.json")
    parser.add_argument("--goal", default="purchase", help="Goal event name")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for ROC-AUC balance")
    args = parser.parse_args()
    evaluate(csv_path=args.csv, artifacts_dir=args.artifacts_dir, goal=args.goal, seed=args.seed)


if __name__ == "__main__":
    main()
