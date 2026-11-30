"""Surprisal scoring and UX breakpoint clustering for Funnel-GPT."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.model import GPTModel
from src.tokenizer import EventTokenizer, START_TOKEN, session_to_dt_events


@dataclass
class ScoredEvent:
    index: int
    dt_bucket: str
    event_name: str
    surprisal: float
    is_breakpoint: bool = False


@dataclass
class SessionTrace:
    session_id: str
    events: list[ScoredEvent]
    breakpoint_index: int
    prev_event: str
    dt_bucket: str
    breakpoint_event: str
    breakpoint_surprisal: float
    exceeded_threshold: bool

    @property
    def transition_label(self) -> str:
        return f"{self.prev_event} -> {self.dt_bucket} -> {self.breakpoint_event}"


@dataclass
class BreakpointCluster:
    prev_event: str
    dt_bucket: str
    breakpoint_event: str
    count: int
    pct_flagged: float
    pct_dropoffs: float
    mean_surprisal: float

    @property
    def transition_label(self) -> str:
        return f"{self.prev_event} -> {self.dt_bucket} -> {self.breakpoint_event}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition": self.transition_label,
            "prev_event": self.prev_event,
            "dt_bucket": self.dt_bucket,
            "breakpoint_event": self.breakpoint_event,
            "count": self.count,
            "pct_flagged": round(self.pct_flagged, 2),
            "pct_dropoffs": round(self.pct_dropoffs, 2),
            "mean_surprisal": round(self.mean_surprisal, 4),
        }


def _score_long_sessions_batched(
    model: GPTModel,
    encoded_sessions: Sequence[Sequence[int]],
    long_indices: list[int],
    pad_id: int,
    context_length: int,
    device: torch.device,
    batch_size: int = 128,
) -> dict[int, list[float]]:
    """Score sessions longer than context_length using batched strided context windows."""
    if not long_indices:
        return {}

    stride = max(1, context_length // 2)
    # Collect (orig_idx, chunk_inp, chunk_tgt, keep_offset, keep_len)
    chunks: list[tuple[int, Sequence[int], Sequence[int], int, int]] = []
    for orig_idx in long_indices:
        seq = encoded_sessions[orig_idx]
        n_targets = len(seq) - 1
        # First chunk covers targets [0, context_length)
        chunks.append((orig_idx, seq[:context_length], seq[1 : context_length + 1], 0, context_length))
        # Subsequent strided chunks give each target at least `context_length - stride` tokens of context
        pos = context_length
        while pos < n_targets:
            end = min(pos + stride, n_targets)
            win_start = end - context_length
            keep_len = end - pos
            keep_offset = context_length - keep_len
            chunks.append(
                (
                    orig_idx,
                    seq[win_start:end],
                    seq[win_start + 1 : end + 1],
                    keep_offset,
                    keep_len,
                )
            )
            pos = end

    per_session_losses: dict[int, list[float]] = {idx: [] for idx in long_indices}
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        inputs = torch.full((len(batch), context_length), pad_id, dtype=torch.long, device=device)
        targets = torch.full((len(batch), context_length), pad_id, dtype=torch.long, device=device)
        for row_i, (_, inp_slice, tgt_slice, _, _) in enumerate(batch):
            length = len(inp_slice)
            inputs[row_i, :length] = torch.tensor(inp_slice, dtype=torch.long, device=device)
            targets[row_i, :length] = torch.tensor(tgt_slice, dtype=torch.long, device=device)

        logits = model(inputs)
        tok_losses = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            reduction="none",
        ).view(len(batch), context_length)
        tok_losses_cpu = tok_losses.detach().cpu().numpy()

        for row_i, (orig_idx, _, _, keep_offset, keep_len) in enumerate(batch):
            kept = tok_losses_cpu[row_i, keep_offset : keep_offset + keep_len].tolist()
            per_session_losses[orig_idx].extend(kept)

    return per_session_losses


@torch.no_grad()
def compute_event_surprisals_batch(
    model: GPTModel,
    encoded_sessions: Sequence[Sequence[int]],
    pad_id: int,
    context_length: int,
    device: torch.device,
    batch_size: int = 128,
) -> list[list[float]]:
    """Compute per-event surprisal (mean CE loss of [DT_BUCKET, event_name]) for each session."""
    model.eval()
    results: list[list[float]] = [[] for _ in range(len(encoded_sessions))]

    short_indices: list[int] = []
    long_indices: list[int] = []
    for idx, seq in enumerate(encoded_sessions):
        if len(seq) < 4:  # Need at least [START], DT, event, [END]
            continue
        if len(seq) - 1 <= context_length:
            short_indices.append(idx)
        else:
            long_indices.append(idx)

    # Fast batched path for sessions fitting within context_length
    for start in range(0, len(short_indices), batch_size):
        chunk_idxs = short_indices[start : start + batch_size]
        seqs = [encoded_sessions[i] for i in chunk_idxs]
        max_len = max(len(s) - 1 for s in seqs)

        inputs = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        targets = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        for row_i, s in enumerate(seqs):
            length = len(s) - 1
            inputs[row_i, :length] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            targets[row_i, :length] = torch.tensor(s[1:], dtype=torch.long, device=device)

        logits = model(inputs)
        token_losses = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            reduction="none",
        ).view(len(seqs), max_len)
        token_losses_cpu = token_losses.detach().cpu().numpy()

        for row_i, orig_idx in enumerate(chunk_idxs):
            num_events = (len(encoded_sessions[orig_idx]) - 2) // 2
            ev_losses: list[float] = []
            for e_idx in range(num_events):
                dt_loss = float(token_losses_cpu[row_i, 2 * e_idx])
                ev_loss = float(token_losses_cpu[row_i, 2 * e_idx + 1])
                ev_losses.append(0.5 * (dt_loss + ev_loss))
            results[orig_idx] = ev_losses

    # Fast batched strided-window path for long sessions
    long_losses_map = _score_long_sessions_batched(
        model=model,
        encoded_sessions=encoded_sessions,
        long_indices=long_indices,
        pad_id=pad_id,
        context_length=context_length,
        device=device,
        batch_size=batch_size,
    )
    for orig_idx, tok_losses in long_losses_map.items():
        seq = encoded_sessions[orig_idx]
        num_events = (len(seq) - 2) // 2
        results[orig_idx] = [
            0.5 * (tok_losses[2 * e_idx] + tok_losses[2 * e_idx + 1])
            for e_idx in range(num_events)
        ]

    return results


def score_non_converting_sessions(
    model: GPTModel,
    tokenizer: EventTokenizer,
    non_converting_sessions: dict[str, list[tuple[datetime, str]]],
    p95_threshold: float,
    device: torch.device,
    top_k: int = 5,
    sample_traces_count: int = 10,
    skip_entry: bool = True,
) -> dict[str, Any]:
    """Score all non-converting sessions, find breakpoints, and cluster Top-K transitions."""
    session_ids = list(non_converting_sessions.keys())
    raw_pairs_list = [session_to_dt_events(non_converting_sessions[sid]) for sid in session_ids]
    encoded_list = [tokenizer.encode_session(non_converting_sessions[sid]) for sid in session_ids]

    surprisals_per_session = compute_event_surprisals_batch(
        model=model,
        encoded_sessions=encoded_list,
        pad_id=tokenizer.pad_id,
        context_length=model.cfg["context_length"],
        device=device,
    )

    traces: list[SessionTrace] = []
    for sid, pairs, ev_surprisals in zip(session_ids, raw_pairs_list, surprisals_per_session):
        if not pairs or not ev_surprisals:
            continue

        # Skip Click #0 (landing page) by default when >=2 events so mid-funnel breaks surface
        search_start = 1 if (skip_entry and len(ev_surprisals) > 1) else 0

        # Breakpoint: first mid-session event exceeding p95_threshold, else max-surprisal event
        exceeded = False
        bp_idx = search_start
        for idx in range(search_start, len(ev_surprisals)):
            if ev_surprisals[idx] > p95_threshold:
                bp_idx = idx
                exceeded = True
                break
        if not exceeded:
            bp_idx = search_start + int(np.argmax(ev_surprisals[search_start:]))

        scored_events = [
            ScoredEvent(
                index=idx,
                dt_bucket=dt_b,
                event_name=ev_name,
                surprisal=float(s_val),
                is_breakpoint=(idx == bp_idx),
            )
            for idx, ((dt_b, ev_name), s_val) in enumerate(zip(pairs, ev_surprisals))
        ]

        prev_event = pairs[bp_idx - 1][1] if bp_idx > 0 else START_TOKEN
        dt_bucket, bp_event = pairs[bp_idx]
        bp_surprisal = float(ev_surprisals[bp_idx])

        trace = SessionTrace(
            session_id=sid,
            events=scored_events,
            breakpoint_index=bp_idx,
            prev_event=prev_event,
            dt_bucket=dt_bucket,
            breakpoint_event=bp_event,
            breakpoint_surprisal=bp_surprisal,
            exceeded_threshold=exceeded,
        )
        traces.append(trace)

    # Cluster ONLY sessions that strictly exceed the session-level P95 threshold.
    # Never silently fall back to clustering ordinary sessions as anomalies.
    anomalous_traces = [t for t in traces if t.exceeded_threshold]

    cluster_surprisals: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    cluster_traces: dict[tuple[str, str, str], list[SessionTrace]] = defaultdict(list)
    for trace in anomalous_traces:
        key = (trace.prev_event, trace.dt_bucket, trace.breakpoint_event)
        cluster_surprisals[key].append(trace.breakpoint_surprisal)
        cluster_traces[key].append(trace)

    total_scored = len(traces)
    anomalous_count = len(anomalous_traces)
    clusters: list[BreakpointCluster] = []
    for (prev_ev, dt_b, bp_ev), vals in cluster_surprisals.items():
        count = len(vals)
        pct_flagged = (100.0 * count / anomalous_count) if anomalous_count > 0 else 0.0
        pct_all = (100.0 * count / total_scored) if total_scored > 0 else 0.0
        clusters.append(
            BreakpointCluster(
                prev_event=prev_ev,
                dt_bucket=dt_b,
                breakpoint_event=bp_ev,
                count=count,
                pct_flagged=pct_flagged,
                pct_dropoffs=pct_all,
                mean_surprisal=float(np.mean(vals)),
            )
        )

    # Rank by frequency descending, tie-breaking by mean surprisal descending
    clusters.sort(key=lambda c: (-c.count, -c.mean_surprisal))
    top_clusters = clusters[:top_k]

    # Select diverse sample traces round-robin across top anomalous clusters (up to sample_traces_count)
    sample_traces: list[SessionTrace] = []
    seen_sids: set[str] = set()
    if top_clusters:
        cluster_queues = [
            sorted(
                cluster_traces[(c.prev_event, c.dt_bucket, c.breakpoint_event)],
                key=lambda t: -t.breakpoint_surprisal,
            )
            for c in top_clusters
        ]
        round_idx = 0
        while len(sample_traces) < sample_traces_count:
            added_any = False
            for q in cluster_queues:
                if round_idx < len(q) and len(sample_traces) < sample_traces_count:
                    cand = q[round_idx]
                    if cand.session_id not in seen_sids:
                        sample_traces.append(cand)
                        seen_sids.add(cand.session_id)
                        added_any = True
            if not added_any:
                break
            round_idx += 1

    # Fill remaining slots from highest-surprisal anomalous traces only
    if len(sample_traces) < sample_traces_count:
        for cand in sorted(anomalous_traces, key=lambda t: -t.breakpoint_surprisal):
            if cand.session_id not in seen_sids:
                sample_traces.append(cand)
                seen_sids.add(cand.session_id)
            if len(sample_traces) >= sample_traces_count:
                break

    return {
        "total_non_converting_scored": total_scored,
        "anomalous_sessions_count": anomalous_count,
        "p95_threshold": p95_threshold,
        "top_transitions": top_clusters,
        "sample_traces": sample_traces,
        "all_traces_count": total_scored,
    }
