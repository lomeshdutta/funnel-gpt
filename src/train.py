"""Happy-path pretraining loop, validation P95 threshold, and checkpointing."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import create_dataloader
from src.model import GPTModel, MODEL_PRESETS
from src.score import compute_event_surprisals_batch
from src.tokenizer import EventTokenizer, load_sessions_from_csv


def select_device() -> torch.device:
    """Auto-detect Apple Silicon MPS, CUDA, or CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def split_sessions_by_goal(
    sessions: dict[str, list[tuple[datetime, str]]],
    goal_event: str,
) -> tuple[dict[str, list[tuple[datetime, str]]], dict[str, list[tuple[datetime, str]]]]:
    """Partition sessions into converting (containing goal_event) and non-converting."""
    converting: dict[str, list[tuple[datetime, str]]] = {}
    non_converting: dict[str, list[tuple[datetime, str]]] = {}
    for sid, events in sessions.items():
        if any(ev == goal_event for _, ev in events):
            converting[sid] = events
        else:
            non_converting[sid] = events
    return converting, non_converting


def _evaluate_loss(
    model: GPTModel,
    loader: torch.utils.data.DataLoader[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=pad_id,
            )
            total_loss += float(loss.item())
            total_batches += 1
    return total_loss / max(1, total_batches)


def train_funnel_gpt(
    csv_path: str | Path,
    goal_event: str,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    artifacts_dir: str | Path = "artifacts",
    seed: int = 42,
    device: torch.device | None = None,
    model_size: str = "mini",
    verbose: bool = False,
) -> dict[str, Any]:
    """Train Funnel-GPT on converting sessions and persist model, tokenizer, and metrics."""
    if model_size not in MODEL_PRESETS:
        raise ValueError(f"Unknown model_size '{model_size}'. Choose from {sorted(MODEL_PRESETS)}.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    resolved_device = device if device is not None else select_device()

    all_sessions = load_sessions_from_csv(csv_path)
    converting, non_converting = split_sessions_by_goal(all_sessions, goal_event)

    if len(converting) < 3:
        raise ValueError(
            f"Need at least 3 converting sessions containing goal '{goal_event}', found {len(converting)}."
        )

    # Chronological 80/10/10 split (train / val / strictly untouched future test)
    conv_sids_chrono = sorted(converting.keys(), key=lambda sid: (converting[sid][0][0], sid))
    n_conv = len(conv_sids_chrono)
    train_end = max(1, int(round(0.8 * n_conv)))
    val_end = max(train_end + 1, int(round(0.9 * n_conv)))
    if val_end >= n_conv:
        val_end = n_conv - 1
        train_end = max(1, val_end - 1)

    train_sids = conv_sids_chrono[:train_end]
    val_sids = conv_sids_chrono[train_end:val_end]
    test_sids = conv_sids_chrono[val_end:]

    val_cutoff_ts = converting[val_sids[0]][0][0].isoformat()
    test_cutoff_ts = converting[test_sids[0]][0][0].isoformat()

    # Fit tokenizer exclusively on chronological training converting sessions (zero leakage)
    tokenizer = EventTokenizer().fit(converting[sid] for sid in train_sids)

    train_encoded = [tokenizer.encode_session(converting[sid]) for sid in train_sids]
    val_encoded = [tokenizer.encode_session(converting[sid]) for sid in val_sids]

    cfg = dict(MODEL_PRESETS[model_size])
    cfg["vocab_size"] = tokenizer.vocab_size

    train_loader = create_dataloader(
        encoded_sessions=train_encoded,
        context_length=cfg["context_length"],
        pad_id=tokenizer.pad_id,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = create_dataloader(
        encoded_sessions=val_encoded,
        context_length=cfg["context_length"],
        pad_id=tokenizer.pad_id,
        batch_size=batch_size,
        shuffle=False,
    )

    model = GPTModel(cfg).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
    )

    epoch_history: list[dict[str, float]] = []
    final_train_loss = 0.0
    final_val_loss = 0.0
    best_val_loss = float("inf")
    best_state_dict: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(resolved_device)
            targets = targets.to(resolved_device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=tokenizer.pad_id,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        final_train_loss = running_loss / max(1, n_batches)
        final_val_loss = _evaluate_loss(model, val_loader, tokenizer.pad_id, resolved_device)
        if final_val_loss < best_val_loss:
            best_val_loss = final_val_loss
            best_state_dict = deepcopy(model.state_dict())

        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(final_train_loss, 5),
                "val_loss": round(final_val_loss, 5),
                "lr": round(current_lr, 6),
            }
        )
        if verbose:
            print(
                f"  Epoch {epoch:2d}/{epochs} | train_loss={final_train_loss:.4f} "
                f"| val_loss={final_val_loss:.4f} | lr={current_lr:.6f}",
                flush=True,
            )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        final_val_loss = best_val_loss

    # Calibrate BOTH event-level P95 and session-level P95 (max mid-session surprisal per session)
    # on validation converting sessions. Session-level P95 targets a ~5% false-alarm rate per session
    # regardless of session length.
    val_event_surprisals = compute_event_surprisals_batch(
        model=model,
        encoded_sessions=val_encoded,
        pad_id=tokenizer.pad_id,
        context_length=cfg["context_length"],
        device=resolved_device,
    )
    flat_val_surprisals = [s for sess in val_event_surprisals for s in sess]
    p95_event_threshold = (
        float(np.percentile(flat_val_surprisals, 95)) if flat_val_surprisals else 0.0
    )

    session_max_surprisals: list[float] = []
    for sess in val_event_surprisals:
        if not sess:
            continue
        mid = sess[1:] if len(sess) > 1 else sess
        session_max_surprisals.append(float(max(mid)))
    p95_session_threshold = (
        float(np.percentile(session_max_surprisals, 95)) if session_max_surprisals else p95_event_threshold
    )
    p95_threshold = p95_session_threshold

    total_sessions = len(all_sessions)
    conversion_rate = (100.0 * len(converting) / total_sessions) if total_sessions > 0 else 0.0

    metrics: dict[str, Any] = {
        "goal_event": goal_event,
        "model_size": model_size,
        "split_mode": "chronological_80_10_10",
        "val_cutoff_ts": val_cutoff_ts,
        "test_cutoff_ts": test_cutoff_ts,
        "device": str(resolved_device),
        "total_sessions": total_sessions,
        "converting_sessions": len(converting),
        "train_converting_sessions": len(train_sids),
        "val_converting_sessions": len(val_sids),
        "test_converting_sessions": len(test_sids),
        "non_converting_sessions": len(non_converting),
        "conversion_rate_pct": round(conversion_rate, 2),
        "vocab_size": tokenizer.vocab_size,
        "param_count": model.count_parameters(),
        "epochs": epochs,
        "final_train_loss": round(final_train_loss, 5),
        "final_val_loss": round(final_val_loss, 5),
        "p95_threshold": round(p95_threshold, 5),
        "p95_session_threshold": round(p95_session_threshold, 5),
        "p95_event_threshold": round(p95_event_threshold, 5),
        "epoch_history": epoch_history,
    }

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer.save(out_dir / "tokenizer.json")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "p95_threshold": p95_threshold,
            "p95_session_threshold": p95_session_threshold,
            "p95_event_threshold": p95_event_threshold,
            "val_cutoff_ts": val_cutoff_ts,
            "test_cutoff_ts": test_cutoff_ts,
            "goal_event": goal_event,
        },
        out_dir / "model.pt",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    return {
        "model": model,
        "tokenizer": tokenizer,
        "metrics": metrics,
        "p95_threshold": p95_threshold,
        "device": resolved_device,
        "non_converting_sessions": non_converting,
        "artifacts_dir": out_dir,
    }
