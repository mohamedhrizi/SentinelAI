"""Train the autoencoder and choose the alert threshold.

    python -m detector.train

Splits (KDDTest+ is never touched here; it is only used by detector.evaluate):
  KDDTrain+ --80/20 stratified--> train / val
  train benign -> fit preprocessor + autoencoder
  val benign   -> early stopping + threshold (a percentile of benign errors = target false-positive rate)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from detector import baseline
from detector.features import build_preprocessor, load, transform
from detector.model import Autoencoder, reconstruction_errors

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
SEED = 42


def main() -> None:
    p = argparse.ArgumentParser()
    # Converges around epoch ~200 (val loss still falling at 60); early stopping ends the run.
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--target-fpr", type=float, default=0.01,
                   help="fraction of benign val flows allowed above the threshold")
    args = p.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = load("KDDTrain+.txt")
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["is_attack"], random_state=SEED)
    train_ben, val_ben = train_df[train_df.is_attack == 0], val_df[val_df.is_attack == 0]

    pre = build_preprocessor().fit(train_ben)
    x_train = torch.from_numpy(transform(pre, train_ben))
    x_val_ben = torch.from_numpy(transform(pre, val_ben))
    print(f"train benign={len(x_train)}  val benign={len(x_val_ben)}  features={x_train.shape[1]}")

    model = Autoencoder(x_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    best, best_state, bad_epochs, history = float("inf"), None, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_train))
        total = 0.0
        for i in range(0, len(x_train), args.batch):
            xb = x_train[perm[i:i + args.batch]]
            loss = loss_fn(model(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        train_loss = total / len(x_train)
        val_loss = reconstruction_errors(model, x_val_ben).mean().item()
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        flag = ""
        if val_loss < best * 0.999:  # require a real improvement, not float noise
            best, bad_epochs, flag = val_loss, 0, " *"
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        print(f"epoch {epoch:2d}  train={train_loss:.6f}  val_benign={val_loss:.6f}{flag}")
        if bad_epochs >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
    model.load_state_dict(best_state)
    print(f"trained in {time.time() - t0:.0f}s, best val_benign={best:.6f}")

    # Threshold: the (1 - target_fpr) quantile of benign validation scores.
    val_scores = reconstruction_errors(model, x_val_ben).mean(1).numpy()
    threshold = float(np.quantile(val_scores, 1 - args.target_fpr))

    # Validation detection rate (attacks here are the same 22 types as training -> optimistic).
    val_att = torch.from_numpy(transform(pre, val_df[val_df.is_attack == 1]))
    val_recall = float((reconstruction_errors(model, val_att).mean(1).numpy() > threshold).mean())
    print(f"threshold={threshold:.6f} (target FPR {args.target_fpr:.1%})  val attack recall={val_recall:.3f}")

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(pre, ARTIFACTS / "preprocessor.joblib")
    torch.save(model.state_dict(), ARTIFACTS / "autoencoder.pt")
    meta = {
        "n_features": x_train.shape[1],
        "feature_names": list(pre.get_feature_names_out()),
        "threshold": threshold,
        "target_fpr": args.target_fpr,
        "val_attack_recall": val_recall,
        "val_benign_score_quantiles": {q: float(np.quantile(val_scores, q)) for q in (0.5, 0.9, 0.95, 0.99, 0.999)},
        "history": history,
        "args": vars(args),
        "seed": SEED,
    }
    (ARTIFACTS / "detector.json").write_text(json.dumps(meta, indent=2))
    (ARTIFACTS / "baseline.json").write_text(json.dumps(baseline.build(df[df.is_attack == 0])))
    print(f"saved artifacts to {ARTIFACTS}")


if __name__ == "__main__":
    main()
