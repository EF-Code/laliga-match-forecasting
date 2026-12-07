"""Inspect the released split IDs and score a training-only class-prior baseline."""
import argparse
import io
import json
import urllib.request
from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = "https://huggingface.co"
REPO = "NewSonnet/laliga-football-match-forecasting"
REQUIRED = ["match_id", "date", "season", "result", "home_goals", "away_goals"]
SPLITS = ("train", "validation", "test")
LABELS = ("A", "D", "H")

def read(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Pinned Hub dataset commit.")
    args = parser.parse_args()
    frames = {}
    for split in SPLITS:
        url = f"{ROOT}/datasets/{REPO}/resolve/{args.revision}/data/{split}-00000-of-00001.parquet"
        frame = pq.read_table(io.BytesIO(read(url)), columns=REQUIRED).to_pandas()
        assert frame[REQUIRED].notna().all().all()
        assert frame["match_id"].is_unique
        assert frame["date"].is_monotonic_increasing
        observed = np.select([frame.home_goals > frame.away_goals, frame.home_goals < frame.away_goals], ["H", "A"], default="D")
        assert (observed == frame.result).all()
        frames[split] = frame
    for early, late in combinations(SPLITS, 2):
        assert not set(frames[early].match_id).intersection(frames[late].match_id)
        assert frames[early].date.max() < frames[late].date.min()
    counts = frames["train"].result.value_counts().reindex(LABELS)
    assert counts.notna().all() and counts.sum() == len(frames["train"])
    probs = counts.to_numpy() / counts.sum()
    winner = LABELS[int(probs.argmax())]
    summary = {"revision": args.revision, "label_order": LABELS, "training_class_prior": probs.tolist(), "majority_class": winner, "splits": {}}
    for split, frame in frames.items():
        idx = frame.result.map(dict(zip(LABELS, range(len(LABELS))))).to_numpy()
        targets = np.eye(len(LABELS))[idx]
        summary["splits"][split] = {
            "rows": len(frame), "first_date": str(frame.date.min()), "last_date": str(frame.date.max()),
            "accuracy": float((frame.result == winner).mean()),
            "log_loss": float(-np.log(probs[idx]).mean()),
            "multiclass_brier": float(((targets - probs) ** 2).sum(axis=1).mean()),
        }
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
