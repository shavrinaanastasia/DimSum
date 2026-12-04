"""Choose a repeat-purchase rank offset on June and evaluate it on September."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "final_project/local"
DISCOUNTS = 1 / np.log2(np.arange(2, 12))


def score(tx, protocol, predictions, offsets):
    users = protocol["users"]
    frame = pd.read_csv(predictions).sort_values(["user_id", "rank"])
    eligible = set(protocol["eligible_assets"])
    assert set(frame.user_id) == set(users) and set(frame.ISIN) <= eligible
    assert (frame.groupby("user_id").ISIN.nunique() == 10).all()
    assert np.array_equal(frame["rank"].to_numpy().reshape(-1, 10),
                          np.tile(np.arange(1, 11), (len(users), 1)))
    pairs = pd.MultiIndex.from_frame(frame[["user_id", "ISIN"]])
    past = tx[tx.timestamp < protocol["cutoff"]]
    future = tx[(tx.timestamp >= protocol["cutoff"]) & (tx.timestamp < protocol["end_exclusive"])
                & tx.ISIN.isin(eligible)].drop_duplicates(["customerID", "ISIN"])
    keys = ["customerID", "ISIN"]
    seen = pairs.isin(pd.MultiIndex.from_frame(past[keys])).reshape(-1, 10)
    hits = pairs.isin(pd.MultiIndex.from_frame(future[keys])).reshape(-1, 10)
    counts = future.groupby("customerID").size().reindex(frame.user_id.unique(), fill_value=0)
    ideal = np.r_[1, DISCOUNTS.cumsum()][counts.clip(upper=10)]
    scores = {}
    for offset in offsets:
        order = np.argsort(np.arange(10) - offset * seen, axis=1, kind="stable")
        scores[offset] = (np.take_along_axis(hits, order, axis=1) @ DISCOUNTS) / ideal
    # Stratify by how often recent purchases revisited an asset bought on an earlier day.
    days = past[keys + ["timestamp"]].drop_duplicates()
    first = days.groupby(keys).timestamp.transform("min")
    recent = days.timestamp >= str((pd.Timestamp(protocol["cutoff"]) - pd.Timedelta(days=180)).date())
    activity = days.loc[recent, ["customerID"]].assign(repeat=(days.timestamp > first)[recent])
    rates = activity.groupby("customerID").repeat.agg(["sum", "size"])
    rates = ((rates["sum"] + 1) / (rates["size"] + 2)).reindex(frame.user_id.unique()).fillna(.5)
    bins = np.digitize(rates, [.33, .67])
    return scores, counts.gt(0).to_numpy(), bins


if __name__ == "__main__":
    tx = pd.read_csv(ROOT / "data/FAR-Trans/transactions.csv")
    tx = tx[tx.transactionType.eq("Buy") & tx.transactionID.ge(0)]
    june = json.loads((ROOT / "hw3/outputs/D0_full/starter_protocol.json").read_text())
    grid = [0, -.5, .5, -1.5, 1.5, -2.5, 2.5, -4.5, 4.5]
    scores, mask, bins = score(tx, june, LOCAL / "filtered_d0.csv", grid)
    weight = max(grid, key=lambda w: scores[w].mean())
    print("June means", {w: round(v.mean(), 8) for w,v in scores.items()}, "selected", weight, flush=True)
    offsets = [max(grid, key=lambda w: scores[w][bins == b].mean()) for b in range(3)]
    print("June offsets by historical repeat rate", offsets, flush=True)
    sept = json.loads((ROOT / "hw3/outputs/baseline_full_2021-09-01/protocol.json").read_text())
    scores, mask, bins = score(tx, sept, LOCAL / "frozen_sept.csv", set([0, weight] + offsets))
    scores["personalized"] = np.choose(bins, [scores[w] for w in offsets])
    weight = "personalized"
    delta = scores[weight] - scores[0]
    rng = np.random.default_rng(42)
    interval = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(5000)], [.025,.975])
    print("September", len(mask), mask.sum(), "control", scores[0].mean(), scores[0][mask].mean(),
          "adjusted", scores[weight].mean(), scores[weight][mask].mean(), "delta CI", interval)

