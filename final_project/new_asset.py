"""Score unseen assets from historical first-purchase transitions between trading days."""
import numpy as np
import pandas as pd


def transition_feature(data, split, frame):
    buys = data["tx"]
    buys = buys.loc[(buys.ts < split.cutoff) & (buys.transactionType == "Buy")
                    & (buys.transactionID >= 0) & buys.ISIN.isin(split.item_ix),
                    ["customerID", "ts", "ISIN"]].drop_duplicates()
    buys["item"] = buys.ISIN.map(split.item_ix)
    # Use one deterministic anchor per trading day so same-day ties imply no chronology.
    days = (buys.groupby(["customerID", "ts"]).item.min().rename("anchor")
            .reset_index().sort_values(["customerID", "ts"]))
    days["previous"] = days.groupby("customerID").anchor.shift()
    first = buys.sort_values("ts").drop_duplicates(["customerID", "item"])
    events = first.merge(days, on=["customerID", "ts"]).dropna(subset=["previous"])
    size = len(split.items)
    counts = np.zeros((size, size))
    np.add.at(counts, (events.previous.astype(int), events.item), 1)
    prior = (counts.sum(axis=0) + 1) / (counts.sum() + size)
    probs = (counts + 20 * prior) / (counts.sum(axis=1, keepdims=True) + 20)
    anchors = frame.user.map(days.drop_duplicates("customerID", keep="last").set_index("customerID").anchor)
    score = np.zeros(len(frame))
    use = anchors.notna() & frame.n_buy.eq(0)
    score[use] = probs[anchors[use].astype(int), frame.loc[use, "item"]]
    return score.astype(np.float32)
