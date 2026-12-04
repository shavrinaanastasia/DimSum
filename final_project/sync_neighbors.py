"""Test a synchronized-trading neighbor signal for sparse purchase histories."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "final_project/local"
DISCOUNT = 1 / np.log2(np.arange(2, 12))


def experiment(tx, cutoff, weights, protocol=None, baseline=None):
    date = pd.Timestamp(cutoff)
    past = tx[tx.timestamp < date].copy()
    items = pd.Index(sorted(protocol["eligible_assets"] if protocol else past.ISIN.unique()))
    past = past[past.ISIN.isin(items)]
    users = pd.Index(sorted(past.customerID.unique()))
    u = users.get_indexer(past.customerID)
    i = items.get_indexer(past.ISIN)
    age = (date - past.timestamp).dt.days.to_numpy()
    def matrix(col, values, size):
        return sparse.csr_matrix((values, (u, col)), shape=(len(users), size))
    history = matrix(i, np.exp2(-age / 60), len(items))
    recent = matrix(i, np.exp2(-age / 21), len(items))
    day_item, codes = pd.factorize(past.timestamp.astype(str) + past.ISIN)
    sync = matrix(day_item, np.ones(len(u)), len(codes))
    sync.data[:] = 1
    df = np.asarray(sync.sum(axis=0)).ravel()
    sync = normalize(sync.multiply(np.log1p(len(users) / df)).tocsr())
    future = tx[tx.timestamp.between(date, date + pd.Timedelta(days=30), inclusive="left")
                & tx.ISIN.isin(items)].groupby("customerID").ISIN.agg(set)
    roster = protocol["users"] if protocol else users
    ranked = baseline.sort_values("rank").groupby("user_id").ISIN.agg(list) if baseline is not None else None
    totals = np.zeros((len(roster), len(weights)))
    changed = 0
    nonempty = 0
    pop = np.asarray(recent.sum(axis=0)).ravel()
    for n, uid in enumerate(roster):
        row = users.get_indexer([uid])[0]
        own = history.getrow(row).toarray()[0] if row >= 0 else np.zeros(len(items))
        if ranked is None:
            order = np.argsort(-(own + .05 * pop / pop.max()), kind="stable")[:10]
        else:
            order = items.get_indexer(ranked[uid])
        base = np.zeros(len(items))
        base[order] = 1 / np.arange(1, 11)
        peer = np.zeros(len(items))
        if any(weights) and row >= 0 and 0 < np.count_nonzero(own) <= 4:
            sim = (sync[row] @ sync.T).tocoo()
            other = sim.col != row
            ids, vals = sim.col[other], sim.data[other]
            top = np.argsort(-vals, kind="stable")[:30]
            if len(top):
                peer = np.asarray(recent[ids[top]].T @ vals[top]**2).ravel()
                peer[own > 0] = 0
                peer /= max(peer.max(), 1e-12)
        relevant = future.get(uid, set())
        nonempty += bool(relevant)
        for j, weight in enumerate(weights):
            result = np.argsort(-(base + weight * peer), kind="stable")[:10]
            if weight and not np.array_equal(result, order):
                changed += 1
            if relevant:
                totals[n,j] = DISCOUNT @ items[result].isin(relevant) / DISCOUNT[:len(relevant)].sum()
    return totals, nonempty, changed


if __name__ == "__main__":
    tx = pd.read_csv(ROOT / "data/FAR-Trans/transactions.csv").drop_duplicates()
    tx = tx[(tx.transactionID >= 0) & tx.transactionType.eq("Buy")].copy()
    tx.timestamp = pd.to_datetime(tx.timestamp)
    weights = [0, .08, .14, .22, .35]
    pilot, _, _ = experiment(tx, "2021-05-01", weights)
    best = weights[np.argmax(pilot.mean(axis=0))]
    print("May means", dict(zip(weights, pilot.mean(axis=0))), flush=True)
    protocol = json.loads((ROOT / "hw3/outputs/D0_full/starter_protocol.json").read_text())
    scores, nonempty, changed = experiment(tx, protocol["cutoff"], [0, best], protocol,
                                           pd.read_csv(LOCAL / "filtered_d0.csv"))
    delta = scores[:,1] - scores[:,0]
    rng = np.random.default_rng(42)
    ci = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(3000)], [.025,.975])
    print("June weight", best, "users", len(delta), "nonempty", nonempty, "changed", changed,
          "all", scores.mean(axis=0), "nonempty means", scores.sum(axis=0)/nonempty, "paired CI", ci)
