"""Exploratory June-only reranking comparison on the frozen development shortlists."""
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve

import fkn_run as f
from data import ndcg10


def main():
    date, end = "2021-06-01", "2021-07-31"
    data = f.as_of(f.r.load_raw(f.DATA), end, "starter")
    split = f.r.make_split(data, date, end)
    buys = split.past.loc[split.past.transactionType.eq("Buy"), ["customerID", "ISIN"]].drop_duplicates()
    known = set(data["customers"].loc[data["customers"].ts < date, "customerID"])
    _, official_users = f.read_protocol()
    reserved = set(official_users)
    roster = sorted((set(buys.customerID) & known) - reserved)
    frame = f.frame(data, date)
    frame = frame.loc[frame.user.isin(roster)].sort_values(["user", "item"], kind="stable").copy()
    assert np.array_equal(np.asarray(split.items)[frame.item], frame.asset_id)
    active = sorted(set(roster) & set(split.truth))
    assert len(roster) == 9965 and len(active) == 1697 and set(frame.user) == set(active)
    assert frame.groupby("user").item.nunique().min() >= 10 and not frame.duplicated(["user", "item"]).any()

    user_ix, users = pd.factorize(buys.customerID)
    histories = sparse.csr_matrix((np.ones(len(buys)), (user_ix, buys.ISIN.map(split.item_ix))),
                                  shape=(len(users), len(split.items)))
    h = histories[users.get_indexer(active)].toarray()
    co = (histories.T @ histories).toarray()
    support = co.diagonal().copy()
    np.fill_diagonal(co, 0)
    confidence = co / np.maximum(support[:, None], 1)
    assoc = np.stack([confidence[seen > 0].max(axis=0) for seen in h])

    # Weighted co-buy graph, uniform restart over the investor's prior buys.
    # An isolated item keeps its mass. Solve the stationary distribution directly.
    deg = co.sum(axis=1)
    graph = co / np.maximum(deg[:, None], 1)
    isolated = np.flatnonzero(deg == 0)
    graph[isolated, isolated] = 1
    restart = h / h.sum(axis=1, keepdims=True)
    pr = solve(np.eye(len(co)) - 0.85 * graph.T, 0.15 * restart.T).T
    np.testing.assert_allclose(pr.sum(axis=1), 1)
    rr = pd.Index(active).get_indexer(frame.user)
    ii = frame.item.to_numpy()
    frame["association"] = assoc[rr, ii]
    frame["pagerank"] = pr[rr, ii]
    frame["incumbent"] = f.incumbent_rank(frame)
    methods = ["a_tfidf_prof", "a_llm_prof", "uknn", "itemknn", "ease", "mf", "association", "pagerank", "incumbent"]
    out = {}
    for method in methods:
        assert np.isfinite(frame[method]).all()
        top = f.rank(frame, frame[method]).groupby("user").item.agg(list)
        values = [ndcg10(top[u], split.truth[u]) for u in active]
        out[method] = {"all": sum(values) / len(roster), "buyers": np.mean(values)}
    frozen = json.loads((f.OUT / "development.json").read_text())["baseline_30day"]
    np.testing.assert_allclose(out["incumbent"]["all"], frozen, rtol=0, atol=1e-12)
    result = {"cutoff": date, "end_exclusive": end, "users": len(roster), "buyers": len(active),
              "candidate_rows_for_buyers": len(frame), "metrics": out}
    print(json.dumps(result, indent=2))
    (f.LOCAL / "june_signals_replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
