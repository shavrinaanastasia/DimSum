"""Score fixed June development predictions after generation, using teaching labels."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_rankings import validate


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "final_project/local"
    path = out / "filtered_d0.csv"
    predictions = pd.read_csv(path)
    tx = pd.read_csv(root / "data/FAR-Trans/transactions.csv").drop_duplicates()
    discounts = 1 / np.log2(np.arange(2, 12))
    results = {}
    for cohort in ("D0_full", "T100_full"):
        folder = root / "hw3/outputs" / cohort
        protocol = json.loads((folder / "starter_protocol.json").read_text())
        users = protocol["users"]
        rows = predictions[predictions.user_id.isin(users)]
        rankings_path = out / f"checked_{cohort}.csv"
        rows.to_csv(rankings_path, index=False)
        validate(rankings_path, protocol, "main")
        future = tx[(tx.transactionID >= 0) & tx.transactionType.eq("Buy")
                    & tx.timestamp.ge(protocol["cutoff"]) & tx.timestamp.lt(protocol["end_exclusive"])
                    & tx.ISIN.isin(protocol["eligible_assets"])]
        truth = future.groupby("customerID").ISIN.agg(set).to_dict()
        def scores_for(ranked):
            values = {}
            for uid, group in ranked.groupby("user_id"):
                relevant = truth.get(uid, set())
                hits = group.sort_values("rank").ISIN.isin(relevant)
                values[uid] = (discounts @ hits / discounts[:len(relevant)].sum()) if relevant else 0.
            return pd.Series(values)
        mask = np.array([bool(truth.get(u)) for u in users])
        reference = pd.read_json(folder / "per_user.json").pivot(
            index="user_id", columns="method", values="ndcg_at_10").loc[users]
        reference["filtered"] = scores_for(rows)
        historical = pd.read_csv(folder / "predictions.csv")
        replay = scores_for(historical[historical.method.eq("main")])
        np.testing.assert_allclose(replay.loc[users], reference["main"], atol=1e-12, rtol=0)
        if "rebuy_assetllm" not in reference:
            fast = pd.read_csv(root / "hw3/outputs/dev_fast_2021-06-01/per_user.csv")
            reference["rebuy_assetllm"] = fast[fast.method.eq("rebuy_assetllm")].set_index("user_id").ndcg_at_10
        if reference.isna().any().any():
            raise ValueError("Incomplete comparison")
        old_counts = pd.read_json(folder / "per_user.json").query("method == 'main'").set_index("user_id")
        assert all(len(truth.get(u, ())) == old_counts.at[u, "relevant_count"] for u in users)
        print(cohort, len(users), int(mask.sum()))
        table = reference.loc[:, ["filtered", "main", "rebuy_assetllm", "latest_buy", "latest_buy_or_sell", "cbf", "popularity"]]
        print(pd.DataFrame({"all":table.mean(), "nonempty":table[mask].mean()}).round(6))
        summary = {"users":len(users), "nonempty":int(mask.sum()), "all":table.mean().to_dict(),
                   "nonempty_mean":table[mask].mean().to_dict(), "paired_nonempty":{}}
        for name in ("main", "rebuy_assetllm", "latest_buy"):
            delta = (table.filtered - table[name])[mask].to_numpy()
            rng = np.random.default_rng(42)
            means = np.concatenate([rng.choice(delta, (100, len(delta))).mean(axis=1) for _ in range(100)])
            summary["paired_nonempty"][name] = [float(delta.mean()), *np.quantile(means, [.025, .975]).tolist()]
        results[cohort] = summary
    (out / "filtered_scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
