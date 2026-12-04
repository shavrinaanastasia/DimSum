"""Select a cold-start rule historically and evaluate the complete development roster."""
import json
import time
import numpy as np
import pandas as pd

from cold_policy import alternatives, load_sales
from specialists import (ROOT, LOCAL, Snapshot, cohort_protocol, evaluate, labels, load, prepare,
                         summary, write_predictions)


def main():
    data = load()
    sales = load_sales()
    accumulated = {}
    report = {"selection":{}, "evaluation":{}}
    for date in pd.date_range("2021-02-01","2021-05-01",freq="MS"):
        cutoff = str(date.date())
        available = data[2]
        snap = Snapshot(data[0], data[1], available[available < cutoff].index, cutoff)
        cold = sorted(set(data[1].loc[data[1].ts < cutoff, "customerID"]) - set(snap.users))
        truth = labels(data[0], snap.items, cutoff, date+pd.Timedelta(days=30))
        ranks = alternatives(data, sales, snap, cutoff, cold)
        means = {}
        for method, rank in ranks.items():
            scores = evaluate(rank, cold, truth)
            means[method] = scores.mean()
            accumulated[method] = accumulated.get(method, 0.) + scores.sum()
        report["selection"][cutoff] = dict(users=len(cold), active=sum(u in truth for u in cold), means=means)
    method = max(accumulated,key=accumulated.get)
    report["cold_policy"] = method
    weight = json.loads((LOCAL / "specialist_results.json").read_text())["june"]["weight"]
    if weight != 0:
        raise ValueError("Expected June-selected original warm reranker")
    print("Selected", method, accumulated, flush=True)
    for name, path, warm_file in [
        ("june","D0_full/starter_protocol.json","filtered_d0.csv"),
        ("september","baseline_full_2021-09-01/protocol.json","frozen_sept.csv"),
        ("december","baseline_full_2021-12-01/protocol.json","frozen_dec.csv")]:
        start = time.perf_counter()
        proto = json.loads((ROOT / "hw3/outputs" / path).read_text())
        snap = prepare(data, proto)
        cold = sorted(set(data[1].loc[data[1].ts < proto["cutoff"], "customerID"]) - set(snap.users))
        users = proto["users"] + cold
        full = cohort_protocol(proto, users, "all")
        warm = pd.read_csv(LOCAL / warm_file).sort_values("rank").groupby("user_id").ISIN.agg(list).to_dict()
        policies = alternatives(data, sales, snap, proto["cutoff"], cold)
        base = warm | policies["popularity"]
        combined = warm | policies[method]
        (LOCAL / f"combined_{name}_protocol.json").write_text(json.dumps(full))
        write_predictions(LOCAL / f"combined_{name}.csv", combined, full)
        elapsed = time.perf_counter()-start
        truth = labels(data[0], snap.items, proto["cutoff"], proto["end_exclusive"])
        metrics = {"assembly_seconds_with_saved_warm":elapsed}
        for group, ids in {"all":users,"warm":proto["users"],"cold":cold,
                           "cold_profile":[u for u in cold if u in snap.profiles],
                           "cold_no_profile":[u for u in cold if u not in snap.profiles]}.items():
            if ids:
                mask = np.array([u in truth for u in ids])
                metrics[group] = summary(evaluate(base, ids, truth), evaluate(combined, ids, truth), mask)
        report["evaluation"][name] = metrics
        print(name, metrics["all"], metrics["cold"], flush=True)
        (LOCAL / "combined_results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
