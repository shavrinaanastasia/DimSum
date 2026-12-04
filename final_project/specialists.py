"""Full-universe repeat and discovery models and a first-purchase cold-start model."""
import argparse
import json
import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

from check_rankings import validate
from history import approved_profiles

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "final_project/local"
DATA = ROOT / "data/FAR-Trans"
DISCOUNT = 1 / np.log2(np.arange(2, 12))
BLOCK = 32


def load():
    buys = pd.read_csv(DATA / "transactions.csv").drop_duplicates()
    buys = buys[buys.transactionType.eq("Buy") & buys.transactionID.ge(0)].copy()
    buys["ts"] = pd.to_datetime(buys.timestamp)
    profiles = pd.read_csv(DATA / "customer_information.csv")
    profiles["ts"] = pd.to_datetime(profiles.timestamp)
    assets = pd.read_csv(DATA / "asset_information.csv", usecols=["ISIN", "timestamp"])
    prices = pd.read_csv(DATA / "close_prices.csv", usecols=["ISIN", "timestamp", "closePrice"])
    available = pd.concat([assets.groupby("ISIN").timestamp.min(),
                           prices[prices.closePrice.gt(0)].groupby("ISIN").timestamp.min()],
                          axis=1).dropna().max(axis=1)
    return buys, profiles, available


class Snapshot:
    def __init__(self, buys, profiles, items, cutoff):
        self.items = pd.Index(sorted(items))
        past = buys[(buys.ts < cutoff) & buys.ISIN.isin(items)].copy()
        self.users = pd.Index(sorted(past.customerID.unique()))
        row = self.users.get_indexer(past.customerID)
        col = self.items.get_indexer(past.ISIN)
        age = (pd.Timestamp(cutoff) - past.ts).dt.days.to_numpy()
        shape = (len(self.users), len(self.items))
        def counts(values):
            return sparse.csr_matrix((values.astype("float32"), (row, col)), shape=shape)
        self.count = counts(np.ones(len(row)))
        self.decay = counts(np.exp2(-age / 60))
        last = past.groupby(["customerID", "ISIN"]).ts.max().reset_index()
        self.age = sparse.csr_matrix(((pd.Timestamp(cutoff) - last.ts).dt.days,
                                      (self.users.get_indexer(last.customerID),
                                       self.items.get_indexer(last.ISIN))), shape=shape)
        binary = self.count.sign()
        pop = np.asarray(binary.sum(axis=0)).ravel()
        self.cosine = (binary.T @ binary).toarray() / np.sqrt((pop[:,None]+5)*(pop+5))
        np.fill_diagonal(self.cosine, 0)
        self.stats = [pop, *[np.bincount(col, weights=(age <= d), minlength=len(items))
                             for d in (7, 30, 90, 365)]]
        first = past[past.ts.eq(past.groupby("customerID").ts.transform("min"))].drop_duplicates(
            ["customerID", "ISIN"])
        self.profiles = approved_profiles(profiles, cutoff).set_index("customerID").riskLevel.dropna()
        first = first.assign(weight=np.exp2(-(pd.Timestamp(cutoff)-first.ts).dt.days / 90),
                             risk=first.customerID.map(self.profiles))
        total = first.groupby("ISIN").weight.sum().reindex(self.items, fill_value=0).to_numpy()
        self.first = total / max(total.sum(), 1)
        self.by_risk = {}
        for risk, group in first.groupby("risk"):
            scores = group.groupby("ISIN").weight.sum().reindex(self.items, fill_value=0).to_numpy()
            self.by_risk[risk] = (scores + 30*self.first) / (scores.sum()+30)

    def features(self, ids):
        rows = self.users.get_indexer(ids)
        if (rows < 0).any():
            raise ValueError("Unknown warm investor")
        cnt = self.count[rows].toarray()
        decay = self.decay[rows].toarray()
        ages = self.age[rows].toarray()
        neighbor = self.decay[rows] @ self.cosine
        size = (cnt > 0).sum(axis=1, keepdims=True)
        profile = np.stack([self.by_risk.get(self.profiles.get(uid), self.first) for uid in ids])
        columns = [cnt, decay, np.where(cnt > 0, ages, 10000), size, cnt.sum(axis=1, keepdims=True),
                   decay.sum(axis=1, keepdims=True), neighbor, profile, self.first, *self.stats]
        return np.stack(np.broadcast_arrays(*columns), axis=-1).astype("float32"), cnt > 0

    def cold(self, uid):
        prob = self.by_risk.get(self.profiles.get(uid), self.first)
        return self.items[np.argsort(-prob, kind="stable")[:10]].tolist()


def labels(buys, items, cutoff, end):
    future = buys[(buys.ts >= cutoff) & (buys.ts < end) & buys.ISIN.isin(items)]
    return future.groupby("customerID").ISIN.agg(set).to_dict()


def train(data, cutoff, out):
    buys, profiles, available = data
    rng = np.random.default_rng(42)
    batches = {True: [], False: []}
    for month in range(1, 13):
        start = pd.Timestamp(cutoff) - pd.DateOffset(months=month)
        end = min(start + pd.Timedelta(days=30), pd.Timestamp(cutoff))
        date = str(start.date())
        snap = Snapshot(buys, profiles, available[available < date].index, date)
        truth = labels(buys, snap.items, start, end)
        users = sorted(set(truth) & set(snap.users))
        for pos in range(0, len(users), BLOCK):
            ids = users[pos:pos+BLOCK]
            x, seen = snap.features(ids)
            y = np.stack([snap.items.isin(truth[u]) for u in ids])
            for repeat, batches_for_model in batches.items():
                keep = seen == repeat
                if not repeat:
                    keep &= y | (rng.random(y.shape) < .06)
                batches_for_model.append((x[keep], y[keep]))
    out.mkdir(parents=True, exist_ok=True)
    for repeat, parts in batches.items():
        x, y = [np.concatenate(col) for col in zip(*parts)]
        weights = np.where(y | repeat, 1., 1/.06)
        model = lgb.train(dict(objective="binary", verbosity=-1, num_threads=4,
                               learning_rate=.04, num_leaves=23, min_data_in_leaf=50, seed=42),
                          lgb.Dataset(x, label=y.astype(int), weight=weights), 180)
        model.save_model(str(out / f"specialist-{int(repeat)}.txt"))
    (out / "training.json").write_text(json.dumps({"cutoff":cutoff}))


def prepare(data, protocol):
    buys, profiles, _ = data
    return Snapshot(buys, profiles, protocol["eligible_assets"], protocol["cutoff"])


def rankings(snap, protocol, baseline, models, weights):
    if protocol["exclude_seen"] or protocol["k"] != 10:
        raise ValueError("Expected repeat-allowed Top-10")
    if json.loads((models / "training.json").read_text())["cutoff"] > protocol["cutoff"]:
        raise ValueError("Model was trained past the prediction cutoff")
    ref = pd.read_csv(baseline)
    if not ref.method.eq("main").all():
        raise ValueError("Expected a single baseline method")
    base = ref.sort_values("rank").groupby("user_id").ISIN.agg(list).to_dict()
    warm = sorted(set(protocol["users"]) & set(snap.users))
    validate(baseline, dict(protocol, users=warm), "main")
    if not any(weights):
        return {w:base for w in weights}
    models = [lgb.Booster(model_file=str(models / f"specialist-{i}.txt")) for i in range(2)]
    output = {w: {} for w in weights}
    for pos in range(0, len(warm), BLOCK):
        ids = warm[pos:pos+BLOCK]
        x, seen = snap.features(ids)
        p = np.zeros(seen.shape)
        if any(weights):
            for i, model in enumerate(models):
                mask = seen == bool(i)
                if mask.any():
                    p[mask] = model.predict(x[mask], num_threads=4)
        for j, uid in enumerate(ids):
            old = snap.items.get_indexer(base[uid])
            rr = np.zeros(len(snap.items))
            rr[old] = 1/np.arange(1, 11)
            order = np.argsort(-p[j], kind="stable")
            specialist = np.empty(len(order))
            specialist[order] = 1/np.arange(1, len(order)+1)
            for w in weights:
                best = np.argsort(-(rr*(1-w) + specialist*w), kind="stable")[:10]
                output[w][uid] = snap.items[best].tolist()
    return output


def evaluate(ranks, users, truth):
    scores = []
    for uid in users:
        rel = truth.get(uid, set())
        hits = [a in rel for a in ranks[uid]]
        scores.append(DISCOUNT @ hits / DISCOUNT[:len(rel)].sum() if rel else 0.)
    return np.array(scores)


def summary(control, experiment, mask):
    delta = experiment - control
    rng = np.random.default_rng(42)
    ci = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(2000)], [.025,.975])
    return dict(users=len(delta), active=int(mask.sum()), baseline=control.mean(), score=experiment.mean(),
                active_score=experiment[mask].mean() if mask.any() else None, delta=delta.mean(), ci=ci.tolist())


def write_predictions(out, rankings, protocol):
    rows = (("main", uid, i, a) for uid in protocol["users"] for i,a in enumerate(rankings[uid], 1))
    tmp = out.with_suffix(".tmp.csv")
    pd.DataFrame(rows, columns=["method","user_id","rank","ISIN"]).to_csv(tmp, index=False)
    validate(tmp, protocol, "main")
    tmp.replace(out)


def cohort_protocol(protocol, users, cohort):
    full = dict(protocol, users=users, cohort_selection=cohort)
    full.pop("protocol_hash", None)
    full["protocol_hash"] = hashlib.sha256(json.dumps(full, sort_keys=True).encode()).hexdigest()
    return full


def dev(data, models):
    results = {}
    for name, source, baseline in [
        ("june","D0_full/starter_protocol.json","filtered_d0.csv"),
        ("september","baseline_full_2021-09-01/protocol.json","frozen_sept.csv"),
        ("december","baseline_full_2021-12-01/protocol.json","frozen_dec.csv")]:
        protocol = json.loads((ROOT / "hw3/outputs" / source).read_text())
        snap = prepare(data, protocol)
        warm = protocol["users"]
        known = set(data[1].loc[data[1].ts < protocol["cutoff"], "customerID"])
        cold = sorted(known - set(snap.users))
        users = warm + cold
        assert set(users) == known and len(set(users)) == len(users)
        truth = labels(data[0], snap.items, protocol["cutoff"], protocol["end_exclusive"])
        weights = [0, .1, .25, .5, .75, 1.] if name == "june" else sorted({0, chosen})
        preds = rankings(snap, protocol, LOCAL / baseline, models, weights)
        warm_scores = {w:evaluate(rank, warm, truth) for w,rank in preds.items()}
        if name == "june":
            chosen = max(weights, key=lambda w:warm_scores[w].mean())
        popular = snap.items[np.argsort(-snap.stats[0], kind="stable")[:10]].tolist()
        old = {u:popular for u in cold}
        new = {u:snap.cold(u) for u in cold}
        base = dict(preds[0], **old)
        proposed = dict(preds[chosen], **new)
        measures = {}
        sizes = np.asarray(snap.count.sign().sum(axis=1)).ravel()
        groups = {"all":users, "warm":warm, "cold":cold,
                  "cold_profile":[u for u in cold if u in snap.profiles],
                  "cold_no_profile":[u for u in cold if u not in snap.profiles]}
        for lo, hi in [(1,1),(2,4),(5,9),(10,len(snap.items))]:
            groups[f"history_{lo}_{hi}"] = snap.users[(sizes >= lo) & (sizes <= hi)].intersection(warm).tolist()
        for group, roster in groups.items():
            if roster:
                mask = np.array([bool(truth.get(u)) for u in roster])
                measures[group] = summary(evaluate(base, roster, truth), evaluate(proposed, roster, truth), mask)
        full = cohort_protocol(protocol, users, "all")
        (LOCAL / f"all_{name}_protocol.json").write_text(json.dumps(full))
        write_predictions(LOCAL / f"all_{name}.csv", proposed, full)
        results[name] = dict(weight=chosen, warm_grid={str(w):v.mean() for w,v in warm_scores.items()},
                             metrics=measures)
        print(name, results[name], flush=True)
        (LOCAL / "specialist_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train","dev","predict"])
    p.add_argument("--models", type=Path, default=LOCAL / "specialists")
    p.add_argument("--cutoff", default="2021-06-01")
    p.add_argument("--weight", type=float)
    p.add_argument("--protocol", type=Path)
    p.add_argument("--warm-baseline", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = load()
    if args.action == "train":
        train(data, args.cutoff, args.models)
    elif args.action == "dev":
        dev(data, args.models)
    else:
        if args.weight is None or not 0 <= args.weight <= 1:
            p.error("Supply a validated warm blend weight between zero and one")
        protocol = json.loads(args.protocol.read_text())
        snap = prepare(data, protocol)
        warm = rankings(snap, protocol, args.warm_baseline, args.models, [args.weight])[args.weight]
        cold = {u:snap.cold(u) for u in set(protocol["users"]) - warm.keys()}
        write_predictions(args.out, dict(warm, **cold), protocol)

