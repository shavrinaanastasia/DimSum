"""Verify the frozen FKN submission from raw FAR-Trans CSVs. Run with --help."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
LOCAL = PROJECT / "local"
FROZEN = PROJECT / "fkn"
TEAM = "DimSum"
CLASSICAL = {"popularity", "cbf", "latest_buy", "latest_buy_or_sell"}
HEADER = ["method", "user_id", "rank", "ISIN"]
DISCOUNT = [1 / math.log2(rank + 1) for rank in range(1, 11)]
RANKS = {str(rank) for rank in range(1, 11)}
PROTOCOL_SHA = "350165674ae34fbc8cad25051ee86eeae5930690bd96b4f6c65b6ef0af8e629d"
TEAM_SHA = "95e6e0e626a0fd9817a623ba42be0344cc7ce9f924c855a64a61cc89af51e811"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(actual, expected, label):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"{label} fields differ")
        for key in expected:
            compare(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{label} length differs")
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{label}[{i}]")
    else:
        ok = (math.isclose(actual, expected, abs_tol=1e-14, rel_tol=0)
              if isinstance(expected, float) else actual == expected)
        require(ok, f"{label}: computed {actual!r}, expected {expected!r}")


def read_json(path):
    return json.loads(path.read_bytes())


def check_hash(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    compare(digest, expected, path.name)
    print(f"SHA256 {path.name} {digest}")
    return digest


def raw_snapshots(data_dir, windows):
    def read(name, columns=None):
        return pd.read_csv(data_dir / f"{name}.csv", dtype=str, keep_default_na=False,
                           usecols=columns)

    metadata = read("asset_information", ["ISIN", "timestamp"])
    profiles = read("customer_information", ["customerID", "timestamp"])
    prices = read("close_prices", ["ISIN", "timestamp", "closePrice"])
    positive = prices.loc[pd.to_numeric(prices.closePrice) > 0]
    tx = read("transactions")
    duplicates = tx.duplicated()
    tx = tx.loc[~duplicates]
    initial = pd.to_numeric(tx.transactionID) < 0
    exclusions = {k: int(v) for k, v in [
        ("exact_duplicate_rows", duplicates.sum()),
        ("reconstructed_initial_position_rows", initial.sum()),
    ] if v}
    buys = tx.loc[~initial & (tx.transactionType == "Buy")]
    snapshots = []
    for cutoff, end in windows:
        assets = set(metadata.loc[metadata.timestamp < cutoff, "ISIN"])
        assets.intersection_update(positive.loc[positive.timestamp < cutoff, "ISIN"])
        known = set(profiles.loc[profiles.timestamp < cutoff, "customerID"])
        eligible = buys.loc[buys.ISIN.isin(assets)]
        past = eligible.loc[eligible.timestamp < cutoff].groupby("customerID").ISIN.agg(set)
        future = eligible.loc[(eligible.timestamp >= cutoff) & (eligible.timestamp < end)]
        truth = future.groupby("customerID").ISIN.agg(set).to_dict()
        snapshots.append((assets, known.intersection(past.index), truth))
    return snapshots, exclusions


def seed_order(users):
    return sorted(users, key=lambda u: (hashlib.sha256(f"42:{u}".encode()).digest(), u))


def rankings(path, methods, users, assets):
    groups = {name: defaultdict(dict) for name in sorted(methods)}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        require(next(reader, None) == HEADER, f"{path.name}: wrong header")
        for row in reader:
            line = f"{path.name} line {reader.line_num}"
            require(len(row) == 4 and all(row), f"{line}: malformed row")
            name, user, rank, asset = row
            require(name in methods and user in users, f"{line}: unexpected method or user")
            require(rank in RANKS, f"{line}: invalid rank")
            require(asset in assets, f"{line}: ineligible asset")
            order = groups[name][user]
            require(int(rank) not in order, f"{line}: duplicate rank")
            require(asset not in order.values(), f"{line}: duplicate asset")
            order[int(rank)] = asset
    for name, group in groups.items():
        require(group.keys() == users, f"{name}: missing user")
        for user, order in group.items():
            require(len(order) == 10, f"{name}: incomplete ranks")
            group[user] = [order[i] for i in range(1, 11)]
    return groups


def gains(order, relevant):
    hits = [i for i, asset in enumerate(order, 1) if asset in relevant]
    dcg = sum(DISCOUNT[i - 1] for i in hits)
    ideal = sum(DISCOUNT[:len(relevant)])
    return hits, dcg, ideal, dcg / ideal if ideal else 0.0


def scores(order, roster, truth):
    values = [gains(order[u], truth.get(u, ()))[3] for u in roster]
    buyers = [s for u, s in zip(roster, values) if truth.get(u)]
    return np.array(values), dict(users=len(values), nonempty_truth_users=len(buyers),
                                  empty_truth_users=len(values) - len(buyers),
                                  ndcg_at_10=sum(values) / len(values),
                                  ndcg_at_10_nonempty=sum(buyers) / len(buyers))


def worked_case(label, roster, truth, order, other=None):
    # Prefer a partial multi-hit example, breaking ties by the displayed roster index.
    cases = []
    for i, u in enumerate(roster, 1):
        relevant = truth.get(u, set())
        hits, dcg, ideal, score = gains(order[u], relevant)
        if hits and 0 < score < 1:
            cases.append(((len(hits), len(relevant) > len(hits), -i), i, u, hits, dcg, ideal, score))
    require(cases, f"{label}: no nontrivial worked case")
    _, i, u, hits, dcg, ideal, score = max(cases)
    print(f"{label} roster #{i} (1-based), targets={len(truth[u])}, hit ranks={hits}, "
          f"DCG={dcg!r}, IDCG={ideal!r}, nDCG={score!r}")
    if other is not None:
        hits, dcg, _, score = gains(other[u], truth[u])
        print(f"  Latest buy on the same user: hit ranks={hits}, DCG={dcg!r}, nDCG={score!r}")


def paired(team, latest):
    delta = team - latest
    rng = np.random.default_rng(42)
    means = np.concatenate([delta[rng.integers(len(delta), size=(100, len(delta)))].mean(axis=1)
                            for _ in range(100)])
    return dict(difference=float(delta.mean()), ci=np.quantile(means, [.025, .975]).tolist(),
                better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                tied=int((delta == 0).sum()))


def official(args, path):
    return subprocess.run([sys.executable, "-B", args.release / "fkn_final_evaluate.py",
                           "--data-dir", args.data_dir, "--predictions", path],
                          capture_output=True, text=True)


def mutations(args, original, scratch, users, assets):
    with original.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    first = rows[0]
    second = next(i for i, r in enumerate(rows) if r[1] == first[1] and r[2] != first[2])
    for name, diagnostic in [("duplicate asset", "distinct ISINs"), ("duplicate rank", "Duplicate rank"),
                             ("ineligible asset", "ineligible ISIN"), ("missing user", "Missing 1 required users")]:
        changed = list(rows)
        if name == "missing user":
            changed = [r for r in rows if r[1] != first[1]]
        elif name == "ineligible asset":
            changed[0] = [*first[:3], "__INELIGIBLE__"]
        else:
            column = 2 if name == "duplicate rank" else 3
            changed[second] = rows[second].copy()
            changed[second][column] = first[column]
        path = scratch / (name.replace(" ", "_") + ".csv")
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([header, *changed])
        try:
            rankings(path, {TEAM}, users, assets)
        except ValueError as exc:
            require(name in str(exc), f"{name}: unexpected independent rejection: {exc}")
        else:
            raise ValueError(f"{name}: independent validator accepted corruption")
        result = official(args, path)
        require(result.returncode == 2 and diagnostic in result.stderr,
                f"{name}: unexpected official result {result.returncode}: {result.stderr}")
        print(f"PASS {name}: independent and official validators rejected it")


def verify(args, scratch):
    protocol_file = args.release / "protocol.json"
    original = FROZEN / "predictions.csv"
    protocol_hash = check_hash(protocol_file, PROTOCOL_SHA)
    team_hash = check_hash(original, TEAM_SHA)
    protocol = read_json(protocol_file)
    for name, digest in protocol["source_sha256"].items():
        check_hash(args.data_dir / name, digest)
    roster_file = args.release / protocol["users_file"]
    check_hash(roster_file, protocol["users_sha256"])
    roster = roster_file.read_text(encoding="utf-8").splitlines()
    users = set(roster)
    cutoff = protocol["cutoff"]
    end = (date.fromisoformat(cutoff) + timedelta(days=protocol["horizon_days"])).isoformat()
    compare(end, protocol["end_exclusive"], "end date")
    windows = [("2021-06-01", "2021-07-01"), ("2021-06-01", "2021-07-31"), (cutoff, end)]
    (june, development, sept), excluded = raw_snapshots(args.data_dir, windows)
    june_assets, june_warm, june_truth = june
    assets, warm, truth = sept
    hw2 = seed_order(june_warm)[:100]
    teaching_dir = PROJECT.parent / "hw3/outputs/T100_full"
    teaching_protocol = read_json(teaching_dir / "starter_protocol.json")
    require(hw2 == teaching_protocol["users"], "reconstructed HW2 roster differs")
    require(june_assets == set(teaching_protocol["eligible_assets"]), "June eligible ISINs differ")
    require(seed_order(warm.difference(hw2))[:protocol["users"]] == roster,
            "reconstructed FKN roster or order differs")
    compare(len(assets), protocol["eligible_assets"], "eligible universe size")
    targets = sum(len(truth.get(u, ())) for u in users)
    buyers = len(users.intersection(truth))
    compare(buyers, protocol["nonempty_truth"], "buyers")
    print(f"FKN {cutoff} to {end} (exclusive): {len(assets)} eligible, {len(warm)} warm, "
          f"{len(users)} roster, {buyers} buyers, {len(users)-buyers} empty, {targets} user-asset targets")
    print(f"HW2 exclusions={len(hw2)}, overlap={len(users.intersection(hw2))}, "
          f"exact duplicates={excluded.get('exact_duplicate_rows', 0)}, excluded rows={excluded}")

    classical = args.classical or LOCAL / "fkn_classical/predictions.csv"
    if args.classical is None and not classical.exists():
        subprocess.run([sys.executable, "-B", args.release / "far_trans_starter/starter.py", "run",
                        "--data-dir", args.data_dir, "--output-dir", scratch / "classical",
                        "--users-file", roster_file, "--cutoff", cutoff, "--cohort", "warm",
                        "--horizon-days", str(protocol["horizon_days"]), "--candidate-count", "50"], check=True)
        classical = scratch / "classical/predictions.csv"
    if args.classical is None:
        manifest = read_json(classical.with_name("protocol.json"))
        require(assets == set(manifest["eligible_assets"]), "September eligible ISINs differ")
        require(roster == manifest["users"], "classical run roster differs")
    orders = rankings(original, {TEAM}, users, assets)
    orders.update(rankings(classical, CLASSICAL, users, assets))
    comparisons = read_json(FROZEN / "comparisons.json")
    vectors, measured = {}, {}
    for name, order in orders.items():
        vectors[name], measured[name] = scores(order, roster, truth)
        m = measured[name]
        print(f"{name}: {10 * len(order)} rows, all={m['ndcg_at_10']!r}, buyers={m['ndcg_at_10_nonempty']!r}")
    reports = {"encoder": {"llmrec_encoder", "original_text_cbf"},
               "ranker": {"llmrank", "candidate_order_first10"}}
    for report, extras in reports.items():
        refs = read_json(args.release / "reference_metrics" / f"{report}.json")
        require(refs.keys() == CLASSICAL | extras, f"incomplete {report} reference")
        for name, ref in refs.items():
            compare(comparisons[name], ref, f"comparisons/{report}/{name}")
            if name in CLASSICAL:
                compare(measured[name], ref, f"raw CSV/{report}/{name}")
            else:
                print(f"{name} (release aggregate): all={ref['ndcg_at_10']!r}, buyers={ref['ndcg_at_10_nonempty']!r}")
    pair = paired(vectors[TEAM], vectors["latest_buy"])
    compare(pair, read_json(FROZEN / "paired_latest.json"), "paired bootstrap")
    print("Paired vs latest_buy (10000, seed 42):", json.dumps(pair))
    worked_case("FKN DimSum", roster, truth, orders[TEAM], orders["latest_buy"])
    teaching_methods = read_json(teaching_dir / "metrics.json")
    teaching = rankings(teaching_dir / "predictions.csv", set(teaching_methods), set(hw2), june_assets)
    worked_case("HW2 June latest_buy", hw2, june_truth, teaching["latest_buy"])
    dev_assets, dev_warm, dev_truth = development
    dev_roster = sorted(dev_warm - users)
    dev = read_json(FROZEN / "development.json")
    compare(len(dev_roster), dev["users"], "June development roster")
    compare(len(dev_truth.keys() & set(dev_roster)), dev["active"], "June development buyers")
    dev_csv = LOCAL / "filtered_d0.csv"
    if dev_csv.exists():
        dev_order = rankings(dev_csv, {"main"}, dev_warm, dev_assets)["main"]
        _, summary = scores(dev_order, dev_roster, dev_truth)
        compare(summary["ndcg_at_10"], dev["baseline_30day"], "June incumbent")
        worked_case("June development incumbent", dev_roster, dev_truth, dev_order)
    else:
        print("June incumbent example unavailable (local/filtered_d0.csv missing)")

    independent = dict(method=TEAM, protocol_sha256=protocol_hash, predictions_sha256=team_hash,
                       excluded_rows=excluded, metrics=measured[TEAM])
    compare(independent, read_json(FROZEN / "evaluated.json"), "frozen evaluation")
    compare(team_hash, read_json(FROZEN / "runtime.json")["official_file_sha256"], "runtime hash")
    result = official(args, original)
    require(result.returncode == 0, f"official original failed: {result.stderr}")
    compare(independent, json.loads(result.stdout), "official original")
    print("PASS original: official evaluator accepted and matched independent results")
    mutations(args, original, scratch, users, assets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=LOCAL / "release/FAR_Trans_FKN_Final")
    parser.add_argument("--data-dir", type=Path, default=PROJECT.parent / "data/FAR-Trans")
    parser.add_argument("--classical", type=Path, help="Four-method classical predictions CSV")
    try:
        with TemporaryDirectory(prefix="fkn-verify-") as tmp:
            verify(parser.parse_args(), Path(tmp))
    except (OSError, ValueError, KeyError, csv.Error, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL: {error}")
    print("PASS all FKN verification checks")
