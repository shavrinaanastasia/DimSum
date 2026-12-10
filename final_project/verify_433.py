"""Verify the frozen final rankings, initial-order control and supplied references."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from fkn_verify import check_hash, compare, paired, rankings, raw_snapshots, read_json, scores
from predict_433 import PROTOCOL_SHA, RELEASE, frozen


def verify(args):
    p = read_json(args.release / "protocol.json")
    check_hash(args.release / "protocol.json", PROTOCOL_SHA)
    roster = (args.release / p["users_file"]).read_text().splitlines()
    users = set(roster)
    summary = read_json(args.release / "reference_metrics/result.json")
    ref_file = args.release / "reference_metrics/predictions.csv"
    check_hash(ref_file, summary["prediction_sha256"])
    team_file = args.output_dir / "predictions.csv"
    check_hash(team_file, read_json(args.output_dir / "run.json")["predictions_sha256"])
    control_file = args.output_dir / "candidate_order.csv"
    official = {}
    for method, path in [("DimSum", team_file), ("candidate_order", control_file)]:
        proc = subprocess.run(
            [sys.executable, "-B", str(args.release / "fkn_final_evaluate.py"),
             "--data-dir", str(args.data_dir), "--predictions", str(path)],
            capture_output=True, text=True, check=True)
        official[method] = json.loads(proc.stdout)
        compare(official[method]["method"], method, "method")
        compare(official[method]["protocol_sha256"], PROTOCOL_SHA, "protocol")
    (snapshot,), _ = raw_snapshots(args.data_dir, [(p["cutoff"], p["end_exclusive"])])
    assets, _, truth = snapshot
    expected_users = p["users"]
    compare(len(users), expected_users, "roster")
    compare(len(assets), p["eligible_assets"], "eligible universe")
    if any(len(truth.get(u, ())) < p["selection_min_distinct_eval_buys"] for u in users):
        raise ValueError("Final roster disagrees with the release selection rule")
    orders = rankings(ref_file, set(summary["metrics"]), users, assets)
    orders.update(rankings(team_file, {"DimSum"}, users, assets))
    orders.update(rankings(control_file, {"candidate_order"}, users, assets))
    metrics, per_user = {}, {}
    for name, order in orders.items():
        per_user[name], metrics[name] = scores(order, roster, truth)
        expected = official[name]["metrics"] if name in official else summary["metrics"][name]
        compare(metrics[name], expected, name)
    record = {"evaluator": official, "references": summary["metrics"], "paired_team_minus": {
        name: paired(per_user["DimSum"], per_user[name])
        for name in ("latest_buy", "llmrec_encoder", "candidate_order")}}
    (args.output_dir / "results.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["paired_team_minus"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--data-dir", type=Path, default=frozen.DATA)
    parser.add_argument("--output-dir", type=Path, default=frozen.ROOT / "final_project/local/replay_433")
    verify(parser.parse_args())
