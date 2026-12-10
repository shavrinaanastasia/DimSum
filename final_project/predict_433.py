"""Replay the development-selected DimSum ensemble on the final 433-user roster."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import fkn_run as frozen


PROTOCOL_SHA = "6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9"
RELEASE = frozen.ROOT / "final_project/local/release/FAR_Trans_GSB_FKN_Final_433_v2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_ranking(rows, assets, users, method, path):
    result = rows[["user", "item"]].rename(columns={"user": "user_id"}).copy()
    result["method"] = method
    result["rank"] = result.groupby("user_id").cumcount() + 1
    result["ISIN"] = np.asarray(assets)[result.pop("item")]
    result = result.sort_values(["user_id", "rank"])
    temp = path.with_suffix(".tmp.csv")
    result.to_csv(temp, columns=["method", "user_id", "rank", "ISIN"], index=False, lineterminator="\r\n")
    frozen.validate(temp, {"users": users, "eligible_assets": assets, "k": 10}, method)
    temp.replace(path)


def main(args):
    release = args.release
    protocol_file = release / "protocol.json"
    if digest(protocol_file) != PROTOCOL_SHA:
        raise ValueError("Expected the official 433-user protocol")
    protocol = json.loads(protocol_file.read_bytes())
    roster = release / protocol["users_file"]
    for path, expected in [(roster, protocol["users_sha256"]), *(
            (args.data_dir / name, sha) for name, sha in protocol["source_sha256"].items())]:
        if digest(path) != expected:
            raise ValueError(f"Incorrect input checksum for {path.name}")
    users = roster.read_text().splitlines()
    config = json.loads((frozen.OUT / "development.json").read_bytes())
    if not (config["use_incumbent"] and config["horizon_weight"] == 0):
        raise ValueError("Expected the archived development-selected incumbent")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    data = frozen.as_of(frozen.r.load_raw(args.data_dir), frozen.FINAL, "starter")
    frame, split = frozen.frame(data, frozen.FINAL, official=users)
    if len(split.items) != protocol["eligible_assets"] or split.truth:
        raise ValueError("Unexpected as-of candidate universe or future truth in the prediction frame")
    ranking = frozen.rank(frame, frozen.incumbent_rank(frame))
    path = args.output_dir / "predictions.csv"
    write_ranking(ranking, split.items, users, "DimSum", path)
    elapsed = time.perf_counter() - start
    # The candidate union enters the learned ranker in ascending asset-index order.
    # Capture that exact frame order for the course control.
    initial = frame.groupby("user", sort=False).head(10)
    write_ranking(initial, split.items, users, "candidate_order", args.output_dir / "candidate_order.csv")
    metadata = {
        "protocol_sha256": PROTOCOL_SHA, "users_sha256": protocol["users_sha256"],
        "predictions_sha256": digest(path), "users": len(users), "rows": len(ranking),
        "candidate_rows": len(frame), "minimum_candidates": int(frame.groupby("user").size().min()),
        "generation_seconds": elapsed, "checkpoint_training_seconds_this_run": 0,
        "invalid_outputs": 0, "fallbacks": 0, "checkpoints": {
            p.name: digest(p) for p in sorted((frozen.OUT / "checkpoints").iterdir()) if p.is_file()
        },
    }
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--data-dir", type=Path, default=frozen.DATA)
    parser.add_argument("--output-dir", type=Path, default=frozen.ROOT / "final_project/local/replay_433")
    main(parser.parse_args())
