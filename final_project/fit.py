"""Fit a frozen HW3 configuration using historical query windows."""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hw3"))
import rerank3 as r
from history import approved_profiles, as_of


def check_asset_features(frame):
    if not np.isfinite(frame[r.ASSET_LLM].to_numpy()).all():
        raise ValueError("Incomplete Qwen features. Check final_project/fkn/checkpoints/asset_emb.pkl.")


def fit(args):
    manifest = json.loads(args.reference.read_text())["runtime"]
    cutoff = args.cutoff or manifest["cutoff"]
    if args.cutoff and args.history != "starter":
        raise ValueError("Cutoff override requires starter-filtered training")
    data = r.load_raw(r.ROOT / "data/FAR-Trans")
    data = as_of(data, cutoff, args.history)
    config = "main" if args.history == "legacy" else "rebuy_assetllm"
    if args.history == "starter":
        r.CACHE = r.ROOT / "final_project/fkn/checkpoints"
    frames = []
    groups = []
    windows = r.windows(cutoff, len(manifest["windows"])) if args.cutoff else manifest["windows"]
    for start, end in windows:
        if not start < end <= cutoff:
            raise ValueError("Training window crosses cutoff")
        if args.history == "legacy":
            frame = r.train_frame(data, start, end, r.inv_for(start, cutoff))
        else:
            monthly = dict(data, customers=approved_profiles(data["customers"], start))
            _, _, frame = r.build_frame(monthly, start, end, lambda sp, sg: sp.warm)
            check_asset_features(frame)
        frame = frame.sort_values("user", kind="stable")
        frames.append(frame)
        groups.extend(frame.groupby("user", sort=False).size())
    table = pd.concat(frames, ignore_index=True)
    if args.grouping == "legacy":
        table = table.sort_values("user", kind="stable")
        groups = table.groupby("user", sort=False).size().tolist()
    features = r.feats_for(r.CONFIGS[config], table.columns)
    rounds = manifest["variants"]["main"]["best_iteration"]
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in range(manifest["lgb_seeds"]):
        dataset = lgb.Dataset(table[features], table.label, group=groups)
        model = lgb.train(dict(manifest["params"], seed=seed), dataset, rounds)
        model.save_model(str(args.out / f"model-{seed}.txt"))
    (args.out / "ensemble.json").write_text(json.dumps(dict(cutoff=cutoff,
        seeds=manifest["lgb_seeds"], grouping=args.grouping, rounds=rounds,
        history=args.history, config=config)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--grouping", choices=["legacy", "user-window"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history", choices=["legacy", "starter"], default="legacy")
    parser.add_argument("--cutoff", help="Refit the frozen configuration through a new cutoff")
    fit(parser.parse_args())

