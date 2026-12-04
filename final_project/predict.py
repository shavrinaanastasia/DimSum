"""Generate one Top-10 per requested investor with a previously fitted ensemble."""
import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hw3"))
import rerank3 as r
from check_rankings import validate
from history import approved_profiles, as_of


def predict(args):
    protocol = json.loads(args.protocol.read_text())
    cutoff, users = protocol["cutoff"], protocol["users"]
    eligible = set(protocol["eligible_assets"])
    if protocol["k"] != 10 or len(eligible) < 10 or len(set(users)) != len(users):
        raise ValueError("Invalid Top-10 request")
    if protocol.get("exclude_seen", True):
        raise ValueError("This benchmark adapter supports the repeat-allowed protocol")
    ensemble = json.loads((args.models / "ensemble.json").read_text())
    investor = ensemble.get("config", "main") == "main"
    frozen = args.allow_older_model and ensemble.get("history") == "starter" and ensemble["cutoff"] < cutoff
    if (ensemble["cutoff"] != cutoff and not frozen) or (investor and r.inv_for(cutoff, cutoff) != cutoff):
        raise ValueError("Model and investor snapshot must match the prediction cutoff")
    data = r.load_raw(args.data)
    data = as_of(data, cutoff, ensemble.get("history", "legacy"))
    if ensemble.get("history") == "starter":
        data["customers"] = approved_profiles(data["customers"], cutoff)
    buys = data["tx"].query("transactionType == 'Buy' and transactionID >= 0")
    popularity = buys.groupby("ISIN").customerID.nunique().to_dict()
    fallback = sorted(eligible, key=lambda i: (-popularity.get(i, 0), i))
    warm = set(buys.loc[buys.ISIN.isin(eligible), "customerID"])
    rankings = {}
    if warm.intersection(users):
        if not (r.CACHE / "asset_emb.pkl").exists():
            raise FileNotFoundError("Build the asset embedding cache with hw3/embed_assets.py")
        split, _, frame = r.build_frame(data, cutoff, cutoff,
            lambda sp, sg: [u for u in users if u in warm and u in sg.uix], cutoff if investor else None)
        if frame[r.ASSET_LLM].isna().all().any() or (investor and frame[r.INV_LLM].isna().all().any()):
            raise ValueError("Missing encoder feature for the entire warm cohort")
        scores = np.zeros(len(frame))
        for seed in range(ensemble["seeds"]):
            model = lgb.Booster(model_file=str(args.models / f"model-{seed}.txt"))
            scores += model.predict(frame[model.feature_name()])
        for uid, rows in frame.assign(score=scores).groupby("user", sort=False):
            order = rows.sort_values("score", ascending=False, kind="stable").item
            assets = [split.items[i] for i in order if split.items[i] in eligible]
            rankings[uid] = list(dict.fromkeys(assets + fallback))[:10]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", delete=False,
                           dir=args.out.parent) as stream:
        tmp = Path(stream.name)
        writer = csv.writer(stream)
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        for uid in users:
            for rank, asset in enumerate(rankings.get(uid, fallback[:10]), 1):
                writer.writerow(["main", uid, rank, asset])
    try:
        print(validate(tmp, protocol, "main"))
        tmp.replace(args.out)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=r.ROOT / "data/FAR-Trans")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-older-model", action="store_true")
    predict(parser.parse_args())

