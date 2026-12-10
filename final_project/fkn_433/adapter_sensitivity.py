"""Development-only checks of training duration and capacity for the published last-layer adapter."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fkn_lora as experiment


def main(args):
    torch.set_num_threads(4)
    frozen = experiment.f
    frozen.LOCAL = args.frame_cache
    with np.load(args.activations, allow_pickle=False) as data:
        cache = dict(data)
    assert str(cache["revision"]) == experiment.REVISION and float(cache["min_cosine"]) > .999
    text_index = {text: i for i, text in enumerate(cache["texts"])}
    data = frozen.as_of(frozen.r.load_raw(args.data_dir), "2021-09-01", "starter")
    excluded = set(pd.read_csv(frozen.OUT / "predictions.csv", usecols=["user_id"], dtype=str).user_id)
    assert len(excluded) == 500
    histories, contrasts, counts = experiment.training_examples(data, excluded, text_index)
    archived = json.loads((HERE.parent / "fkn_lora_dev.json").read_bytes())
    assert counts == archived["train_examples"]
    vectors = {}
    with tempfile.TemporaryDirectory() as temp:
        experiment.LOCAL = Path(temp)
        for rank, steps in [(8, 0), (8, 24), (8, 48), (16, 24)]:
            experiment.RANK = experiment.ALPHA = rank
            vectors[f"rank{rank}_steps{steps}"], _ = experiment.fit(cache, histories, contrasts, steps)
    result = {"training_example_counts": counts, "seed": experiment.SEED,
              "scale_alpha_over_rank": 1, "target": experiment.TARGET, "windows": {}}
    for cutoff, end in [("2021-06-01", "2021-07-31"), ("2021-08-01", "2021-09-01")]:
        split, frame, roster, signals, ids = experiment.snapshot(data, cutoff, end, excluded, text_index)
        rows = {}
        for name, embeddings in vectors.items():
            frozen.r.add_asset_sim(frame, signals, embeddings[ids], "a_llm")
            values, row = experiment.evaluate(frame, split, roster, signals)
            if name == "rank8_steps0":
                reference = values
            row["versus_frozen"] = experiment.compare(values, reference)
            rows[name] = row
        prior = archived if cutoff == "2021-06-01" else json.loads((HERE.parent / "fkn_lora_august.json").read_bytes())
        key = "24" if cutoff == "2021-06-01" else "tuned"
        for metric in ("all", "encoder_only_new_ndcg"):
            np.testing.assert_allclose(rows["rank8_steps24"][metric], prior["variants"][key][metric], atol=1e-10, rtol=0)
        result["windows"][cutoff] = rows
        print("Verified", cutoff, flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Saved", args.out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--frame-cache", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "adapter_sensitivity.json")
    main(parser.parse_args())
