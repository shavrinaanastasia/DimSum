"""Generate warm and cold Top-10 rankings through one entry point."""
import argparse
import json
import pandas as pd
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from cold_policy import alternatives, load_sales, popularity_and_sales
from check_rankings import validate
from predict import predict
from specialists import (DATA, LOCAL, cohort_protocol, load, prepare, rankings, write_predictions)


def main(args):
    start = time.perf_counter()
    selection = json.loads(args.selection.read_text())
    weight = selection["warm_weight"]
    cold_policy = selection["cold_policy"]
    protocol = json.loads(args.protocol.read_text())
    users = protocol["users"]
    if len(users) != len(set(users)) or protocol["exclude_seen"] or protocol["k"] != 10:
        raise ValueError("Expected unique users and repeat-allowed Top-10")
    if protocol["cutoff"] < selection["selection_end_exclusive"]:
        raise ValueError("Cutoff precedes the end of model selection")
    models = json.loads((args.models / "ensemble.json").read_text())
    if models["history"] != "starter" or models["cutoff"] > protocol["cutoff"]:
        raise ValueError("Expected a filtered warm ensemble trained through or before cutoff")
    snap = None
    if weight or cold_policy != "pop_and_sales":
        data = load()
        snap = prepare(data, protocol)
    tx = pd.read_csv(DATA / "transactions.csv", usecols=["transactionID","transactionType","customerID","ISIN","timestamp"])
    past = tx[tx.transactionID.ge(0) & tx.transactionType.eq("Buy") & tx.timestamp.lt(protocol["cutoff"])
              & tx.ISIN.isin(protocol["eligible_assets"])]
    warm_set = set(past.customerID)
    warm = [uid for uid in users if uid in warm_set]
    cold = [uid for uid in users if uid not in warm_set]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        warm_protocol = cohort_protocol(protocol, warm, "warm")
        warm_rank = {}
        if warm:
            p = Path(tmp) / "warm.json"
            p.write_text(json.dumps(warm_protocol))
            base_file = args.warm_baseline
            if base_file is None:
                base_file = Path(tmp) / "warm.csv"
                predict(SimpleNamespace(protocol=p, models=args.models, data=DATA,
                                        allow_older_model=True, out=base_file))
            if weight:
                warm_rank = rankings(snap, warm_protocol, base_file, args.specialists, [weight])[weight]
            else:
                validate(base_file, warm_protocol, "main")
                ref = pd.read_csv(base_file).query("method == 'main'").sort_values("rank")
                warm_rank = ref.groupby("user_id").ISIN.agg(list).to_dict()
        cold_rank = {}
        if cold:
            if cold_policy == "pop_and_sales":
                cold_rank = popularity_and_sales(past, load_sales(), protocol["eligible_assets"], protocol["cutoff"], cold)
            else:
                cold_rank = alternatives(data, load_sales(), snap, protocol["cutoff"], cold, only=cold_policy)[cold_policy]
        write_predictions(args.out, warm_rank | cold_rank, protocol)
    print(json.dumps(dict(warm=len(warm), cold=len(cold), warm_weight=weight,
                          cold_policy=cold_policy, reused_warm_predictions=args.warm_baseline is not None,
                          generation_seconds=time.perf_counter()-start)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--models", default=LOCAL / "filtered", type=Path)
    p.add_argument("--specialists", default=LOCAL / "specialists", type=Path)
    p.add_argument("--selection", default=Path(__file__).with_name("selection.json"), type=Path)
    p.add_argument("--warm-baseline", type=Path, help="Validated warm-only CSV for a development replay")
    main(p.parse_args())


