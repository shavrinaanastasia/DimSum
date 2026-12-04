"""Independently validate and score combined predictions from their saved files."""
import hashlib
import json
import math
from collections import defaultdict

import pandas as pd

from specialists import DATA, LOCAL


def main():
    tx = pd.read_csv(DATA/"transactions.csv").drop_duplicates()
    tx = tx[(tx.transactionID >= 0) & tx.transactionType.eq("Buy")]
    saved = json.loads((LOCAL/"combined_results.json").read_text())["evaluation"]
    for name in ["june","september","december"]:
        protocol = json.loads((LOCAL/f"combined_{name}_protocol.json").read_text())
        digest = protocol.pop("protocol_hash")
        assert hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest() == digest
        assert protocol["cohort_selection"] == "all"
        eligible = set(protocol["eligible_assets"])
        future = tx[(tx.timestamp >= protocol["cutoff"]) & (tx.timestamp < protocol["end_exclusive"])]
        relevant = defaultdict(set)
        for row in future.itertuples():
            if row.ISIN in eligible:
                relevant[row.customerID].add(row.ISIN)
        frame = pd.read_csv(LOCAL/f"combined_{name}.csv")
        groups = frame.groupby("user_id")
        assert set(groups.groups) == set(protocol["users"])
        assert not frame.duplicated(["user_id","ISIN"]).any()
        assert set(frame.ISIN) <= eligible and set(frame.method) == {"main"}
        gain = 0
        buyers = 0
        for uid, group in groups:
            assert sorted(group["rank"]) == list(range(1,11))
            truth = relevant[uid]
            if truth:
                numer = sum(1/math.log2(rank+1) for rank,item in zip(group["rank"],group.ISIN) if item in truth)
                denom = sum(1/math.log2(k+2) for k in range(min(len(truth),10)))
                gain += numer/denom
                buyers += 1
        expected = saved[name]["all"]
        assert buyers == expected["active"] and abs(gain/len(groups)-expected["score"]) < 1e-12
        print(name, len(groups), buyers, gain/len(groups), flush=True)


if __name__ == "__main__":
    main()
