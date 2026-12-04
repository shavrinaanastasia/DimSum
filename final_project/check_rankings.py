"""Validate one method's starter-format predictions against an explicit roster and universe."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def validate(predictions, protocol, method):
    users = set(protocol["users"])
    eligible = set(protocol["eligible_assets"])
    k = protocol["k"]
    ranks = defaultdict(dict)
    with predictions.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != method:
                continue
            uid, asset, rank = row["user_id"], row["ISIN"], int(row["rank"])
            if uid not in users or asset not in eligible or not 1 <= rank <= k:
                raise ValueError("Unexpected user, asset or rank")
            if rank in ranks[uid] or asset in ranks[uid].values():
                raise ValueError("Duplicate rank or asset for a user")
            ranks[uid][rank] = asset
    if ranks.keys() != users or any(len(items) != k for items in ranks.values()):
        raise ValueError("Incomplete user coverage or ranking")
    return len(users), len(users) * k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--method", default="main")
    args = parser.parse_args()
    counts = validate(args.predictions, json.loads(args.protocol.read_text(encoding="utf-8")), args.method)
    print(f"Validated {counts[0]} users and {counts[1]} ranked assets")
