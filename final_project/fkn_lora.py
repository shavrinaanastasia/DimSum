"""Development-only test of final-layer LoRA for discovering first-time purchases.

Run fkn_lora_cache.py first. Four historical 60-day snapshots train a rank-8
update to the last text decoder's MLP down_proj. Two fresh seed-42 fits differ
only in duration (12 / 24 steps). June uses the existing fixed LightGBM ranker.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

import fkn_run as f
from data import ndcg10
from fkn_lora_cache import LOCAL, REVISION

TRAIN_DATES = ("2020-10-01", "2020-12-01", "2021-02-01", "2021-04-01")
DEV, END = "2021-06-01", "2021-07-31"
RANK, ALPHA, LR, BATCH, NEGATIVES = 8, 8, .001, 96, 8
SEED = 42
TARGET = "language_model.layers.23.mlp.down_proj"
PUBLISHED_STEPS = {
    "efc75185c08f12562171ddb1af70ea0d1e048700345a78c3656a3aaf23ee876f": 12,
    "f21cf9290ada753d0789ab9a5dc4d8213ce166995d34e1731690bdcd7ad4b60d": 24,
}


class FinalProjectionLoRA(nn.Module):
    def __init__(self, cache):
        super().__init__()
        for key in ("inputs", "residuals", "norm"):
            self.register_buffer(key, torch.from_numpy(cache[key]))
        self.eps = float(cache["eps"])
        self.A = nn.Parameter(torch.empty(RANK, self.inputs.shape[1]))
        nn.init.kaiming_uniform_(self.A, a=np.sqrt(5))
        self.B = nn.Parameter(torch.zeros(self.residuals.shape[1], RANK))

    def forward(self):
        residual = self.residuals + (self.inputs @ self.A.T @ self.B.T) * (ALPHA / RANK)
        rms = torch.rsqrt(residual.square().mean(dim=1, keepdim=True) + self.eps)
        return F.normalize(residual * rms * (1 + self.norm), dim=1)


def snapshot(data, date, end, reserved, text_index):
    split = f.r.make_split(data, date, end)
    buys = split.past.query("transactionType == 'Buy'")
    known = data["customers"].loc[data["customers"].ts < date, "customerID"]
    roster = sorted((set(buys.customerID) & set(known)) - reserved)
    if split.end - split.cutoff == pd.Timedelta(days=60):
        frame = f.frame(data, date)
        frame = frame.loc[frame.user.isin(roster)].copy()
    else:
        monthly = dict(data, customers=f.approved_profiles(data["customers"], date))
        allowed = set(roster)
        _, _, frame = f.r.build_frame(monthly, date, end,
                                       lambda sp, sg: [u for u in sp.warm if u in allowed])
        frame["asset_id"] = np.asarray(split.items)[frame.item]
    if not np.array_equal(np.asarray(split.items)[frame.item], frame.asset_id):
        raise ValueError(f"Cached candidate IDs do not match {date}")
    users = sorted(frame.user.unique())
    uix = {u: i for i, u in enumerate(users)}
    hist = buys.loc[buys.customerID.isin(uix)]
    weights = np.zeros((len(users), len(split.items)), dtype=np.float32)
    age = (split.cutoff - hist.ts).dt.days.to_numpy(dtype=np.float32)
    np.add.at(weights, (hist.customerID.map(uix), hist.ISIN.map(split.item_ix)), .5 ** (age / 365))
    text_ids = np.array([text_index[f.r.asset_text(row)] for _, row in split.assets.iterrows()])
    return split, frame, roster, SimpleNamespace(uix=uix, Xd365=weights, B=weights > 0), text_ids


def training_examples(data, reserved, text_index):
    rng = np.random.default_rng(SEED)
    histories, contrasts, counts = [], [], {}
    for date in TRAIN_DATES:
        end = str((pd.Timestamp(date) + pd.Timedelta(days=60)).date())
        if end > DEV:
            raise ValueError("Training labels cross development cutoff")
        split, frame, _, signals, ids = snapshot(data, date, end, reserved, text_index)
        count = 0
        for user, group in frame.loc[frame.n_buy == 0].groupby("user", sort=True):
            items = group.item.to_numpy()
            mask = np.isin(items, list(split.truth.get(user, ())))
            positives = np.unique(ids[items[mask]])
            negatives = np.setdiff1d(ids[items[~mask]], ids[list(split.truth.get(user, ()))])
            if not len(positives) or len(negatives) < NEGATIVES:
                continue
            weights = np.bincount(ids, weights=signals.Xd365[signals.uix[user]],
                                  minlength=len(text_index)).astype(np.float32)
            for positive in positives:
                negative = rng.choice(negatives, size=NEGATIVES, replace=False)
                histories.append(weights)
                contrasts.append(np.r_[positive, negative])
                count += 1
        counts[date] = count
    print("Historical discovery examples:", counts, flush=True)
    return torch.from_numpy(np.stack(histories)), torch.from_numpy(np.stack(contrasts)), counts


def fit(cache, histories, contrasts, steps):
    torch.manual_seed(SEED)
    model = FinalProjectionLoRA(cache)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    losses = []
    for _ in range(steps):
        batch = torch.randint(len(histories), (BATCH,))
        vectors = model()
        profile = F.normalize(histories[batch] @ vectors, dim=1)
        similarity = (profile[:, None, :] * vectors[contrasts[batch]]).sum(dim=-1)
        loss = F.cross_entropy(similarity / .07, torch.zeros(BATCH, dtype=torch.long))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if steps:
        if not torch.isfinite(model.B).all() or model.B.abs().max().item() == 0:
            raise RuntimeError("Adapter failed to train")
        np.savez(LOCAL / f"adapter_{steps}.npz", A=model.A.detach().numpy(),
                 B=model.B.detach().numpy(), alpha=ALPHA, revision=REVISION,
                 target=TARGET, steps=steps)
    return model().detach().numpy(), losses


def evaluate(frame, split, roster, signals):
    ranks = f.rank(frame, f.incumbent_rank(frame)).groupby("user").item.agg(list)
    unseen = frame.loc[frame.n_buy == 0]
    discovery = f.rank(unseen, unseen.a_llm_prof).groupby("user").item.agg(list)
    values = np.zeros(len(roster))
    repeat_hits = new_hits = repeat_total = new_total = 0
    discovery_dcg = 0.
    discovery_users = 0
    active = 0
    for i, user in enumerate(roster):
        relevant = split.truth.get(user)
        if not relevant:
            continue
        active += 1
        top = ranks[user]
        if len(top) != 10 or len(set(top)) != 10:
            raise ValueError(f"Invalid recommendations for {user}")
        values[i] = ndcg10(top, relevant)
        seen = signals.B[signals.uix[user]]
        first_buys = {item for item in relevant if not seen[item]}
        if first_buys:
            discovery_users += 1
            discovery_dcg += ndcg10(discovery.get(user, []), first_buys)
        for item in relevant:
            if seen[item]:
                repeat_hits += item in top
                repeat_total += 1
            else:
                new_hits += item in top
                new_total += 1
    return values, dict(all=values.mean(), buyers=values.sum()/active, active=active,
                        new_hits=new_hits, new_total=new_total, repeat_hits=repeat_hits,
                        repeat_total=repeat_total, discovery_buyers=discovery_users,
                        encoder_only_new_ndcg=discovery_dcg / discovery_users)


def compare(values, reference):
    delta = values - reference
    rng = np.random.default_rng(SEED)
    means = [rng.choice(delta, len(delta)).mean() for _ in range(5000)]
    return dict(delta=delta.mean(), ci95=np.quantile(means, [.025, .975]).tolist(),
                better=int((delta > 1e-12).sum()), worse=int((delta < -1e-12).sum()))


def load_adapter(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as adapter:
        steps = int(adapter["steps"]) if "steps" in adapter else PUBLISHED_STEPS.get(digest)
        if (steps not in (12, 24) or str(adapter["target"]) != TARGET
                or str(adapter["revision"]) != REVISION or float(adapter["alpha"]) != ALPHA):
            raise ValueError(f"Unrecognised adapter target, revision, scale or step count: {path}")
        return torch.from_numpy(adapter["A"]), torch.from_numpy(adapter["B"]), steps, digest


def confirm(cache, data, reserved, text_index, adapter_path):
    weight_a, weight_b, steps, digest = load_adapter(adapter_path)
    date, end = "2021-08-01", "2021-09-01"
    split, frame, roster, signals, ids = snapshot(data, date, end, reserved, text_index)
    original, metrics = evaluate(frame, split, roster, signals)
    model = FinalProjectionLoRA(cache)
    result = dict(cutoff=date, end_exclusive=end, users=len(roster), active=metrics["active"],
                  incumbent=metrics, steps=steps, adapter_sha256=digest, model_revision=REVISION,
                  target=TARGET, train_cutoffs=TRAIN_DATES, variants={})
    for mode in ("frozen", "tuned"):
        if mode == "tuned":
            with torch.no_grad():
                model.A.copy_(weight_a)
                model.B.copy_(weight_b)
        with torch.no_grad():
            vectors = model().numpy()
        f.r.add_asset_sim(frame, signals, vectors[ids], "a_llm")
        values, row = evaluate(frame, split, roster, signals)
        if mode == "frozen":
            frozen = values
        row.update(versus_frozen=compare(values, frozen), versus_incumbent=compare(values, original))
        result["variants"][mode] = row
        print(mode, row, flush=True)
    dest = LOCAL / f"august_{steps}_{digest}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true", help="Replay the saved 24-step adapter in August")
    parser.add_argument("--adapter", type=Path, default=f.OUT / "adapters/adapter_24.npz",
                        help="Adapter for --confirm (default: published 24-step checkpoint)")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with np.load(LOCAL / "activations.npz") as file:
        cache = dict(file)
    if str(cache["revision"]) != REVISION:
        raise ValueError("Unexpected model revision")
    text_index = {t: i for i, t in enumerate(cache["texts"])}
    _, reserved = f.read_protocol()
    reserved = set(reserved)
    data = f.as_of(f.r.load_raw(f.DATA), f.FINAL if args.confirm else END, "starter")
    f.r.CACHE = f.OUT / "checkpoints"
    if args.confirm:
        confirm(cache, data, reserved, text_index, args.adapter)
        return
    histories, contrasts, counts = training_examples(data, reserved, text_index)
    split, frame, roster, signals, ids = snapshot(data, DEV, END, reserved, text_index)
    original, metrics = evaluate(frame, split, roster, signals)
    expected = json.loads((f.OUT / "development.json").read_text())
    if len(roster) != expected["users"] or abs(metrics["all"]-expected["baseline_30day"]) > 1e-8:
        raise RuntimeError(f"Incumbent replay mismatch: {metrics}")
    report = dict(cutoff=DEV, end_exclusive=END, users=len(roster), train_examples=counts,
                  reserved_ids=len(reserved), model_revision=REVISION, seed=SEED, rank=RANK,
                  alpha=ALPHA, lr=LR, batch=BATCH, negatives=NEGATIVES, primary_steps=24,
                  target="language_model.layers.23.mlp.down_proj",
                  trainable_parameters=RANK*(cache["inputs"].shape[1]+cache["residuals"].shape[1]),
                  torch_version=str(torch.__version__), device="cpu", torch_threads=torch.get_num_threads(),
                  cached_frozen_min_cosine=float(cache["min_cosine"]), incumbent=metrics,
                  variants={})
    for steps in (0, 12, 24):
        start = time.perf_counter()
        vectors, losses = fit(cache, histories, contrasts, steps)
        elapsed = time.perf_counter() - start
        f.r.add_asset_sim(frame, signals, vectors[ids], "a_llm")
        values, row = evaluate(frame, split, roster, signals)
        if steps == 0:
            frozen = values
        if steps == 12:
            short_losses = losses
        if steps == 24:
            np.testing.assert_allclose(losses[:12], short_losses, atol=1e-6)
        row.update(versus_frozen=compare(values, frozen), versus_incumbent=compare(values, original),
                   train_seconds=elapsed, train_loss=losses)
        report["variants"][str(steps)] = row
        print(steps, row["all"], row["versus_frozen"], flush=True)
    dest = f.ROOT / "final_project/fkn_lora_dev.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(dest)


if __name__ == "__main__":
    main()
