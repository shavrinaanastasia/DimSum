"""Cold-start policies from as-of-known customers, historical first purchases and sales."""
import numpy as np
import pandas as pd

from specialists import DATA


def load_sales():
    tx = pd.read_csv(DATA / "transactions.csv", usecols=["transactionID","transactionType","customerID",
                                                         "ISIN","timestamp"])
    return tx.loc[tx.transactionID.ge(0) & tx.transactionType.eq("Sell")].drop_duplicates()


def popularity_and_sales(past_buys, sales, items, cutoff, users):
    items = pd.Index(sorted(items))
    pop = past_buys.groupby("ISIN").customerID.nunique().reindex(items, fill_value=0).to_numpy()
    prob = pop / max(pop.sum(), 1)
    top = items[np.argsort(-prob, kind="stable")[:10]].tolist()
    result = dict.fromkeys(users, top)
    recent = sales[sales.timestamp.lt(cutoff) & sales.ISIN.isin(items) & sales.customerID.isin(users)]
    last = recent.groupby(["customerID","ISIN"]).timestamp.max().reset_index()
    for uid, group in last.groupby("customerID"):
        score = prob.copy()
        age = (pd.Timestamp(cutoff)-pd.to_datetime(group.timestamp)).dt.days
        score[items.get_indexer(group.ISIN)] += .15*np.exp2(-age.to_numpy()/120)
        result[uid] = items[np.argsort(-score, kind="stable")[:10]].tolist()
    return result


def alternatives(data, sales, snap, cutoff, users, only=None):
    buys, profiles, _ = data
    past = buys[(buys.ts < cutoff) & buys.ISIN.isin(snap.items)].copy()
    first_day = past.groupby("customerID").ts.transform("min")
    first = past[past.ts.eq(first_day)].drop_duplicates(["customerID","ISIN"]).copy()
    first["known"] = first.customerID.map(profiles.loc[profiles.ts < cutoff].groupby("customerID").ts.min())
    # Historical analogues had a customer record at least 30 days before their first eligible buy.
    analog = first[first.known <= first.ts - pd.Timedelta(days=30)].copy()
    analog["weight"] = np.exp2(-(pd.Timestamp(cutoff)-analog.ts).dt.days / 90)
    counts = analog.groupby("ISIN").weight.sum().reindex(snap.items, fill_value=0).to_numpy()
    global_pop = snap.stats[0] / max(snap.stats[0].sum(), 1)
    analog_prob = (counts + 30*global_pop) / (counts.sum()+30)
    last = sales[(sales.timestamp < cutoff) & sales.ISIN.isin(snap.items) & sales.customerID.isin(users)]
    sold = last.groupby(["customerID","ISIN"]).timestamp.max().reset_index()
    sold["weight"] = np.exp2(-(pd.Timestamp(cutoff)-pd.to_datetime(sold.timestamp)).dt.days/120)
    sale_groups = {uid:g for uid,g in sold.groupby("customerID")}
    recent = past.loc[past.ts >= pd.Timestamp(cutoff)-pd.Timedelta(days=90)]
    recent = recent.drop_duplicates(["customerID","ISIN"]).copy()
    recent["risk"] = recent.customerID.map(snap.profiles)
    count90 = recent.groupby("ISIN").size().reindex(snap.items, fill_value=0).to_numpy()
    pop90 = (count90 + 100*global_pop)/(count90.sum()+100)
    recent_by_risk = {}
    for risk, group in recent.groupby("risk"):
        counts = group.groupby("ISIN").size().reindex(snap.items, fill_value=0).to_numpy()
        recent_by_risk[risk] = (counts + 100*pop90)/(counts.sum()+100)
    names = ["popularity","profile_first","known_first","known_and_sales","recent_buyers","recent_risk","pop_and_sales"]
    rankings = {name:{} for name in ([only] if only else names)}
    ordered = lambda scores: snap.items[np.argsort(-scores, kind="stable")[:10]].tolist()
    pop10, analog10 = ordered(global_pop), ordered(analog_prob)
    profile_top = {risk:ordered(prob) for risk,prob in snap.by_risk.items()}
    recent_top = ordered(pop90)
    risk_top = {risk:ordered(prob) for risk,prob in recent_by_risk.items()}
    first_top = ordered(snap.first)
    for uid in users:
        if "recent_buyers" in rankings:
            rankings["recent_buyers"][uid] = recent_top
        if "recent_risk" in rankings:
            rankings["recent_risk"][uid] = risk_top.get(snap.profiles.get(uid), recent_top)
        if "popularity" in rankings:
            rankings["popularity"][uid] = pop10
        if "profile_first" in rankings:
            rankings["profile_first"][uid] = profile_top.get(snap.profiles.get(uid), first_top)
        if "known_first" in rankings:
            rankings["known_first"][uid] = analog10
        if "known_and_sales" not in rankings and "pop_and_sales" not in rankings:
            continue
        group = sale_groups.get(uid)
        if "pop_and_sales" in rankings:
            blended = pop10
            if group is not None:
                score = global_pop.copy()
                score[snap.items.get_indexer(group.ISIN)] += group.weight.to_numpy()*.15
                blended = ordered(score)
            rankings["pop_and_sales"][uid] = blended
        if "known_and_sales" not in rankings:
            continue
        if group is None:
            rankings["known_and_sales"][uid] = analog10
        else:
            score = analog_prob.copy()
            score[snap.items.get_indexer(group.ISIN)] += group.weight.to_numpy()*.15
            rankings["known_and_sales"][uid] = ordered(score)
    return rankings




