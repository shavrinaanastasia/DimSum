def approved_profiles(customers, cutoff):
    """Anna Shreyber's as-of questionnaire rule from the team's HW2 reproduction."""
    dates = customers.lastQuestionnaireDate.astype(str)
    eligible = (dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}") & dates.lt(cutoff)
                & dates.ne("2000-01-01") & customers.ts.lt(cutoff))
    return (customers.loc[eligible].sort_values(
        ["customerID", "lastQuestionnaireDate", "timestamp"], kind="stable")
        .drop_duplicates("customerID", keep="last"))


def as_of(tables, cutoff, policy):
    history = {key: table.loc[table.ts < cutoff] for key, table in tables.items()}
    if policy == "starter":
        transactions = history["tx"]
        history["tx"] = transactions.loc[transactions.transactionID >= 0].drop_duplicates()
        history["prices"] = history["prices"].loc[history["prices"].closePrice > 0]
    return history
