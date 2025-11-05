import pandas as pd

def merge_and_rank(cbf_df: pd.DataFrame, cf_df: pd.DataFrame, alpha=0.6, topk=5, key="course_id"):
    df = cbf_df.merge(cf_df, on=key, how="outer")
    df["score_cbf"] = df["score_cbf"].fillna(0.0)
    df["score_cf"]  = df["score_cf"].fillna(0.0)
    df["score"] = alpha*df["score_cbf"] + (1-alpha)*df["score_cf"]
    return df.sort_values("score", ascending=False).head(topk)
