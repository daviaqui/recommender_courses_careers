# src/offline_eval.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .data_loader import load_courses, load_interactions, load_skill_mapping, load_careers
from .models.content_based import ContentBasedRecommender
from .models.collaborative import CollaborativeRecommender
from .models.hybrid import merge_and_rank
from .preprocessing import parse_skill_list, build_course_corpus, build_user_profile_text
from .evaluator import precision_at_k, recall_at_k, average_precision

RNG = np.random.default_rng(42)

def split_train_test_by_user(df, test_ratio=0.2, min_items=2):
    """Holdout por usuário: para cada user com >= min_items, joga ~20% para teste."""
    train_rows, test_rows = [], []
    for uid, grp in df.groupby("user_id"):
        if len(grp) < min_items:
            train_rows.append(grp)
            continue
        idx = grp.index.to_list()
        n_test = max(1, int(len(idx) * test_ratio))
        test_idx = set(RNG.choice(idx, size=n_test, replace=False).tolist())
        train_rows.append(grp.loc[[i for i in idx if i not in test_idx]])
        test_rows.append(grp.loc[[i for i in idx if i in test_idx]])
    train_df = pd.concat(train_rows, ignore_index=True)
    test_df  = pd.concat(test_rows, ignore_index=True) if test_rows else pd.DataFrame(columns=df.columns)
    return train_df, test_df

def evaluate(topk=5, alpha=0.6):
    # 1) Carregar dados
    df_courses = load_courses()
    df_inters  = load_interactions()
    df_map     = load_skill_mapping()
    df_careers = load_careers()  # opcional (para skill gaps/carreiras)

    # 2) Split por usuário
    train_df, test_df = split_train_test_by_user(df_inters, test_ratio=0.2, min_items=2)

    # 3) Fit CBF nos cursos
    cbf = ContentBasedRecommender(max_features=5000, ngram_range=(1,2))
    cbf.fit(df_courses)

    # 4) Fit CF no treino
    cf = CollaborativeRecommender(n_components=50, random_state=42)
    cf.fit(train_df)

    # 5) Loop de avaliação por usuário (ranking offline)
    precisions, recalls, aps = [], [], []

    all_course_ids = df_courses["course_id"].tolist()
    # mapeamento de skills por curso (para reuso)
    skill_map = {row["course_id"]: parse_skill_list(row["skills"])
                 for _, row in df_map.iterrows()}

    for uid, grp in test_df.groupby("user_id"):
        # Ground-truth (itens do usuário que ficaram no teste)
        gt_items = grp["course_id"].tolist()

        # Perfil "simples" do usuário (opcional): podemos inferir skills a partir do treino dele
        # Aqui: coletamos skills dos cursos que ele avaliou no treino
        train_items_user = train_df[train_df["user_id"]==uid]["course_id"].unique().tolist()
        user_skills = set()
        for cid in train_items_user:
            user_skills |= skill_map.get(cid, set())
        skills_str = ", ".join(sorted(user_skills)) if user_skills else ""

        # 5.1) Score CBF
        user_text = build_user_profile_text(goal="", skills=skills_str, level="")
        user_vec = cbf.vectorizer.transform([user_text])
        sims = (cbf.vectorizer.transform([user_text]) @ cbf.course_vectors.T).toarray().ravel() \
               if cbf.course_vectors is not None else np.zeros(len(all_course_ids))
        cbf_scores = pd.DataFrame({"course_id": cbf.course_ids, "score_cbf": sims})

        # 5.2) Score CF para todos os candidatos
        cf_scores = []
        for cid in all_course_ids:
            cf_scores.append((cid, cf.predict_score(uid, cid, default=0.0)))
        cf_df = pd.DataFrame(cf_scores, columns=["course_id", "score_cf"])

        # 5.3) Fundir e rankear (híbrido)
        merged = merge_and_rank(
            cbf_df=cbf_scores.merge(df_courses[["course_id","title","provider","level"]], on="course_id", how="left"),
            cf_df=cf_df,
            alpha=alpha,
            topk=len(all_course_ids),
            key="course_id"
        )

        # 5.4) BONUS explicável (skills e nível) – igual ao seu pipeline
        # overlap de skills
        overlaps = []
        for _, row in merged.iterrows():
            c_sk = skill_map.get(row["course_id"], set())
            overlaps.append(len(user_skills.intersection(c_sk)))
        merged["skill_overlap"] = overlaps
        max_ov = max(merged["skill_overlap"].max(), 1)
        merged["skill_overlap_norm"] = merged["skill_overlap"] / max_ov
        # nível (se quiser usar): aqui não temos nível-alvo do usuário => desliga (=0)
        merged["level_match"] = 0.0

        merged["score_final"] = (
            merged["score"].fillna(0.0)
            + 0.30 * merged["skill_overlap_norm"]
            + 0.10 * merged["level_match"]
        )

        ranked = merged.sort_values("score_final", ascending=False)["course_id"].tolist()

        # 5.5) Métricas de ranking
        precisions.append(precision_at_k(ranked, gt_items, k=topk))
        recalls.append(recall_at_k(ranked, gt_items, k=topk))
        aps.append(average_precision(ranked, gt_items, k=topk))

    # 6) RMSE/MAE do CF (predição de score nos pares de TESTE)
    if not test_df.empty:
        y_true, y_pred = [], []
        for _, row in test_df.iterrows():
            y_true.append(float(row["score"]))
            y_pred.append(cf.predict_score(row["user_id"], row["course_id"], default=0.0))
        y_true = np.array(y_true); y_pred = np.array(y_pred)
        rmse = float(np.sqrt(np.mean((y_true - y_pred)**2)))
        mae  = float(np.mean(np.abs(y_true - y_pred)))
    else:
        rmse = mae = float("nan")

    # 7) Agregar e imprimir
    results = {
        "TOPK": topk,
        "alpha": alpha,
        "users_avaliados": int(test_df["user_id"].nunique()),
        "Precision@K (média)": float(np.mean(precisions)) if precisions else 0.0,
        "Recall@K (média)": float(np.mean(recalls)) if recalls else 0.0,
        "MAP@K (média)": float(np.mean(aps)) if aps else 0.0,
        "RMSE (CF)": rmse,
        "MAE (CF)": mae,
    }
    return results

if __name__ == "__main__":
    out = evaluate(topk=5, alpha=0.6)
    print("\n==== RESULTADOS OFFLINE ====")
    for k, v in out.items():
        print(f"{k}: {v}")
