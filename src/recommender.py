import pandas as pd
from .data_loader import load_courses, load_careers, load_interactions, load_skill_mapping
from .models.content_based import ContentBasedRecommender
from .models.collaborative import CollaborativeRecommender
from .models.hybrid import merge_and_rank
from .preprocessing import parse_skill_list
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .config import ALPHA, TOPK

class CoursesCareersRecommender:
    def __init__(self, alpha=ALPHA, topk=TOPK):
        self.alpha = alpha
        self.topk = topk
        self.df_courses = load_courses()
        self.df_careers = load_careers()
        self.df_inter = load_interactions()
        self.df_map = load_skill_mapping()
        # modelos
        self.cbf = ContentBasedRecommender()
        self.cbf.fit(self.df_courses)
        self.cf = CollaborativeRecommender()
        self.cf.fit(self.df_inter)

    def recommend_courses(self, user_id: str, goal: str, skills: str, level: str):
        # 1) Candidato via CBF (texto: goal+skills+level)
        cbf_df = self.cbf.recommend(self.df_courses, goal, skills, level, topk=max(200, self.topk))
        candidates = cbf_df["course_id"].tolist()

        # 2) Score CF (se houver histórico)
        cf_df = self.cf.recommend_for_user(user_id, candidates, topk=len(candidates))

        # 3) Merge CBF+CF (score base)
        merged = merge_and_rank(
            cbf_df[["course_id", "Título", "provider", "level", "score_cbf"]],
            cf_df,
            alpha=self.alpha,
            topk=len(candidates)
        )

        # 4) Sinal de skills: overlap entre skills do usuário e skills do curso (skill_mapping.csv)
        from .preprocessing import parse_skill_list
        user_sk = parse_skill_list(skills)

        # mapa course_id -> set(skills)
        map_sk = {}
        for _, row in self.df_map.iterrows():
            map_sk[row["course_id"]] = parse_skill_list(row["skills"])

        overlaps = []
        for _, row in merged.iterrows():
            c_sk = map_sk.get(row["course_id"], set())
            overlaps.append(len(user_sk.intersection(c_sk)))

        merged["skill_overlap"] = overlaps
        max_ov = max(merged["skill_overlap"].max(), 1)  # evita divisão por zero
        merged["skill_overlap_norm"] = merged["skill_overlap"] / max_ov

        # 5) Sinal de nível: match exato do nível escolhido
        merged["level_match"] = (merged["level"].astype(str).str.lower() == str(level).lower()).astype(int)

        # 6) Score final com pesos (ajuste fino se quiser)
        #   - base: score (híbrido CBF/CF)
        #   - bonus por skills: até +0.30
        #   - bonus por nível: +0.10 se bater exatamente
        merged["score_final"] = (
            merged["score"].fillna(0.0)
            + 0.30 * merged["skill_overlap_norm"]
            + 0.10 * merged["level_match"]
        )

        # 7) Ordena pelo score_final e entrega Top-K, mantendo colunas de explicabilidade
        cols = ["course_id", "Título", "provider", "level",
                "score_cbf", "score_cf", "skill_overlap", "level_match", "score_final"]
        # adiciona colunas que existirem
        cols = [c for c in cols if c in merged.columns]
        out = merged.sort_values("score_final", ascending=False).head(self.topk)[cols].reset_index(drop=True)
        return out

    def recommend_careers(self, goal: str, skills: str, topk: int = 5):
        """
        Retorna as carreiras mais relacionadas ao objetivo e/ou habilidades do usuário.
        """
        # Combina o texto do objetivo e das skills do usuário
        user_text = (goal.strip() + " " + skills.strip()).lower()

        # Garante que existe uma coluna core_skills na base de carreiras
        if "core_skills" not in self.df_careers.columns:
            raise ValueError("O arquivo careers.csv precisa conter a coluna 'core_skills'.")

        # Cria corpus com as descrições das carreiras + habilidades principais
        self.df_careers["career_text"] = (
            self.df_careers["career_name"].fillna("") + " " +
            self.df_careers["description"].fillna("") + " " +
            self.df_careers["core_skills"].fillna("")
        ).str.lower()

        # Vetorização TF-IDF (texto do usuário x carreiras)
        vectorizer = TfidfVectorizer(stop_words="english")
        vectors = vectorizer.fit_transform([user_text] + self.df_careers["career_text"].tolist())
        user_vec = vectors[0:1]
        career_vecs = vectors[1:]

        # Similaridade entre o usuário e cada carreira
        similarities = cosine_similarity(user_vec, career_vecs).flatten()

        # Cria DataFrame de resultados
        df_result = self.df_careers.copy()
        df_result["similarity"] = similarities
        df_result = df_result.sort_values("similarity", ascending=False).head(topk)

        columns_to_show = ["career_name", "similarity", "core_skills", "description"]
        available_cols = [c for c in columns_to_show if c in df_result.columns]

        return df_result[available_cols]


    def skill_gaps(self, selected_courses):
        covered = set()
        for cid in selected_courses:
            row = self.df_map[self.df_map["course_id"]==cid]
            if not row.empty:
                covered |= parse_skill_list(row["skills"].values[0])
        # alvo: união das skills principais de todas as carreiras top-3
        target = set()
        top_careers = self.recommend_careers("", "", topk=3)
        for _, row in top_careers.iterrows():
            target |= parse_skill_list(row["core_skills"])
        return sorted(list(target - covered))
