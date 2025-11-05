import pandas as pd

def _safe_col(df: pd.DataFrame, name: str) -> pd.Series:
    """Retorna a coluna se existir; senão, uma série de strings vazias."""
    if name in df.columns:
        return df[name].fillna("").astype(str)
    return pd.Series([""] * len(df), index=df.index, dtype="object")

def build_course_corpus(df_courses: pd.DataFrame) -> pd.Series:
    """
    Monta o texto base (corpus) combinando campos disponíveis.
    É tolerante à ausência de colunas como 'description' e 'tags'.
    """
    title   = _safe_col(df_courses, "title")
    provid  = _safe_col(df_courses, "provider")
    level   = _safe_col(df_courses, "level")
    skills  = _safe_col(df_courses, "skills")

    # usa 'tags' se existir; senão tenta 'Subject'; senão vazio
    tags    = _safe_col(df_courses, "tags")
    if (tags == "").all():
        tags = _safe_col(df_courses, "Subject")

    # usa 'description' se existir; senão cria uma pseudo descrição a partir dos outros campos
    descr   = _safe_col(df_courses, "description")
    if (descr == "").all():
        descr = (title + ". " +
                 _safe_col(df_courses, "Learning Product") + " " +
                 level + ". Skills: " + skills)

    # duration pode vir como 'duration' ou 'Duration'
    dur     = _safe_col(df_courses, "duration")
    if (dur == "").all():
        dur = _safe_col(df_courses, "Duration")

    corpus = (title + " " + provid + " " + level + " " + skills + " " + tags + " " + descr + " " + dur)
    corpus = corpus.str.replace(r"\s+", " ", regex=True).str.strip()
    return corpus

def build_user_profile_text(goal: str, skills: str, level: str) -> str:
    return f"objetivo: {goal}. skills: {skills}. nivel: {level}".lower()

def parse_skill_list(s: str) -> set:
    if not isinstance(s, str):
        return set()
    return set([x.strip().lower() for x in s.replace(";", ",").split(",") if x.strip()])
