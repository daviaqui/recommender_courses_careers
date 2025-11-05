import pandas as pd
import os

# Caminhos de origem
base_path = "data/ESCO"
occ_path = os.path.join(base_path, "occupation.csv")
rel_path = os.path.join(base_path, "occupationSkillRelation.csv")
skill_path = os.path.join(base_path, "skill.csv")

def smart_read(path):
    """Tenta detectar automaticamente o separador (tab, vírgula, ponto e vírgula)."""
    for sep in ["\t", ";", ","]:
        try:
            df = pd.read_csv(path, sep=sep, nrows=50)
            if df.shape[1] > 1:
                return pd.read_csv(path, sep=sep)
        except Exception:
            continue
    return pd.read_csv(path)

print("📂 Loading ESCO files...")
df_occ = smart_read(occ_path)
df_rel = smart_read(rel_path)
df_skill = smart_read(skill_path)

print("✅ Arquivos carregados com sucesso!")

# === 1. Selecionar colunas principais ===
df_occ = df_occ.rename(columns={
    "conceptUri": "career_id",
    "preferredLabel": "career_name",
    "description": "description"
})[["career_id", "career_name", "description"]]

df_skill = df_skill.rename(columns={
    "conceptUri": "skill_id",
    "preferredLabel": "skill"
})[["skill_id", "skill"]]

df_rel = df_rel.rename(columns={
    "occupationUri": "career_id",
    "skillUri": "skill_id"
})[["career_id", "skill_id"]]

# === 2. Conectar carreiras e habilidades ===
df_rel = df_rel.merge(df_skill, on="skill_id", how="left").dropna(subset=["skill"])

# === 3. Agregar habilidades por carreira ===
agg_skills = df_rel.groupby("career_id")["skill"].apply(lambda x: ", ".join(sorted(set(x)))).reset_index()

# === 4. Criar careers.csv ===
df_careers = df_occ.merge(agg_skills, on="career_id", how="left")
df_careers = df_careers.rename(columns={"skill": "core_skills"})
df_careers["area"] = "General"
# df_careers["level"] = "N/A"

# === 5. Filtrar para 200 carreiras (opcional, para leveza) ===
df_careers = df_careers.head(200)
df_rel = df_rel[df_rel["career_id"].isin(df_careers["career_id"])]

# === 6. Salvar arquivos ===
out_careers = "data/careers.csv"
out_skills = "data/career_skill.csv"
df_careers.to_csv(out_careers, index=False, encoding="utf-8")
df_rel[["career_id", "skill"]].to_csv(out_skills, index=False, encoding="utf-8")

print("✅ Arquivos criados com sucesso:")
print(f" - {out_careers}  ({len(df_careers)} carreiras)")
print(f" - {out_skills}  ({len(df_rel)} relações carreira-skill)")
