import pandas as pd
import hashlib
import os

input_path = "data/coursea_data.csv"   # mantenha o nome que você usou
output_path = "data/courses.csv"

if not os.path.exists(input_path):
    raise FileNotFoundError(f"Não encontrei o arquivo: {input_path}")

# lê o CSV
df = pd.read_csv(input_path)

# checa colunas essenciais do CSV novo
required = [
    "course_title",
    "course_organization",
    "course_Certificate_type",
    "course_rating",
    "course_difficulty",
    "course_students_enrolled",
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Colunas ausentes no CSV de entrada: {missing}\nCabeçalho lido: {list(df.columns)}")

# renomeia para as colunas padrão do projeto
df = df.rename(columns={
    "course_title": "title",
    "course_organization": "provider",
    "course_difficulty": "level",
    "course_rating": "rating",
    "course_Certificate_type": "tags",  # vamos usar o tipo de certificado como 'tags'
    # 'course_students_enrolled' mantemos só para compor a description
})

# garante tipos/limpeza
for col in ["title", "provider", "level", "tags"]:
    df[col] = df[col].fillna("").astype(str).str.strip()

# rating numérico
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

# skills não existe nesse dataset -> preenche vazio
df["skills"] = ""

# cria uma descrição simples (opcional, ajuda no CBF)
df["description"] = (
    df["title"].astype(str).str.strip() + " — " +
    df["level"].astype(str).str.strip() + " — " +
    df["tags"].astype(str).str.strip() +
    ". Students enrolled: " + df["course_students_enrolled"].astype(str).str.strip()
).str.replace(r"\s+", " ", regex=True).str.strip()

# cria ID único por título
df["course_id"] = df["title"].apply(lambda x: "CRS" + hashlib.md5(str(x).encode()).hexdigest()[:6].upper())

# seleciona e ordena as colunas finais
cols_out = ["course_id", "Título", "provider", "level", "skills", "rating", "tags", "description"]
df_out = df[cols_out].drop_duplicates(subset=["title"])

# salva
df_out.to_csv(output_path, index=False, encoding="utf-8")

print(f"✅ Novo arquivo salvo em: {output_path}")
print(f"Total de cursos: {len(df_out)}")
print(df_out.head(3))
