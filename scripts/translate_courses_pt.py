import pandas as pd
from deep_translator import GoogleTranslator
from tqdm import tqdm
from pathlib import Path

# Caminhos
data_dir = Path("data")
input_csv = data_dir / "courses.csv"
output_csv = data_dir / "courses_pt.csv"

print(f"📘 Lendo arquivo base: {input_csv}")
df = pd.read_csv(input_csv)

# Campos a traduzir
cols_to_translate = ["title", "tags", "description"]

translator = GoogleTranslator(source="auto", target="pt")

def traduzir(texto):
    try:
        if pd.isna(texto) or not str(texto).strip():
            return texto
        return translator.translate(str(texto))
    except Exception:
        return texto  # em caso de erro, mantém o original

print("🔄 Traduzindo colunas para português...")
for col in cols_to_translate:
    if col in df.columns:
        tqdm.pandas(desc=f"Traduzindo {col}")
        df[col] = df[col].progress_apply(traduzir)

df.to_csv(output_csv, index=False, encoding="utf-8")
print(f"✅ Tradução concluída e salva em: {output_csv}")
