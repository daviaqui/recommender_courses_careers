from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SEED = 42
TOPK = 5
ALPHA = 0.6  # peso do conteúdo no híbrido
