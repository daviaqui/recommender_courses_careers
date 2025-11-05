import pandas as pd
from .config import DATA_DIR

def load_courses():
    return pd.read_csv(DATA_DIR / "courses_pt.csv")

def load_careers():
    return pd.read_csv(DATA_DIR / "careers.csv")

def load_interactions():
    return pd.read_csv(DATA_DIR / "user_interactions.csv")

def load_skill_mapping():
    return pd.read_csv(DATA_DIR / "skill_mapping.csv")
