import sys
from pathlib import Path

# garante que a raiz do projeto entre no sys.path (import absoluto)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
from src.recommender import CoursesCareersRecommender

# ----------------- CONFIG & ESTILO -----------------
st.set_page_config(page_title="Recomendador de Cursos & Carreiras", layout="wide")

# CSS para centralizar container, aumentar título, botão full-width e dar cara de app
st.markdown("""
<style>
/* largura máxima do conteúdo central */
.block-container { max-width: 980px !important; padding-top: 1.5rem; }
/* título grande e centralizado */
h1.app-title { text-align:center; font-size: 2.2rem; margin-bottom: .2rem; }
/* subtítulo */
p.subtle { text-align:center; color: #9aa0a6; margin-top: 0; }
/* botão full width */
.stButton > button { width: 100%; height: 3rem; font-weight: 600; }
/* labels mais legíveis */
.stMarkdown label, .stTextInput label, .stTextArea label, .stSelectbox label { font-weight: 600; }
/* dica pequena à direita */
.hint { color:#9aa0a6; font-size: .9rem; margin-top: .5rem; }
</style>
""", unsafe_allow_html=True)

# ----------------- CABEÇALHO -----------------
st.markdown('<h1 class="app-title">🎓 Recomendador de Cursos &amp; Carreiras</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtle">MVP acadêmico para fins educacionais. Dados sintéticos.</p>', unsafe_allow_html=True)
st.markdown("---")

# ----------------- FORM PRINCIPAL (no centro, sem sidebar) -----------------
# inputs principais (bem enxutos para lembrar o mock)
# ----------------- FORM PRINCIPAL -----------------
user_id = st.text_input("ID do usuário", value="U001")

level = st.selectbox("Nível", ["Beginner", "Intermediate", "Advanced"], index=0)

# filtrar_nivel = st.checkbox("Filtrar somente cursos do nível escolhido", value=False)

goal = st.text_input('Qual é o seu objetivo profissional?', value="Engenheiro")

skills = st.text_area('Skills', value="python, sql, lógica", height=110)

col1, col2 = st.columns([1, 1], gap="large")
with col1:
    topk = st.number_input("Top K", min_value=3, max_value=10, value=5, step=1)
with col2:
    metodo = st.selectbox(
        "Método",
        ["Híbrido (CBF+CF)", "Somente Conteúdo (TF-IDF)", "Somente CF (SVD)"],
        index=0
    )
    st.markdown('<div class="hint">Use "Somente CF" quando houver histórico de interações.</div>', unsafe_allow_html=True)


# ----------------- AÇÃO -----------------
if st.button("Recomendar"):
    # define alpha conforme método escolhido
    if metodo.startswith("Somente Conteúdo"):
        alpha = 1.0
    elif metodo.startswith("Somente CF"):
        alpha = 0.0
    else:
        alpha = 0.6  # híbrido

    rec = CoursesCareersRecommender(topk=topk, alpha=alpha)
    courses = rec.recommend_courses(user_id, goal, skills, level)
    careers = rec.recommend_careers(goal, skills, topk=3)
    gaps = rec.skill_gaps(courses['course_id'].tolist())

    # if filtrar_nivel:
    #     courses = courses[courses["level"].str.lower() == level.lower()].reset_index(drop=True)

    st.markdown("### Cursos recomendados")
    cols_show = [c for c in ["Título","provider","level","skill_overlap","level_match","score_final"] if c in courses.columns]
    if cols_show:
        st.dataframe(courses[cols_show], use_container_width=True)
    else:
        st.dataframe(courses, use_container_width=True)

    st.markdown("### Carreiras relacionadas")
    st.dataframe(careers.reset_index(drop=True), use_container_width=True)

    # st.markdown("### Gaps de habilidades (sugestões de foco)")
    # if gaps:
    #     st.write(", ".join(gaps))
    # else:
    #     st.write("Nenhum gap identificado.")

else:
    st.info("Preencha os campos e clique em **Recomendar**.")

