# Recomendador de Cursos & Carreiras (Python + ML)

## Como rodar (Windows, Mac ou Linux)
1. Crie e ative um ambiente virtual
   ```bash
   python -m venv .venv
   # Windows
   .\.venv\Scripts\activate
   # Mac/Linux
   source .venv/bin/activate
   ```
2. Instale as dependências
   ```bash
   pip install -r requirements.txt
   ```
3. **CLI** (evite erro de import relativo rodando via módulo):
   ```bash
   python -m src.cli recommend -u U001 -g "analise de dados" -s "python, sql" -l Beginner -k 5
   ```
4. **Streamlit**:
   ```bash
   streamlit run src/app_streamlit.py
   ```

## Estrutura
- `src/` código-fonte
- `data/` CSVs de exemplo
- `requirements.txt` dependências

> Projeto acadêmico com dados sintéticos. Ajuste os CSVs conforme seu caso.
