pip install -r requirements.txt
if ($LASTEXITCODE -eq 0) {
    python -m streamlit run app_streamlit.py
}
