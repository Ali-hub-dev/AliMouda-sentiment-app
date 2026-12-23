"""Page de l'assistant du cours (TP7) : elle appelle l'API, comme la page du TP5.

Lancer, API déjà démarrée : streamlit run ui/rag_app.py --server.port 8502
"""
import os

import httpx
import streamlit as st

API = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Assistant du cours")
st.title("Assistant du cours")
try:
    stats = httpx.get(f"{API}/v1/rag/stats", timeout=60).raise_for_status().json()
    st.caption(f"{stats['chunks']} passages indexés, modèle {stats['modele_llm']}")
    if stats["chunks"] == 0:
        st.warning("Index vide : lancez python -m rag.ingest, puis relancez l'API.")
except httpx.HTTPError:
    st.error("API injoignable : lancez d'abord uvicorn api.main:app")
    st.stop()

question = st.text_input("Votre question sur les TP 5, 6 et 7")
if st.button("Demander") and question.strip():
    with st.spinner("Recherche, puis réponse du modèle : jusqu'à une ou deux minutes..."):
        try:
            r = httpx.post(f"{API}/v1/rag/ask", json={"question": question}, timeout=600)
        except httpx.HTTPError:
            st.error("L'API n'a pas répondu à temps.")
            st.stop()
    if r.status_code == 422:
        st.warning("Question refusée : entre 3 et 2000 caractères.")
    elif r.status_code != 200:
        st.error("Index ou modèle indisponible : Ollama est-il lancé ?")
    else:
        corps = r.json()
        reponse = corps["answer"]
        (st.info if reponse["hors_corpus"] else st.success)(reponse["reponse"])
        for c in reponse["citations"]:
            st.markdown(f"**{c['source']}**, {c['section']}")
            st.code(c["extrait"], language=None)
        with st.expander(f"Passages lus ({corps['latence_s']:.0f} s)"):
            st.dataframe(corps["sources"], hide_index=True)
