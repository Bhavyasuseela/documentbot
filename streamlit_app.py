"""
streamlit_app.py

Optional bonus: a simple interactive web UI for the Document Q&A Bot,
as suggested in the assignment's "Optional: streamlit" prerequisite.

Run with:
    streamlit run streamlit_app.py
"""
import streamlit as st
from src.query import query_rag_pipeline

st.set_page_config(page_title="Document Q&A Bot", page_icon="📚")
st.title("📚 Document Q&A Bot")
st.caption(
    "Ask questions about the documents in your data/ folder. "
    "Answers are grounded strictly in retrieved context, with citations."
)

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask a question about your documents:")

if st.button("Ask") and question.strip():
    with st.spinner("Searching documents and generating an answer..."):
        try:
            result = query_rag_pipeline(question)
            st.session_state.history.append((question, result))
        except Exception as e:
            st.error(f"Error: {e}")

for q, result in reversed(st.session_state.history):
    st.markdown(f"**Q: {q}**")
    st.write(result["answer"])
    if result.get("citations"):
        seen, unique = set(), []
        for c in result["citations"]:
            key = (c["source"], c["page"])
            if key not in seen:
                seen.add(key)
                unique.append(c)
        sources = ", ".join(f"{c['source']} (Page {c['page']})" for c in unique)
        st.caption(f"Sources: {sources}")
    st.divider()
