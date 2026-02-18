from typing import Any, Dict, List
import streamlit as st 
from backend.core import run_llm 

def _format_sources(context_docs: List[Any]) -> List[str]: 
    return [
        str((meta.get("source") or "Unknow"))
        for doc in (context_docs or [])
        if (meta := (getattr(doc, "metadata", None) or {})) is not None
    ]

st.set_page_config(page_title="LangChain Documentation Helper", layout="centered")
st.title("LangChain Documentation Helper Home page")

with st.sidebar:
    st.subheader("Session")
    if st.button("Clear chat history", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", 
         "content": "Ask me anything about LangChain documentation.",
         "sources": []}
    ]
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"- {source}")
prompt = st.chat_input("Ask a question about LangChain.")
if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "sources": []
    })
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Generating answer..."):
                response: Dict[str, Any] = run_llm(prompt)
                answer = str(response.get("answer", "")).strip() or "(Sorry, I couldn't find an answer to your question.)"
                sources = _format_sources(response.get("context", []))
            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            st.exception(e)