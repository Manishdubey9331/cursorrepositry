import streamlit as st
from rag import SoilRAG

st.set_page_config(page_title="SoilBot", page_icon="🌱", layout="wide")

@st.cache_resource(show_spinner=False)
def get_rag():
    return SoilRAG()

rag = get_rag()

with st.sidebar:
    st.title("🌱 SoilBot")
    st.markdown("Ask about soils, nutrients, pH, irrigation, and management.")
    if st.button("Rebuild index", use_container_width=True):
        rag.refresh_index()
        st.success("Index rebuilt. Your new notes are included.")
    st.divider()
    st.markdown("**Add knowledge**: Place `.md` files in the `data/` folder, then click Rebuild index.")

st.title("Soil Q&A Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I can help with soil questions. Try: 'How do I raise soil pH?' or 'What are the key differences between clay and sandy soils?'"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Ask about soil...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching notes..."):
            result = rag.answer(prompt, top_k=6)
        st.write(result["answer"])  # type: ignore
        with st.expander("Sources"):
            sources = result.get("sources", [])
            if sources:
                for src in sources:
                    st.write(f"- {src}")
            else:
                st.write("No sources found.")
        with st.expander("Retrieved context"):
            chunks = result.get("chunks", [])
            for ch in chunks:
                st.markdown(f"**{ch['source']}**")
                st.write(ch["text"])  # type: ignore
    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})  # type: ignore