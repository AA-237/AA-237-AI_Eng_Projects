import streamlit as st
import uuid

from core.model import get_chat_llm
from core.chains import build_tutor_chain, build_doc_qa_chain
from core.agents import build_agent
from core.utils import save_uploaded_file, extract_text_from_pdf
from core.memory import get_buffer_memory, get_summary_memory, clear_memory


st.set_page_config(page_title="Study Assistant", layout="wide")

# ---------- Sidebar ----------
st.sidebar.title("Settings")
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

session_id = st.sidebar.text_input("Session ID", value=st.session_state.session_id)

model_name = st.sidebar.text_input("Ollama model", value="llama3.2")
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, value=0.0)

llm = get_chat_llm(model_name, temperature)

# ---------- Page Title ----------
st.title("📚Study Assistant (Ollama + Llama3.2)")

tabs = st.tabs(["Tutor Chat", "Document Q&A", "Agent Tools", "Debug"])

# -------------------------------------------------------------------
# TUTOR CHAT (using buffer memory)
# -------------------------------------------------------------------
with tabs[0]:
    st.header("Tutor Chat (Full Conversation Memory)")

    if "tutor_chain" not in st.session_state:
        st.session_state.tutor_chain = build_tutor_chain()
        st.session_state.tutor_chat = []

    user_q = st.text_input("Ask the study tutor:")
    if st.button("Send"):
        if user_q:
            result = st.session_state.tutor_chain.invoke(
                {"question": user_q},
                config={"configurable": {"session_id": session_id}}
            )
            answer = str(result)
            st.session_state.tutor_chat.append((user_q, answer))

    for u, a in st.session_state.tutor_chat:
        st.markdown(f"**You:** {u}")
        st.markdown(f"**Tutor:** {a}")

# -------------------------------------------------------------------
# DOCUMENT Q&A (using summary memory)
# -------------------------------------------------------------------
with tabs[1]:
    st.header("Document Q&A (Summary Memory)")

    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])

    if uploaded:
        path = save_uploaded_file(uploaded)
        if uploaded.type == "application/pdf":
            text = extract_text_from_pdf(path)
        else:
            text = uploaded.getvalue().decode("utf-8")

        st.session_state.last_doc = text
        st.success("Document loaded.")
        st.write(text[:1000] + " ...")

    question = st.text_input("Ask something about the document:")

    if st.button("Ask Document"):
        if "last_doc" not in st.session_state:
            st.error("Upload a document first.")
        else:
            if "doc_chain" not in st.session_state:
                st.session_state.doc_chain = build_doc_qa_chain()

            # Combine document context with question
            doc_question = f"Document:\n{st.session_state.last_doc[:4000]}\n\nQuestion: {question}"
            
            result = st.session_state.doc_chain.invoke(
                {"question": doc_question},
                config={"configurable": {"session_id": f"{session_id}_doc"}}
            )
            answer = str(result)

            st.write("**Answer:**")
            st.write(answer)

# -------------------------------------------------------------------
# AGENT WITH TOOLS (Wikipedia + Calculator)
# -------------------------------------------------------------------
with tabs[2]:
    st.header("Agent Tools")

    agent_query = st.text_input("Ask something (Wikipedia + Calculator):")
    if st.button("Run Agent"):
        agent = build_agent(llm)
        result = agent.invoke({"input": agent_query})
        st.write("**Agent Answer:**")
        st.write(str(result))

# -------------------------------------------------------------------
# DEBUG TAB
# -------------------------------------------------------------------
with tabs[3]:
    st.header("Debug & Memory Inspector")
    st.write("Session:", session_id)
    st.write("Model:", model_name)

    if st.button("Inspect Buffer Memory"):
        mem = get_buffer_memory(session_id)
        st.json([{"type": type(m).__name__, "content": m.content} for m in mem.messages_list])

    if st.button("Inspect Summary Memory"):
        mem = get_summary_memory(llm, f"{session_id}_doc")
        st.json([{"type": type(m).__name__, "content": m.content} for m in mem.messages_list])

    if st.button("Clear All Memory"):
        clear_memory(session_id)
        clear_memory(f"{session_id}_doc")
        st.success("Memory cleared!")
        st.session_state.tutor_chat = []