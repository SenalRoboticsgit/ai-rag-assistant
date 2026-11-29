import streamlit as st
from pypdf import PdfReader
from google import genai
import numpy as np
import os

# Page Config
st.set_page_config(page_title="AI Document Assistant (RAG)", page_icon="🤖", layout="wide")
st.title("🤖 AI Personal Knowledge Assistant (RAG)")
st.caption("Persistent Memory සමඟ ඔයාගේ PDF දත්ත ස්ථිරව මතක තබාගන්නා AI සහායකයා")

MEMORY_FILE = "rag_memory.npz"

# Load saved memory if available
if "doc_vecs" not in st.session_state and os.path.exists(MEMORY_FILE):
    data = np.load(MEMORY_FILE, allow_pickle=True)
    st.session_state["doc_vecs"] = data["vecs"]
    st.session_state["chunks"] = data["chunks"].tolist()

# Sidebar for API Key & File Upload
with st.sidebar:
    st.header("⚙️ සැකසුම් (Settings)")
    default_key = ""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            default_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

    api_key = st.text_input("Gemini API Key එක ඇතුළත් කරන්න:", value=default_key, type="password")
    
    uploaded_files = st.file_uploader("PDF ගොනු Upload කරන්න", type=["pdf"], accept_multiple_files=True)
    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("Save & Process")
    with col2:
        clear_btn = st.button("Clear Memory")

    if "chunks" in st.session_state:
        st.success(f"💾 මතකයේ ඇති කොටස්: {len(st.session_state['chunks'])}")

# Clear Memory Logic
if clear_btn:
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)
    st.session_state.pop("doc_vecs", None)
    st.session_state.pop("chunks", None)
    st.session_state.messages = []
    st.rerun()

# Helper function to split text
def get_text_chunks(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# Helper function to get embedding vector safely
def get_embedding(client, text):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return res.embeddings[0].values

# Cosine Similarity Search
def find_top_chunks(query_vec, doc_vecs, chunks, top_k=3):
    q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    d_norms = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-10)
    similarities = np.dot(d_norms, q_norm)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [chunks[i] for i in top_indices]

# Process PDFs & Save to Persistent Memory
if process_btn:
    if not api_key:
        st.sidebar.error("මුලින්ම Gemini API Key එක ඇතුළත් කරන්න!")
    elif not uploaded_files:
        st.sidebar.warning("මුලින්ම PDF ගොනුවක් තෝරන්න!")
    else:
        try:
            with st.spinner("PDF කියවා Persistent Memory එකට Save කරමින් පවතී..."):
                client = genai.Client(api_key=api_key)
                raw_text = ""
                for pdf in uploaded_files:
                    reader = PdfReader(pdf)
                    for page in reader.pages:
                        extracted = page.extract_text()
                        if extracted:
                            raw_text += extracted + "\n"
                
                if not raw_text.strip():
                    st.error("මෙම PDF ගොනුවෙන් අකුරු කියවීමට නොහැක (Scanned Image PDF එකක් විය හැක).")
                else:
                    new_chunks = get_text_chunks(raw_text)
                    new_embeddings = [get_embedding(client, chunk) for chunk in new_chunks]
                    new_vecs = np.array(new_embeddings, dtype='float32')

                    if "doc_vecs" in st.session_state:
                        st.session_state["doc_vecs"] = np.vstack([st.session_state["doc_vecs"], new_vecs])
                        st.session_state["chunks"].extend(new_chunks)
                    else:
                        st.session_state["doc_vecs"] = new_vecs
                        st.session_state["chunks"] = new_chunks

                    np.savez(MEMORY_FILE, vecs=st.session_state["doc_vecs"], chunks=np.array(st.session_state["chunks"], dtype=object))
                    st.success("✅ සාර්ථකව AI මතකයට Save වුණා!")
                    st.rerun()
        except Exception as e:
            st.error(f"දෝෂයක් ඇති විය (Error): {e}")

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("ඔයාගේ PDF එක ගැන ප්‍රශ්නයක් අහන්න..."):
    if not api_key:
        st.error("කරුණාකර වම් පැත්තේ තීරුවට Gemini API Key එක ඇතුළත් කරන්න.")
    elif "doc_vecs" not in st.session_state:
        st.warning("මුලින්ම PDF ගොනුවක් Upload කර 'Save & Process' ඔබන්න.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("සිතමින් පවතී..."):
                    client = genai.Client(api_key=api_key)
                    q_vec = np.array(get_embedding(client, prompt), dtype='float32')
                    
                    relevant_chunks = find_top_chunks(
                        q_vec, 
                        st.session_state["doc_vecs"], 
                        st.session_state["chunks"], 
                        top_k=3
                    )
                    context = "\n\n".join(relevant_chunks)
                    
                    full_prompt = f"""You are a helpful AI assistant. Answer the user's question based ONLY on the provided context. 
If the answer is not in the context, say that you cannot find it in the uploaded documents. Answer in the same language the user asks (Sinhala or English).

Context:
{context}

Question: {prompt}"""

                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=full_prompt
                    )
                    answer = response.text
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"පිළිතුර ලබාගැනීමේදී දෝෂයක් ඇති විය: {e}")
