# 🤖 AI Personal Knowledge Assistant (RAG System)

A full-stack Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, and **Google Gemini API**. Users can upload PDF documents, store vector embeddings permanently, and ask context-aware questions in Sinhala or English.

🔗 **Live App:** [Click here to try the Live Demo](https://ai-rag-assistant-eq9mfqpmmggfcdbwegth8k.streamlit.app/)

## ✨ Features
- **Multi-PDF Processing:** Extracts and chunks text from multiple PDF files.
- **Persistent Vector Memory:** Saves embeddings locally so data persists across sessions.
- **Semantic Search:** Uses cosine similarity (`NumPy`) to retrieve the most relevant document sections.
- **Bilingual Support:** Understands and responds in both Sinhala and English.

## 🛠️ Tech Stack
- **Frontend/UI:** Streamlit
- **AI & Embeddings:** Google GenAI SDK (`gemini-2.5-flash` & `text-embedding-004`)
- **Vector Math:** NumPy
- **Deployment:** GitHub & Streamlit Community Cloud
