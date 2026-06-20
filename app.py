import streamlit as st
import os
from core_rag import process_policy_pdfs, create_vector_store, get_rag_chain, format_docs_with_sources
from langchain_community.llms import Ollama 
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

st.set_page_config(page_title="Corporate Policy Q&A", layout="wide")
st.title("🏢 RAG-Based Company Policy Q&A System")

DATA_DIR = "./data/policies"
VECTOR_DIR = "./vector_store"

# Ensure data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

# Sidebar for Document Management
with st.sidebar:
    st.header("Document Management")
    uploaded_files = st.file_uploader("Upload Policy PDFs", type=["pdf"], accept_multiple_files=True)
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            with open(os.path.join(DATA_DIR, uploaded_file.name), "wb") as f:
                f.write(uploaded_file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} files.")
        
    if st.button("Build/Rebuild Vector Index"):
        with st.spinner("Processing PDFs and generating embeddings on GPU..."):
            if not os.listdir(DATA_DIR):
                st.error("No PDFs found. Please upload documents first.")
            else:
                chunks = process_policy_pdfs(DATA_DIR)
                st.session_state.vector_store = create_vector_store(chunks, VECTOR_DIR)
                st.success("Vector store indexed successfully using CUDA!")

# Main Interaction UI
query = st.text_input("Ask a question about company policies:", placeholder="e.g., What is the notice period for resignation?")

if query:
    # Initialize Vector Store if it exists but isn't in session state yet
    if "vector_store" not in st.session_state:
        if os.path.exists(VECTOR_DIR) and len(os.listdir(VECTOR_DIR)) > 0:
            st.session_state.vector_store = Chroma(
                persist_directory=VECTOR_DIR, 
                embedding_function=HuggingFaceEmbeddings(
                    model_name="all-MiniLM-L6-v2",
                    model_kwargs={"device": "cuda"}
                )
            )
        else:
            st.error("Vector store not found. Please upload documents and build the index in the sidebar first.")
            st.stop()
            
    # Initialize Local LLM (Running via Ollama background service)
    llm = Ollama(model="llama3")
    
    # Get components
    rag_chain, retriever = get_rag_chain(st.session_state.vector_store, llm)
    
    # Retrieve documents separately to extract metadata citations safely
    retrieved_docs = retriever.get_relevant_documents(query)
    _, sources = format_docs_with_sources(retrieved_docs)
    
    # Generate Answer
    with st.spinner("Searching policies and generating answer..."):
        answer = rag_chain.invoke(query)
        
    # Display Results
    st.subheader("Answer")
    st.write(answer)
    
    # Display Citations
    st.subheader("Source Citations")
    if not sources:
        st.info("No matching policy contexts were found for this query.")
    for src in sources:
        with st.expander(f"📖 {src['source']} — Page {src['page']}"):
            st.markdown(f"*...{src['content']}...*")