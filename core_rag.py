import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Document Ingestion and Chunking
def process_policy_pdfs(pdf_folder_path):
    all_docs = []
    
    # Iterate through all PDFs in the data directory
    if not os.path.exists(pdf_folder_path):
        return []
        
    for file in os.listdir(pdf_folder_path):
        if file.endswith(".pdf"):
            file_path = os.path.join(pdf_folder_path, file)
            loader = PyPDFLoader(file_path)
            all_docs.extend(loader.load())
            
    # Split text into manageable chunks while maintaining paragraph context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(all_docs)
    return chunks

# 2. Vector Indexing (Forced onto CUDA GPU)
def create_vector_store(chunks, persist_directory="./vector_store"):
    # Initialize sentence-transformers model explicitly pointing to CUDA
    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda"}
    )
    
    # Build and persist Chroma DB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory
    )
    return vector_store

# 3. Format Retrieved Chunks with Source Citations
def format_docs_with_sources(docs):
    formatted_context = []
    sources = []
    
    for i, doc in enumerate(docs):
        source_name = os.path.basename(doc.metadata.get("source", "Unknown Policy"))
        page_num = doc.metadata.get("page", 0) + 1  # pypdf uses 0-indexed pages
        
        context_block = f"--- Context Chunk {i+1} (Source: {source_name}, Page: {page_num}) ---\n{doc.page_content}"
        formatted_context.append(context_block)
        
        sources.append({"source": source_name, "page": page_num, "content": doc.page_content})
        
    return "\n\n".join(formatted_context), sources

# 4. RAG Pipeline Initialization
def get_rag_chain(vector_store, llm):
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # Construct a strict grounding prompt
    template = """You are an authoritative corporate policy assistant. Answer the user's question accurately using ONLY the provided context below. 
    If the answer cannot be found in the context, state clearly that the information is not available in the current policy documents. Do not invent answers.

    Context:
    {context}

    Question: {question}
    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Chain setup using LangChain Expression Language (LCEL)
    rag_chain = (
        {"context": retriever | (lambda docs: format_docs_with_sources(docs)[0]), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever