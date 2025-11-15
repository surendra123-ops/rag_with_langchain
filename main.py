from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

def main():
    print("Initializing AmbedkarGPT...")
    
    # Load the speech text
    print("Loading speech.txt...")
    loader = TextLoader("speech.txt", encoding="utf-8")
    documents = loader.load()
    
    # Split text into chunks
    print("Splitting text into chunks...")
    text_splitter = CharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    
    # Create embeddings
    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create and persist vector store
    print("Storing embeddings in ChromaDB...")
    persist_directory = "chroma_db"
    vectordb = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectordb.persist()
    print("Vector store created and persisted.")
    
    # Create retriever
    retriever = vectordb.as_retriever()
    
    # Initialize Ollama LLM
    print("Initializing Ollama (Mistral 7B)...")
    llm = Ollama(model="mistral")
    
    # Create RetrievalQA chain
    print("Building RAG pipeline...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    
    print("\n" + "="*60)
    print("AmbedkarGPT is ready! Ask your questions.")
    print("Type 'exit' to quit.")
    print("="*60 + "\n")
    
    # Main Q&A loop
    while True:
        question = input("Question: ").strip()
        
        if question.lower() == "exit":
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            print("\nThinking...")
            result = qa_chain({"query": question})
            answer = result["result"]
            print(f"\nAnswer: {answer}\n")
        except Exception as e:
            print(f"\nError: {e}\n")
            print("Make sure Ollama is running and Mistral model is available.")
            print("Run: ollama pull mistral\n")

if __name__ == "__main__":
    main()

