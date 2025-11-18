"""
AmbedkarGPT-Intern-Task
A simple RAG-based command-line Q&A system using LangChain.
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
import os


def initialize_rag_system():
    """
    Initialize the RAG system by loading, chunking, and embedding the text.
    Returns the RetrievalQA chain ready for querying.
    """
    # Load the text document
    print("Loading speech.txt...")
    loader = TextLoader("speech.txt", encoding="utf-8")
    documents = loader.load()
    
    # Split text into chunks
    print("Splitting text into chunks...")
    text_splitter = CharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    
    # Create embeddings
    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create vector store and persist to disk
    print("Storing embeddings in ChromaDB...")
    persist_directory = "chroma_db"
    
    # Check if vector store already exists
    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        print("Loading existing vector store...")
        vectordb = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
    else:
        print("Creating new vector store...")
        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_directory
        )
        vectordb.persist()
    
    # Create retriever
    retriever = vectordb.as_retriever()
    
    # Initialize Ollama LLM
    print("Initializing Ollama LLM (Mistral)...")
    llm = Ollama(model="mistral")
    
    # Create RetrievalQA chain
    print("Building RetrievalQA pipeline...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False
    )
    
    print("RAG system initialized successfully!\n")
    return qa_chain


def main():
    """
    Main function to run the Q&A loop.
    """
    print("=" * 50)
    print("AmbedkarGPT-Intern-Task")
    print("RAG-based Q&A System")
    print("=" * 50)
    print()
    
    # Initialize the RAG system
    try:
        qa_chain = initialize_rag_system()
    except Exception as e:
        print(f"Error initializing RAG system: {e}")
        print("\nPlease ensure:")
        print("1. speech.txt exists in the current directory")
        print("2. Ollama is running and Mistral model is installed")
        print("3. All dependencies are installed (pip install -r requirements.txt)")
        return
    
    # Q&A loop
    print("Enter your questions (type 'exit' to quit):")
    print("-" * 50)
    
    while True:
        try:
            question = input("\nQuestion: ").strip()
            
            if question.lower() == "exit":
                print("\nThank you for using AmbedkarGPT!")
                break
            
            if not question:
                print("Please enter a valid question.")
                continue
            
            # Get answer from the RAG system
            print("\nThinking...")
            result = qa_chain.invoke({"query": question})
            answer = result.get("result", "No answer generated.")
            
            print(f"\nAnswer: {answer}")
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again or type 'exit' to quit.")


if __name__ == "__main__":
    main()
