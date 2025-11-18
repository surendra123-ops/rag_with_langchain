# AmbedkarGPT-Intern-Task

A simple RAG (Retrieval-Augmented Generation) based command-line Q&A system built with LangChain. This project demonstrates how to build a local, fully offline Q&A system that can answer questions based on a provided text document.

## Features

- **Local & Offline**: Runs 100% locally with no API keys or paid services required
- **RAG Architecture**: Uses Retrieval-Augmented Generation for accurate, context-aware answers
- **Vector Search**: Leverages ChromaDB for efficient semantic search
- **Local LLM**: Uses Ollama with Mistral 7B model running on your machine
- **Interactive CLI**: Simple command-line interface for asking questions
- **Persistent Storage**: Vector embeddings are stored locally for faster subsequent runs

## Prerequisites

Before you begin, ensure you have the following installed:

1. **Python 3.8+** - Check with `python --version` or `python3 --version`
2. **Ollama** - Required for running the Mistral LLM locally
3. **pip** - Python package manager (usually comes with Python)

## Step-by-Step Setup Guide

### Step 1: Install Ollama

#### Windows:
1. Download Ollama from [https://ollama.ai/download](https://ollama.ai/download)
2. Run the installer and follow the setup wizard
3. Verify installation by opening a new terminal and running:
   ```bash
   ollama --version
   ```

#### macOS:
```bash
brew install ollama
```

#### Linux:
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### Step 2: Pull Mistral Model

After installing Ollama, download the Mistral 7B model:

```bash
ollama pull mistral
```

This will download approximately 4.1 GB. Wait for the download to complete.

**Verify the model is installed:**
```bash
ollama list
```

You should see `mistral` in the list.

### Step 3: Install Python Dependencies

1. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   ```

2. **Activate the virtual environment:**
   
   **Windows (PowerShell):**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   
   **Windows (Command Prompt):**
   ```cmd
   venv\Scripts\activate.bat
   ```
   
   **macOS/Linux:**
   ```bash
   source venv/bin/activate
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

   This will install:
   - `langchain` - Core LangChain framework
   - `langchain-community` - Community integrations (Ollama, ChromaDB, etc.)
   - `chromadb` - Vector database for storing embeddings
   - `sentence-transformers` - HuggingFace embeddings model

### Step 4: Verify Setup

Ensure you have the following files in your project directory:
- `main.py`
- `speech.txt`
- `requirements.txt`
- `README.md`
- `.gitignore`

## How to Run the Project

1. **Make sure Ollama is running:**
   - On Windows/macOS: Ollama should run automatically after installation
   - On Linux: You may need to start the service:
     ```bash
     ollama serve
     ```
   - Keep this running in a separate terminal

2. **Activate your virtual environment** (if not already activated)

3. **Run the application:**
   ```bash
   python main.py
   ```

4. **Wait for initialization:**
   - The first run will take some time as it:
     - Loads and chunks the text
     - Downloads the embedding model (first time only)
     - Creates embeddings and stores them in ChromaDB
   - Subsequent runs will be faster as embeddings are cached

5. **Ask questions:**
   - Type your question and press Enter
   - The system will retrieve relevant context and generate an answer
   - Type `exit` to quit

## Example Commands

Once the application is running, you can ask questions like:

```
Question: What is the real remedy mentioned in the text?

Question: What is the problem of caste according to the text?

Question: How is social reform work described?

Question: What is the real enemy?

Question: exit
```

## Project Structure

```
AmbedkarGPT-Intern-Task/
│
├── main.py              # Main application file
├── speech.txt           # Source text document
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── .gitignore          # Git ignore rules
└── chroma_db/          # Vector database (created automatically, ignored by git)
```

## How It Works

1. **Document Loading**: The system loads `speech.txt` using LangChain's TextLoader
2. **Text Chunking**: Text is split into chunks of 400 characters with 50 character overlap
3. **Embedding Creation**: Each chunk is converted to embeddings using HuggingFace's `all-MiniLM-L6-v2` model
4. **Vector Storage**: Embeddings are stored in ChromaDB (local directory: `chroma_db`)
5. **Query Processing**: When you ask a question:
   - Your question is converted to an embedding
   - Similar chunks are retrieved from the vector store
   - The retrieved context + your question is sent to Mistral via Ollama
   - Mistral generates an answer based on the context
6. **Answer Display**: The generated answer is displayed in the terminal

## Troubleshooting

### Ollama Connection Error
- **Problem**: `Connection refused` or `Failed to connect to Ollama`
- **Solution**: Ensure Ollama is running. Check with `ollama list` or restart Ollama service

### Model Not Found
- **Problem**: `model 'mistral' not found`
- **Solution**: Run `ollama pull mistral` to download the model

### Import Errors
- **Problem**: `ModuleNotFoundError` when running `main.py`
- **Solution**: 
  - Ensure virtual environment is activated
  - Run `pip install -r requirements.txt` again
  - Check that you're using Python 3.8+

### Embedding Model Download
- **Problem**: Slow first run or download errors
- **Solution**: The `all-MiniLM-L6-v2` model (~80MB) downloads automatically on first use. Ensure you have internet connection for the first run only.

### ChromaDB Issues
- **Problem**: Permission errors or database corruption
- **Solution**: Delete the `chroma_db` folder and let the system recreate it

## Technical Details

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- **Chunk Size**: 400 characters
- **Chunk Overlap**: 50 characters
- **Vector Store**: ChromaDB (local persistence)
- **LLM**: Mistral 7B via Ollama
- **Chain Type**: "stuff" (all retrieved documents passed to LLM)

## License

This project is created for educational purposes as part of the AmbedkarGPT Intern Task.

## References

- [LangChain Documentation](https://python.langchain.com/docs/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [HuggingFace Sentence Transformers](https://www.sbert.net/docs/pretrained_models.html)
- [Ollama Documentation](https://github.com/ollama/ollama)
- [RetrievalQA Documentation](https://python.langchain.com/docs/use_cases/question_answering/)
