# AmbedkarGPT-Intern-Task

A simple RAG (Retrieval-Augmented Generation) based command-line Q&A system using LangChain. This project allows you to ask questions about a specific text document and get answers powered by a local LLM (Mistral 7B via Ollama).

## Features

- **Local RAG Pipeline**: Complete retrieval-augmented generation system running entirely on your machine
- **ChromaDB Vector Store**: Efficient local vector database for storing document embeddings
- **HuggingFace Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` for text embeddings
- **Ollama Integration**: Leverages Mistral 7B model running locally via Ollama
- **Interactive CLI**: Simple command-line interface for asking questions
- **No API Keys Required**: Everything runs locally, no external API dependencies

## Prerequisites

Before you begin, ensure you have the following installed:

1. **Python 3.8 or higher**
   - Check your version: `python --version` or `python3 --version`
   - Download from [python.org](https://www.python.org/downloads/) if needed

2. **Ollama**
   - Required for running the Mistral 7B model locally
   - See installation instructions below

## Step-by-Step Setup Guide

### Step 1: Install Ollama

#### Windows:
1. Visit [ollama.ai](https://ollama.ai/download)
2. Download the Windows installer
3. Run the installer and follow the setup wizard
4. Verify installation by opening a new terminal and running:
   ```bash
   ollama --version
   ```

#### macOS:
```bash
# Using Homebrew
brew install ollama

# Or download from ollama.ai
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

This will download the model (approximately 4.1 GB). Wait for the download to complete.

**Verify the model is available:**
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
   
   **Windows:**
   ```bash
   venv\Scripts\activate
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
   - `langchain-community` - Community integrations
   - `chromadb` - Vector database
   - `sentence-transformers` - HuggingFace embeddings

### Step 4: Verify Setup

Make sure:
- ✅ Python 3.8+ is installed
- ✅ Ollama is installed and running
- ✅ Mistral model is pulled (`ollama pull mistral`)
- ✅ Python dependencies are installed
- ✅ `speech.txt` file exists in the project directory

## How to Run the Project

1. **Ensure Ollama is running:**
   - Ollama should start automatically after installation
   - If not, start it manually (it runs as a service)

2. **Activate your virtual environment** (if using one):
   ```bash
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Run the main script:**
   ```bash
   python main.py
   ```

4. **First run:**
   - The script will load `speech.txt`
   - Split it into chunks
   - Create embeddings
   - Store them in ChromaDB (this may take a minute)
   - Initialize the RAG pipeline

5. **Ask questions:**
   - Type your question and press Enter
   - The system will retrieve relevant context and generate an answer
   - Type `exit` to quit

## Example Commands

Once the program is running, you can ask questions like:

```
Question: What is the real remedy mentioned in the text?
Question: What is the problem of caste according to the text?
Question: What analogy is used to describe social reform?
Question: What is the real enemy according to the text?
Question: exit
```

## Project Structure

```
AmbedkarGPT-Intern-Task/
│
├── main.py              # Main application script
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── speech.txt          # Source document for Q&A
├── .gitignore          # Git ignore rules
└── chroma_db/          # ChromaDB vector store (created automatically)
```

## How It Works

1. **Document Loading**: The `speech.txt` file is loaded using LangChain's TextLoader
2. **Text Chunking**: The text is split into chunks of 400 characters with 50 character overlap
3. **Embedding Creation**: Each chunk is converted to embeddings using HuggingFace's sentence transformer
4. **Vector Storage**: Embeddings are stored in a local ChromaDB database
5. **Question Processing**: When you ask a question:
   - The question is converted to an embedding
   - Similar chunks are retrieved from the vector store
   - The retrieved context + question is sent to Mistral via Ollama
   - The LLM generates an answer based on the context
6. **Answer Display**: The generated answer is displayed in the terminal

## Troubleshooting

### "Connection refused" or "Ollama not found"
- Make sure Ollama is installed and running
- Try restarting Ollama: `ollama serve` (in a separate terminal)

### "Model 'mistral' not found"
- Run: `ollama pull mistral`
- Wait for the download to complete

### Import errors
- Make sure you've activated your virtual environment
- Reinstall dependencies: `pip install -r requirements.txt --upgrade`

### ChromaDB errors
- Delete the `chroma_db` folder and rerun the script
- This will rebuild the vector database

## Notes

- The first run will take longer as it needs to create embeddings and build the vector store
- Subsequent runs will be faster as the vector store is persisted
- Make sure you have sufficient disk space (Mistral model is ~4.1 GB, embeddings are small)
- The system requires an internet connection only for the first-time model download

## License

This project is created for educational purposes.

