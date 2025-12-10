# 📚 PDF RAG System

An AI-powered Question-Answering system that extracts knowledge from PDF documents, including text, images, and mathematical formulas.

## ✨ Features

- 📄 **PDF Processing**: Extract text from multiple PDF files
- 🖼️ **Image Extraction**: Automatically extract and save images from PDFs
- 🔢 **Formula Detection**: Detect and extract LaTeX formulas using pix2tex/pix2text
- 🔍 **Semantic Search**: FAISS vector database for efficient similarity search
- 🤖 **AI Answers**: Groq LLM for intelligent question answering
- 💬 **Web UI**: Beautiful Streamlit interface
- ⌨️ **CLI Support**: Command-line interface for automation

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Groq API Key ([Get one here](https://console.groq.com/))

### Installation

- Clone the repository
   git clone https://github.com/YOUR_USERNAME/pdf-rag-system.git
   cd pdf-rag-system

- Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

- Install Dependencies
pip install -r requirements.txt



- Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

- Add your PDFs
mkdir pdfs
# Copy your PDF files to the pdfs folder

Running the Application
Web UI (Recommended):

streamlit run app.py


Command Line:

Bash

# Process PDFs
python main.py process

# Query mode
python main.py query

📁 Project Structure
pdf_rag_system/
├── .env.example        # Environment template
├── .gitignore          # Git ignore rules
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── config.py           # Configuration management
├── formula_extractor.py # Formula extraction module
├── pdf_processor.py    # PDF processing module
├── rag_pipeline.py     # RAG pipeline module
├── image_viewer.py     # Image viewing utilities
├── app.py              # Streamlit web UI
├── main.py             # CLI interface
└── pdfs/               # Place your PDFs here


📝 License
MIT License - feel free to use this project for any purpose.