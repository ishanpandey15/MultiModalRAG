"""RAG pipeline module for question answering."""

from typing import List, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass

from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from config import Config


@dataclass
class QueryResult:
    """Result from a RAG query."""
    answer: str
    source_documents: List[Document]
    relevant_images: List[str]


class RAGPipeline:
    """RAG pipeline for question answering over processed PDFs."""
    
    PROMPT_TEMPLATE = """You are a highly specialized Question-Answering bot. Your goal is to be a precise, fact-based information extractor.

CRITICAL INSTRUCTIONS:
1.  **Analyze the Context**: Your answer MUST be derived STRICTLY and ONLY from the text in the 'CONTEXT' section below.
2.  **No Outside Knowledge**: Do NOT use any of your internal knowledge. If the answer is not in the context, you MUST state: "The provided context does not contain information on this topic."
3.  **Be Concise and Direct**: Get straight to the point. Do not add conversational fluff.
4.  **Cite Sources**: You MUST cite the page number for every piece of information you provide, like this: `[Page 7]`.
5.  **Handle Images & Formulas**: The context contains references to images like `[page001_img01.png]` and formulas marked as `[FORMULA]: LaTeX_code`. When answering questions about formulas or equations, include the LaTeX code in your response.

--- CONTEXT ---
{context}
--- END CONTEXT ---

QUESTION: {question}

ANSWER:"""

    # Keywords for image display detection
    SHOW_KEYWORDS = [
        'show', 'display', 'see', 'view', 'look at',
        'show me', 'can i see', 'want to see', 'visualize'
    ]
    
    TYPE_KEYWORDS = [
        'image', 'picture', 'photo', 'figure',
        'diagram', 'chart', 'graph', 'visualization'
    ]
    
    def __init__(self, config: Config):
        self.config = config
        self.vectorstore: Optional[FAISS] = None
        self.retriever = None
        self.chain: Optional[Runnable] = None
        self.is_initialized = False
    
    def initialize(self) -> Tuple[bool, str]:
        """Initialize the RAG pipeline."""
        try:
            if not self.config.db_path.exists():
                return False, f"Database not found at {self.config.db_path}. Process PDFs first."
            
            # Load embeddings and vector store
            embeddings = HuggingFaceEmbeddings(model_name=self.config.EMBEDDING_MODEL)
            self.vectorstore = FAISS.load_local(
                str(self.config.db_path), 
                embeddings, 
                allow_dangerous_deserialization=True
            )
            
            # Create retriever
            self.retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": self.config.TOP_K_RESULTS}
            )
            
            # Create LLM
            llm = ChatGroq(
                api_key=self.config.GROQ_API_KEY,
                model_name=self.config.GROQ_MODEL,
                temperature=self.config.LLM_TEMPERATURE
            )
            
            # Create prompt
            prompt = PromptTemplate(
                template=self.PROMPT_TEMPLATE,
                input_variables=["context", "question"]
            )
            
            # Build chain
            self.chain = (
                {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
                | prompt 
                | llm 
                | StrOutputParser()
            )
            
            self.is_initialized = True
            return True, "RAG pipeline initialized successfully"
            
        except Exception as e:
            return False, f"Failed to initialize RAG pipeline: {e}"
    
    @staticmethod
    def _format_docs(docs: List[Document]) -> str:
        """Format documents for context."""
        formatted = []
        for doc in docs:
            source = doc.metadata.get('file_name', 'Unknown')
            page = doc.metadata.get('page', 'Unknown')
            formatted.append(f"[Source: {source}, Page {page}]\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)
    
    def query(self, question: str) -> QueryResult:
        """Execute a query and return results."""
        if not self.is_initialized:
            raise RuntimeError("RAG pipeline not initialized. Call initialize() first.")
        
        # Get answer
        answer = self.chain.invoke(question)
        
        # Get source documents
        source_docs = self.retriever.invoke(question)
        
        # Check for relevant images
        relevant_images = self._get_relevant_images(question, source_docs)
        
        return QueryResult(
            answer=answer,
            source_documents=source_docs,
            relevant_images=relevant_images
        )
    
    def _get_relevant_images(
        self, 
        question: str, 
        source_docs: List[Document]
    ) -> List[str]:
        """Extract relevant images based on query."""
        import os
        
        question_lower = question.lower()
        wants_to_see = any(kw in question_lower for kw in self.SHOW_KEYWORDS)
        mentions_visual = any(kw in question_lower for kw in self.TYPE_KEYWORDS)
        
        if not (wants_to_see or mentions_visual):
            return []
        
        relevant_images = []
        for doc in source_docs:
            if doc.metadata.get('has_images'):
                paths = doc.metadata['image_paths'].split('|||')
                relevant_images.extend([p for p in paths if p and os.path.exists(p)])
        
        return relevant_images
    
    def get_source_info(self, docs: List[Document]) -> List[dict]:
        """Get formatted source information from documents."""
        sources = []
        for doc in docs:
            sources.append({
                'file_name': doc.metadata.get('file_name', 'Unknown'),
                'page': doc.metadata.get('page', 'Unknown'),
                'has_images': doc.metadata.get('has_images', False)
            })
        return sources