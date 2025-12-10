"""PDF processing and vector database building module."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass

import fitz
import torch
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import Config
from formula_extractor import FormulaExtractor


@dataclass
class ProcessingStats:
    """Statistics from PDF processing."""
    total_pages: int = 0
    total_images: int = 0
    total_formulas: int = 0
    processed_files: List[str] = None
    
    def __post_init__(self):
        if self.processed_files is None:
            self.processed_files = []


@dataclass
class PageData:
    """Data extracted from a single page."""
    text: str
    image_paths: List[str]
    file_path: str
    page_num: int
    file_name: str


class PDFProcessor:
    """Handles PDF processing and vector database creation."""
    
    def __init__(self, config: Config):
        self.config = config
        self.formula_extractor = FormulaExtractor(
            min_image_size=config.MIN_IMAGE_SIZE,
            enable=config.ENABLE_FORMULA_EXTRACTION
        )
        self.stats = ProcessingStats()
    
    def get_pdf_files(self) -> List[Path]:
        """Get all PDF files from the configured folder."""
        return list(self.config.PDF_FOLDER.glob("*.pdf"))
    
    def process_single_pdf(
        self, 
        pdf_path: Path,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> Dict[str, PageData]:
        """Process a single PDF file and extract data."""
        extracted_data = {}
        
        try:
            with fitz.open(str(pdf_path)) as pdf_document:
                file_name = pdf_path.stem
                pdf_image_folder = self.config.IMAGE_FOLDER / file_name
                pdf_image_folder.mkdir(exist_ok=True)
                
                total_pages = len(pdf_document)
                
                for page_num, page in enumerate(pdf_document):
                    page_data = self._process_page(
                        page, page_num, pdf_document, 
                        pdf_path, file_name, pdf_image_folder
                    )
                    
                    page_key = f"{file_name}_page_{page_num + 1:03d}"
                    extracted_data[page_key] = page_data
                    
                    if progress_callback:
                        progress_callback(
                            f"Processing {file_name}: Page {page_num + 1}/{total_pages}"
                        )
                
                self.stats.processed_files.append(pdf_path.name)
                
        except Exception as e:
            if progress_callback:
                progress_callback(f"Error processing {pdf_path.name}: {e}")
        
        return extracted_data
    
    def _process_page(
        self,
        page,
        page_num: int,
        pdf_document,
        pdf_path: Path,
        file_name: str,
        image_folder: Path
    ) -> PageData:
        """Process a single page and extract text, images, and formulas."""
        text = page.get_text("text")
        image_paths = []
        
        try:
            images = page.get_images(full=True)
            
            for img_index, img in enumerate(images, start=1):
                try:
                    xref = img[0]
                    base_image = pdf_document.extract_image(xref)
                    img_bytes = base_image["image"]
                    
                    # Save image
                    image_path = image_folder / f"page{page_num + 1:03d}_img{img_index:02d}.{base_image['ext']}"
                    image_path.write_bytes(img_bytes)
                    image_paths.append(str(image_path))
                    self.stats.total_images += 1
                    
                    # Try formula extraction
                    latex = self.formula_extractor.extract_formula(img_bytes)
                    if latex:
                        text += f"\n[FORMULA]: {latex}"
                        self.stats.total_formulas += 1
                        
                except Exception:
                    continue
                    
        except Exception:
            pass
        
        self.stats.total_pages += 1
        
        return PageData(
            text=text,
            image_paths=image_paths,
            file_path=str(pdf_path),
            page_num=page_num + 1,
            file_name=file_name
        )
    
    def create_documents(self, extracted_data: Dict[str, PageData]) -> List[Document]:
        """Create LangChain Documents from extracted data."""
        documents = []
        
        for page_data in extracted_data.values():
            content = page_data.text.strip()
            
            if page_data.image_paths:
                image_refs = ' | '.join(
                    f'[{Path(p).name}]' for p in page_data.image_paths
                )
                content += f"\n\n=== IMAGES ON THIS PAGE ===\n{image_refs}"
            
            doc = Document(
                page_content=content,
                metadata={
                    'source': page_data.file_path,
                    'file_name': page_data.file_name,
                    'page': page_data.page_num,
                    'image_paths': '|||'.join(page_data.image_paths),
                    'has_images': bool(page_data.image_paths)
                }
            )
            documents.append(doc)
        
        return documents
    
    def build_vector_store(
        self, 
        documents: List[Document],
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> FAISS:
        """Build and save FAISS vector store from documents."""
        if progress_callback:
            progress_callback("Creating embeddings...")
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        embeddings = HuggingFaceEmbeddings(
            model_name=self.config.EMBEDDING_MODEL,
            model_kwargs={'device': device}
        )
        
        if progress_callback:
            progress_callback("Building vector database...")
        
        vectorstore = FAISS.from_documents(documents=documents, embedding=embeddings)
        
        if progress_callback:
            progress_callback("Saving database...")
        
        vectorstore.save_local(str(self.config.db_path))
        
        return vectorstore
    
    def process_all_pdfs(
        self,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> tuple[bool, ProcessingStats]:
        """Process all PDFs and build vector database."""
        pdf_paths = self.get_pdf_files()
        
        if not pdf_paths:
            return False, self.stats
        
        all_extracted_data = {}
        
        for pdf_path in pdf_paths:
            if progress_callback:
                progress_callback(f"Processing: {pdf_path.name}")
            
            data = self.process_single_pdf(pdf_path, progress_callback)
            all_extracted_data.update(data)
        
        if not all_extracted_data:
            return False, self.stats
        
        documents = self.create_documents(all_extracted_data)
        self.build_vector_store(documents, progress_callback)
        
        return True, self.stats