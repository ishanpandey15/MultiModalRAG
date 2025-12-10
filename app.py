"""Streamlit UI for the PDF RAG System."""

import streamlit as st
from pathlib import Path
import os
import time

from config import Config, config
from pdf_processor import PDFProcessor
from rag_pipeline import RAGPipeline
from formula_extractor import FormulaExtractor


# Page configuration
st.set_page_config(
    page_title="PDF RAG System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .status-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    .info-box {
        background-color: #cce5ff;
        border: 1px solid #b8daff;
        color: #004085;
    }
    .answer-box {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #fff3cd;
        padding: 0.5rem 1rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = None
    if 'is_initialized' not in st.session_state:
        st.session_state.is_initialized = False
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []


def check_configuration() -> tuple[bool, str]:
    """Check if configuration is valid."""
    return config.validate()


def render_sidebar():
    """Render the sidebar with system information and controls."""
    with st.sidebar:
        st.header("🔧 System Controls")
        
        # Configuration status
        st.subheader("Configuration")
        is_valid, message = check_configuration()
        
        if is_valid:
            st.success("✅ API Key configured")
        else:
            st.error(f"❌ {message}")
        
        # Formula extractor status
        extractor = FormulaExtractor.get_available_extractor()
        if extractor:
            st.success(f"✅ Formula extraction: {extractor}")
        else:
            st.warning("⚠️ No formula extractor installed")
        
        # Database status
        st.subheader("Database Status")
        if config.db_path.exists():
            st.success("✅ Vector database exists")
        else:
            st.warning("⚠️ No database found")
        
        # PDF files
        st.subheader("PDF Files")
        pdf_files = list(config.PDF_FOLDER.glob("*.pdf"))
        if pdf_files:
            st.info(f"📁 {len(pdf_files)} PDF(s) in folder")
            with st.expander("View files"):
                for pdf in pdf_files:
                    st.text(f"• {pdf.name}")
        else:
            st.warning("⚠️ No PDFs found in 'pdfs' folder")
        
        # Model info
        st.subheader("Models")
        st.text(f"LLM: {config.GROQ_MODEL}")
        st.text(f"Embeddings: {config.EMBEDDING_MODEL.split('/')[-1]}")
        
        return is_valid


def render_processing_tab():
    """Render the PDF processing tab."""
    st.header("📄 Process PDFs")
    
    st.markdown("""
    Upload your PDF files to the `pdfs` folder and click the button below to process them.
    This will:
    1. Extract text from all pages
    2. Extract and save images
    3. Detect formulas (if extractor is available)
    4. Create a searchable vector database
    """)
    
    pdf_files = list(config.PDF_FOLDER.glob("*.pdf"))
    
    if not pdf_files:
        st.warning("No PDF files found in the 'pdfs' folder. Please add some PDFs first.")
        st.info(f"📁 PDF folder location: `{config.PDF_FOLDER}`")
        return
    
    st.info(f"Found {len(pdf_files)} PDF file(s) ready for processing")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        process_button = st.button("🚀 Process PDFs", type="primary", use_container_width=True)
    
    if process_button:
        processor = PDFProcessor(config)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(message: str):
            status_text.text(message)
        
        with st.spinner("Processing PDFs..."):
            success, stats = processor.process_all_pdfs(progress_callback=update_progress)
        
        progress_bar.progress(100)
        
        if success:
            st.session_state.processing_complete = True
            st.success("✅ Processing complete!")
            
            # Display stats
            col1, col2, col3 = st.columns(3)
            col1.metric("Pages Processed", stats.total_pages)
            col2.metric("Images Extracted", stats.total_images)
            col3.metric("Formulas Detected", stats.total_formulas)
            
            if stats.processed_files:
                with st.expander("Processed Files"):
                    for f in stats.processed_files:
                        st.text(f"✓ {f}")
        else:
            st.error("❌ Processing failed. Check if PDFs are valid.")


def render_query_tab():
    """Render the query tab."""
    st.header("💬 Ask Questions")
    
    # Check if database exists
    if not config.db_path.exists():
        st.warning("⚠️ No vector database found. Please process PDFs first.")
        return
    
    # Initialize RAG pipeline if needed
    if not st.session_state.is_initialized:
        with st.spinner("Initializing RAG system..."):
            rag = RAGPipeline(config)
            success, message = rag.initialize()
            
            if success:
                st.session_state.rag_pipeline = rag
                st.session_state.is_initialized = True
                st.success("✅ RAG system ready!")
            else:
                st.error(f"❌ {message}")
                return
    
    # Query input
    st.markdown("---")
    
    # Use a form for the question input
    with st.form(key="query_form", clear_on_submit=True):
        question = st.text_area(
            "Enter your question:",
            placeholder="What is the main topic discussed in the documents?",
            height=100
        )
        
        col1, col2, col3 = st.columns([1, 1, 4])
        with col1:
            submit_button = st.form_submit_button("🔍 Search", type="primary")
        with col2:
            clear_history = st.form_submit_button("🗑️ Clear History")
    
    if clear_history:
        st.session_state.chat_history = []
        st.rerun()
    
    if submit_button and question.strip():
        rag = st.session_state.rag_pipeline
        
        with st.spinner("Searching and generating answer..."):
            start_time = time.time()
            result = rag.query(question)
            elapsed_time = time.time() - start_time
        
        # Add to chat history
        st.session_state.chat_history.append({
            'question': question,
            'answer': result.answer,
            'sources': rag.get_source_info(result.source_documents),
            'images': result.relevant_images,
            'time': elapsed_time
        })
    
    # Display chat history (most recent first)
    if st.session_state.chat_history:
        st.markdown("---")
        st.subheader("📜 Conversation History")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.container():
                # Question
                st.markdown(f"**🙋 Question:**")
                st.info(chat['question'])
                
                # Answer
                st.markdown(f"**🤖 Answer:** *(generated in {chat['time']:.2f}s)*")
                st.markdown(f"""
                <div class="answer-box">
                {chat['answer']}
                </div>
                """, unsafe_allow_html=True)
                
                # Sources
                if chat['sources']:
                    with st.expander("📚 View Sources"):
                        for source in chat['sources']:
                            st.markdown(f"""
                            <div class="source-box">
                            📄 <strong>{source['file_name']}</strong> - Page {source['page']}
                            {'🖼️ Has images' if source['has_images'] else ''}
                            </div>
                            """, unsafe_allow_html=True)
                
                # Images
                if chat['images']:
                    with st.expander(f"🖼️ View Related Images ({len(chat['images'])})"):
                        cols = st.columns(min(3, len(chat['images'])))
                        for idx, img_path in enumerate(chat['images']):
                            with cols[idx % 3]:
                                try:
                                    st.image(img_path, caption=Path(img_path).name)
                                except Exception as e:
                                    st.error(f"Error loading image: {e}")
                
                st.markdown("---")


def render_images_tab():
    """Render the images browser tab."""
    st.header("🖼️ Image Browser")
    
    image_folder = config.IMAGE_FOLDER
    
    if not image_folder.exists() or not any(image_folder.iterdir()):
        st.info("No images extracted yet. Process PDFs first.")
        return
    
    # Get all PDF folders
    pdf_folders = [f for f in image_folder.iterdir() if f.is_dir()]
    
    if not pdf_folders:
        st.info("No images found.")
        return
    
    # Select PDF
    selected_pdf = st.selectbox(
        "Select PDF:",
        options=pdf_folders,
        format_func=lambda x: x.name
    )
    
    if selected_pdf:
        images = list(selected_pdf.glob("*.*"))
        images = [img for img in images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.gif', '.bmp']]
        
        if images:
            st.info(f"Found {len(images)} image(s)")
            
            # Display images in a grid
            cols = st.columns(3)
            for idx, img_path in enumerate(images):
                with cols[idx % 3]:
                    try:
                        st.image(str(img_path), caption=img_path.name, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error: {img_path.name}")
        else:
            st.info("No images in this folder.")


def main():
    """Main application function."""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">📚 PDF RAG System</h1>', unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "Extract knowledge from PDFs with AI-powered question answering"
        "</p>",
        unsafe_allow_html=True
    )
    
    # Check configuration in sidebar
    config_valid = render_sidebar()
    
    if not config_valid:
        st.error("⚠️ Please configure your GROQ_API_KEY in the .env file")
        st.code("""
# Create a .env file with:
GROQ_API_KEY=your_api_key_here
        """)
        return
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📄 Process PDFs", "💬 Ask Questions", "🖼️ Browse Images"])
    
    with tab1:
        render_processing_tab()
    
    with tab2:
        render_query_tab()
    
    with tab3:
        render_images_tab()


if __name__ == "__main__":
    main()