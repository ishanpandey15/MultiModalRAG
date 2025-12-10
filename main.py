"""Command-line interface for the PDF RAG System."""

import sys
from config import config
from pdf_processor import PDFProcessor
from rag_pipeline import RAGPipeline
from image_viewer import view_images_matplotlib
from formula_extractor import FormulaExtractor


def print_header():
    """Print application header."""
    print("\n" + "=" * 60)
    print("   📚 PDF + IMAGE + FORMULA RAG SYSTEM")
    print("=" * 60)
    
    extractor = FormulaExtractor.get_available_extractor()
    if extractor:
        print(f"   Formula extraction: {extractor.upper()} ✓")
    else:
        print("   Formula extraction: DISABLED")
    print()


def process_mode():
    """Run PDF processing mode."""
    print("\n" + "=" * 60)
    print("  PDF PROCESSING MODE")
    print("=" * 60 + "\n")
    
    processor = PDFProcessor(config)
    pdf_files = processor.get_pdf_files()
    
    if not pdf_files:
        print(f"❌ No PDF files found in: {config.PDF_FOLDER}")
        return False
    
    print(f"✓ Found {len(pdf_files)} PDF(s) to process.\n")
    
    def print_progress(message: str):
        print(f"  {message}")
    
    success, stats = processor.process_all_pdfs(progress_callback=print_progress)
    
    if success:
        print("\n" + "-" * 60)
        print("📊 Extraction Summary:")
        print(f"  • Total pages processed: {stats.total_pages}")
        print(f"  • Total images extracted: {stats.total_images}")
        print(f"  • Total formulas detected: {stats.total_formulas}")
        print("\n" + "=" * 60)
        print(f"✅ PROCESSING COMPLETE!")
        print(f"   Database saved to: {config.db_path}")
        print("=" * 60 + "\n")
    
    return success


def query_mode():
    """Run interactive query mode."""
    print("\n" + "=" * 60)
    print("  QUERY MODE")
    print("=" * 60 + "\n")
    
    rag = RAGPipeline(config)
    success, message = rag.initialize()
    
    if not success:
        print(f"❌ {message}")
        return
    
    print("✅ RAG system ready. Type 'quit' or 'exit' to end.\n")
    
    while True:
        try:
            question = input("Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!\n")
                break
            
            if not question:
                continue
            
            print("\n🔍 Searching...")
            result = rag.query(question)
            
            # Display answer
            print("\n" + "=" * 80)
            print("ANSWER:")
            print("=" * 80)
            print(result.answer)
            
            # Display sources
            sources = rag.get_source_info(result.source_documents)
            if sources:
                print("\n" + "-" * 80)
                print("📚 Sources:")
                for src in sources:
                    print(f"  • {src['file_name']}, Page {src['page']}")
            
            # Handle images
            if result.relevant_images:
                print("\n" + "-" * 80)
                print(f"📎 {len(result.relevant_images)} relevant image(s) found")
                response = input("📸 Open images? (y/n): ").strip().lower()
                if response == 'y':
                    view_images_matplotlib(result.relevant_images)
            
            print("\n" + "=" * 80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!\n")
            break


def main():
    """Main entry point."""
    print_header()
    
    # Validate configuration
    is_valid, message = config.validate()
    if not is_valid:
        print(f"❌ {message}")
        sys.exit(1)
    
    # Determine mode
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "process"
    
    if mode == "process":
        if process_mode():
            response = input("\n🚀 Start querying? (y/n): ").strip().lower()
            if response == 'y':
                query_mode()
    elif mode == "query":
        query_mode()
    else:
        print(f"❌ Unknown mode: {mode}. Use 'process' or 'query'.")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)