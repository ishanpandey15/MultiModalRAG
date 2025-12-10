"""Formula extraction module using pix2tex or pix2text."""

import os
import io
import tempfile
from typing import Optional
from PIL import Image

# Try importing formula extractors
FORMULA_EXTRACTOR_TYPE: Optional[str] = None

try:
    from pix2tex.cli import LatexOCR
    FORMULA_EXTRACTOR_TYPE = 'pix2tex'
except ImportError:
    try:
        from pix2text import Pix2Text
        FORMULA_EXTRACTOR_TYPE = 'pix2text'
    except ImportError:
        FORMULA_EXTRACTOR_TYPE = None


class FormulaExtractor:
    """Formula extractor - works with pix2tex or pix2text."""
    
    def __init__(self, min_image_size: int = 30, enable: bool = True):
        self.enabled = False
        self.extractor_type = FORMULA_EXTRACTOR_TYPE
        self.min_image_size = min_image_size
        self.model = None
        self.status_message = ""
        
        if not FORMULA_EXTRACTOR_TYPE or not enable:
            self.status_message = "Formula extraction disabled or no extractor installed"
            return
        
        self._initialize_extractor()
    
    def _initialize_extractor(self):
        """Initialize the formula extraction model."""
        try:
            if self.extractor_type == 'pix2tex':
                from pix2tex.cli import LatexOCR
                self.model = LatexOCR()
                self.enabled = True
                self.status_message = "Pix2tex (LaTeX-OCR) ready"
                
            elif self.extractor_type == 'pix2text':
                from pix2text import Pix2Text
                self.model = Pix2Text()
                self.enabled = True
                self.status_message = "Pix2text ready"
                
        except Exception as e:
            self.status_message = f"Could not load formula extractor: {e}"
    
    def extract_formula(self, img_bytes: bytes) -> str:
        """Extract LaTeX from image bytes."""
        if not self.enabled:
            return ""
        
        try:
            img = Image.open(io.BytesIO(img_bytes))
            
            # Check image size
            if img.width < self.min_image_size or img.height < self.min_image_size:
                return ""
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            latex = self._extract_by_type(img)
            
            # Validate if it's actually a formula
            if latex and self._is_valid_formula(latex):
                return latex
                    
        except Exception:
            pass
        
        return ""
    
    def _extract_by_type(self, img: Image.Image) -> str:
        """Extract formula based on extractor type."""
        if self.extractor_type == 'pix2tex':
            return self.model(img)
            
        elif self.extractor_type == 'pix2text':
            return self._extract_with_pix2text(img)
        
        return ""
    
    def _extract_with_pix2text(self, img: Image.Image) -> str:
        """Extract formula using pix2text (requires temp file)."""
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                img.save(tmp.name)
                temp_path = tmp.name
            
            result = self.model.recognize(temp_path, file_type='formula')
            
            if result and isinstance(result, dict) and 'text' in result:
                return result['text'].strip()
                
        except Exception:
            pass
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
        
        return ""
    
    @staticmethod
    def _is_valid_formula(latex: str) -> bool:
        """Check if the extracted text looks like a formula."""
        formula_tokens = ["\\", "=", "frac", "sum", "int", "_", "^", "+", "-", "*"]
        return isinstance(latex, str) and any(tok in latex for tok in formula_tokens)
    
    @property
    def is_available(self) -> bool:
        """Check if formula extraction is available."""
        return self.enabled
    
    @classmethod
    def get_available_extractor(cls) -> Optional[str]:
        """Get the name of available extractor."""
        return FORMULA_EXTRACTOR_TYPE
    
    