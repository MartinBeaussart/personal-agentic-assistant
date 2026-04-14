import re
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple

from pypdf import PdfReader
from pydantic import BaseModel, validator

# Configure logging
logger = logging.getLogger(__name__)

class FileLoadConfig(BaseModel):
    """Configuration for file loading operations."""
    min_chunk_size: int = 1000
    max_chunk_size: int = 10000
    summary_chunk_count: int = 3
    supported_extensions: Dict[str, List[str]] = {
        "pdf": [".pdf"],
        "text": [".txt", ".md"],
        "code": [".py"]
    }
    
    @validator("min_chunk_size", "max_chunk_size", "summary_chunk_count")
    def validate_positive_int(cls, v):
        if v <= 0:
            raise ValueError("Values must be positive integers")
        return v

class FileLoadError(Exception):
    """Custom exception for file loading errors."""
    pass

class DocumentProcessor:
    """Advanced document processor with caching and validation."""
    
    def __init__(self, config: Optional[FileLoadConfig] = None):
        self.config = config or FileLoadConfig()
        self.logger = logging.getLogger(__name__)
    
    def load_pdf(self, path: str) -> List[Dict[str, Any]]:
        """
        Load and process a PDF file into text chunks.
        
        Args:
            path (str): Path to the PDF file
            
        Returns:
            List[Dict[str, Any]]: List of text chunks with their indices
            
        Raises:
            FileLoadError: If PDF processing fails
        """
        try:
            reader = PdfReader(path)
            chunks = []
            i = 0
            
            for page in reader.pages:
                raw_text = page.extract_text()
                if not raw_text:
                    continue
                
                cleaned = self._clean_pdf_text(raw_text)
                paragraphs = self._split_by_paragraph(cleaned)
                
                for j, paragraph in enumerate(paragraphs):
                    chunks.append({
                        "content": paragraph,
                        "paragraph_index": j + i
                    })
                
                i += len(paragraphs)
            
            chunks = self._merge_small_paragraphs(chunks)
            return chunks
            
        except Exception as e:
            self.logger.error(f"Error processing PDF {path}: {str(e)}")
            raise FileLoadError(f"Failed to process PDF: {str(e)}") from e
    
    def load_text(self, path: str) -> List[Dict[str, Any]]:
        """
        Load and process a text file into text chunks.
        
        Args:
            path (str): Path to the text file
            
        Returns:
            List[Dict[str, Any]]: List of text chunks with their indices
            
        Raises:
            FileLoadError: If text processing fails
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            
            if not text:
                return []
            
            paragraphs = self._split_by_paragraph(text)
            
            chunks = []
            for j, paragraph in enumerate(paragraphs):
                chunks.append({
                    "content": paragraph,
                    "paragraph_index": j
                })
            
            chunks = self._merge_small_paragraphs(chunks)
            return chunks
            
        except Exception as e:
            self.logger.error(f"Error processing text file {path}: {str(e)}")
            raise FileLoadError(f"Failed to process text file: {str(e)}") from e
    
    def _clean_pdf_text(self, text: str) -> str:
        """
        Clean PDF text by normalizing line breaks and paragraph spacing.
        
        Args:
            text (str): Raw PDF text
            
        Returns:
            str: Cleaned text
        """
        # remove excessive line breaks inside paragraphs
        text = re.sub(r'\n(?=\S)', ' ', text)   # join broken lines
        text = re.sub(r'\n\s*\n', '\n\n', text) # normalize paragraph breaks
        return text
    
    def _split_by_paragraph(self, text: str) -> List[str]:
        """
        Split text into paragraphs.
        
        Args:
            text (str): Text to split
            
        Returns:
            List[str]: List of paragraphs
        """
        text = self._clean_pdf_text(text)
        paragraphs = [
            p.strip()
            for p in text.split("\n\n")
            if p.strip()
        ]
        return paragraphs
    
    def _merge_small_paragraphs(self, chunks: List[Dict[str, Any]], min_chars: int = 1000) -> List[Dict[str, Any]]:
        """
        Merge small text chunks to meet minimum character requirements.

        Args:
            chunks (List[Dict[str, Any]]): List of text chunks
            min_chars (int): Minimum characters per chunk

        Returns:
            List[Dict[str, Any]]: Merged chunks
        """
        if not chunks:
            return []

        result = []
        buffer_content = ""
        buffer_start_index = 0

        for chunk in chunks:
            content = chunk['content']
            index = chunk['paragraph_index']

            if not buffer_content:
                buffer_content = content
                buffer_start_index = index
            elif len(buffer_content) + len(content) < min_chars:
                buffer_content += " " + content
            else:
                result.append({'content': buffer_content, 'paragraph_index': buffer_start_index})
                buffer_content = content
                buffer_start_index = index

        if buffer_content:
            result.append({'content': buffer_content, 'paragraph_index': buffer_start_index})

        return result
    
    def _create_embedding(self, chunks: List[Dict[str, Any]], embedding_model) -> List[Dict[str, Any]]:
        """
        Create embeddings for text chunks.
        
        Args:
            chunks (List[Dict[str, Any]]): List of text chunks
            embedding_model: Embedding model to use
            
        Returns:
            List[Dict[str, Any]]: Chunks with embeddings
        """
        try:
            contents = [chunk['content'] for chunk in chunks]
            embeddings = embedding_model.embed_documents(contents)
            
            # put embeddings in chunks
            for i in range(len(embeddings)):
                chunks[i]['embedding'] = embeddings[i]
            
            return chunks
        except Exception as e:
            self.logger.error(f"Error creating embeddings: {str(e)}")
            raise FileLoadError(f"Failed to create embeddings: {str(e)}") from e
    
    def _create_summary(self, chunks: List[Dict[str, Any]], k: int = 3) -> str:
        """
        Create a summary from the top k chunks.
        
        Args:
            chunks (List[Dict[str, Any]]): List of text chunks
            k (int): Number of top chunks to include in summary
            
        Returns:
            str: Summary text
        """
        # get the first k paragraphs
        top_chunks = [chunk['content'] for chunk in chunks[:k]]
        return "\n".join(top_chunks)
    
    def get_valid_file_extension(self, file_path: str) -> Optional[str]:
        """
        Get the valid file extension for a given file path.
        
        Args:
            file_path (str): Path to the file
            
        Returns:
            Optional[str]: Valid file extension or None if invalid
        """
        suffix = Path(file_path).suffix.lower()
        
        available_extensions = sum([available_extensions for available_extensions in self.config.supported_extensions.values()], [])
        if suffix not in available_extensions:
            return None
        else:
            return suffix
    
    def load_document(
        self, 
        file_path: str, 
        embedding_model, 
        need_embedding: bool = True, 
        need_summary: bool = True
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str], Optional[str]]:
        """
        Load and process a document file.
        
        Args:
            file_path (str): Path to the document file
            embedding_model: Embedding model for creating embeddings
            need_embedding (bool): Whether to create embeddings
            need_summary (bool): Whether to create a summary
            
        Returns:
            Tuple[Optional[List[Dict[str, Any]]], Optional[str], Optional[str]]: 
            (chunks, file_extension, summary)
        """
        try:
            suffix = self.get_valid_file_extension(file_path)
            
            if suffix is None:
                return None, None, None
            
            # Get the file type based on extension
            file_type = None
            for file_type_key, file_type_available_extensions in self.config.supported_extensions.items():
                if suffix in file_type_available_extensions:
                    file_type = file_type_key
                    break
            
            if file_type is None:
                return None, None, None
            
            # Process file based on type
            if file_type == "pdf":
                chunks = self.load_pdf(file_path)
            elif file_type in ["text", "code"]:
                chunks = self.load_text(file_path)
            else:
                raise FileLoadError(f"Unsupported file type: {file_type}")
            
            if chunks is None:
                return None, None, None     
            
            # Create summary
            if need_summary:
                summary = self._create_summary(chunks, self.config.summary_chunk_count)
            else:
                summary = None
            
            # Do the embedding
            if need_embedding:
                chunks = self._create_embedding(chunks, embedding_model)
            
            return chunks, suffix, summary
            
        except Exception as e:
            self.logger.error(f"Error loading document {file_path}: {str(e)}")
            raise FileLoadError(f"Failed to load document: {str(e)}") from e
