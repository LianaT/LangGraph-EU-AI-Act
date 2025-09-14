import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from chromadb import PersistentClient, EmbeddingFunction, Embeddings
from sentence_transformers import SentenceTransformer
from typing import List

# Load environment variables
load_dotenv()

# Get environment variables
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fixed embedding model for vector store
DB_PATH = os.getenv('DB_PATH')
PDF_PATH = os.getenv('PDF_PATH')

class PDFContent:
    def __init__(self, page_num: str, content: str, type: str = "pdf_page"):
        self.page_num = page_num
        self.content = content
        self.type = type
        self.id = f"page_{page_num}"

class CustomEmbeddingClass(EmbeddingFunction):
    def __init__(self, model_name):
        import torch
        # Force CPU usage to avoid MPS memory issues
        self.device = 'cpu'
        self.embedding_model = SentenceTransformer(model_name, device=self.device)
    
    def __call__(self, input_texts: List[str]) -> Embeddings:
        # Process in smaller batches to manage memory
        batch_size = 4
        embeddings = []
        
        for i in range(0, len(input_texts), batch_size):
            batch = input_texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(batch, convert_to_tensor=False)
            embeddings.extend(batch_embeddings.tolist())
            
            # Force garbage collection after each batch
            import gc
            gc.collect()
            
        return embeddings

class PDFVectorStore:
    def __init__(self):
        import torch
        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        db = PersistentClient(path=DB_PATH)
        custom_embedding_function = CustomEmbeddingClass(EMBEDDING_MODEL)
        self.pdf_collection = db.get_or_create_collection(
            name='euaiactpdf',
            embedding_function=custom_embedding_function
        )
        
        if self.pdf_collection.count() == 0:
            self._load_pdf_collection(PDF_PATH)

    def _load_pdf_collection(self, pdf_path: str):
        # Read the PDF
        pdf_reader = PdfReader(pdf_path)
        pdf_contents = []
        
        # Process each page
        for i, page in enumerate(pdf_reader.pages):
            text = page.extract_text()
            # Clean up memory as we go
            page.extract_text = None
            pdf_contents.append(PDFContent(str(i + 1), text))
        
        # Process in batches to manage memory
        batch_size = 4
        for i in range(0, len(pdf_contents), batch_size):
            batch = pdf_contents[i:i + batch_size]
            
            self.pdf_collection.add(
                documents=[content.content for content in batch],
                ids=[content.id for content in batch],
                metadatas=[{
                    "page_num": content.page_num,
                    "type": content.type
                } for content in batch]
            )
            
            # Force garbage collection after each batch
            import gc
            gc.collect()

    def query_pdf(self, query: str):
        # Clear any cached memory before querying
        import gc
        gc.collect()
        
        return self.pdf_collection.query(
            query_texts=[query],
            n_results=5
        )