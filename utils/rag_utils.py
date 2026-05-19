import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os

class SupportRAG:
    def __init__(self, corpus_path="data/sample_support_tickets.csv"):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.df = pd.read_csv(corpus_path)
        self.df = self.df.fillna('')
        
        # Use 'Issue' as the main content for retrieval
        self.corpus = self.df['Issue'].astype(str).tolist()
        self.embeddings = self.model.encode(self.corpus, show_progress_bar=True)
        
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(self.embeddings).astype('float32'))
        
        print(f"[RAG] Loaded {len(self.df)} support examples into FAISS index.")

    def retrieve(self, query: str, k: int = 3):
        if not query.strip():
            return []
        query_emb = self.model.encode([query])
        distances, indices = self.index.search(query_emb.astype('float32'), k)
        
        results = []
        for idx in indices[0]:
            if idx < len(self.df):
                row = self.df.iloc[idx]
                results.append({
                    "example_issue": row.get('Issue', ''),
                    "example_response": row.get('Response', ''),
                    "example_product_area": row.get('Product Area', row.get('product_area', '')),
                    "example_request_type": row.get('Request Type', row.get('request_type', ''))
                })
        return results
    