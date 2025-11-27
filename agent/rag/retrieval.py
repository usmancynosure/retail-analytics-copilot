"""Simple TF-IDF retriever over docs/ with paragraph-level chunking."""
import os
import re
import json
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class Retriever:
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = docs_dir
        self.chunks = [] # list of dicts: {id, source, text}
        self._build_index()


    def _read_file(self, path: str) -> str:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()


    def _chunk_text(self, text: str, source_file: str) -> List[Dict[str, Any]]:
        # split on blank lines
        parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks = []
        for i, p in enumerate(parts):
            # chunk id uses filename base + chunk index
            base = os.path.splitext(os.path.basename(source_file))[0]
            chunk_id = f"{base}::chunk{i}"
            chunks.append({"chunk_id": chunk_id, "source": source_file, "text": p})
        return chunks


    def _build_index(self):
        texts = []
        ids = []
        for fname in os.listdir(self.docs_dir):
            path = os.path.join(self.docs_dir, fname)
            if not os.path.isfile(path):
                continue
            txt = self._read_file(path)
            local_chunks = self._chunk_text(txt, fname)
            for c in local_chunks:
                ids.append(c['chunk_id'])
                texts.append(c['text'])
                self.chunks.append(c)
        self.vectorizer = TfidfVectorizer().fit(texts)
        self.doc_vectors = self.vectorizer.transform(texts)
        self.ids = ids


    def retrieve(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        qv = self.vectorizer.transform([query])
        sims = (self.doc_vectors @ qv.T).toarray().ravel()
        idx = np.argsort(-sims)[:k]
        results = []
        for i in idx:
            results.append({
                "chunk_id": self.ids[i],
                "score": float(sims[i]),
                "text": self.chunks[i]['text'],
                "source": self.chunks[i]['source']
            })
        return results