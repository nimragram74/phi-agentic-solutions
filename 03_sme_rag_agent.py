"""
STEP 3: SME Knowledge Agent (RAG + Phi)
========================================
Build a "Virtual SME" that:
  1. Ingests your domain documents (PDFs, Word docs, markdown)
  2. Stores them in a vector store (in-memory or Azure AI Search)
  3. Phi retrieves + synthesizes answers grounded in YOUR content

Pattern:
  [SME Docs] → Chunk → Embed → VectorStore
  User Query → Embed → Search VectorStore → Top-K Context → Phi Answer

Use Cases:
  - IT Architecture SME bot
  - HR Policy assistant
  - Technical documentation Q&A
  - Compliance advisory agent

Run: python 03_sme_rag_agent.py
"""

import os
import json
import hashlib
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv(".env")


# ──────────────────────────────────────────────
# DOCUMENT INGESTION
# ──────────────────────────────────────────────
class DocumentIngester:
    """Ingest and chunk documents for the SME knowledge base."""

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
        return chunks

    @staticmethod
    def load_markdown_file(filepath: str) -> str:
        """Load a markdown file as text."""
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    @staticmethod
    def load_text_file(filepath: str) -> str:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()


# ──────────────────────────────────────────────
# SIMPLE IN-MEMORY VECTOR STORE
# (replace with Azure AI Search for production)
# ──────────────────────────────────────────────
class InMemoryVectorStore:
    """
    Lightweight vector store using sentence embeddings.
    For production: use Azure AI Search or FAISS.
    """

    def __init__(self):
        self.documents: List[Dict] = []
        self._embedder = None

    def _get_embedder(self):
        """Lazy-load embedding model."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
                print("Loaded local embedding model: all-MiniLM-L6-v2")
            except ImportError:
                print("WARNING: sentence-transformers not installed.")
                print("Install with: pip install sentence-transformers")
                self._embedder = "keyword"  # fallback to keyword search
        return self._embedder

    def add_documents(self, texts: List[str], metadata: Dict = None):
        """Add text chunks to the vector store."""
        embedder = self._get_embedder()

        for i, text in enumerate(texts):
            doc_id = hashlib.md5(text.encode()).hexdigest()[:8]

            if embedder == "keyword":
                # Keyword-based fallback
                embedding = None
            else:
                embedding = embedder.encode(text).tolist()

            self.documents.append({
                "id": doc_id,
                "text": text,
                "embedding": embedding,
                "metadata": metadata or {}
            })

        print(f"Added {len(texts)} chunks to knowledge base. Total: {len(self.documents)}")

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Find most relevant documents for a query."""
        if not self.documents:
            return []

        embedder = self._get_embedder()

        if embedder == "keyword":
            # Simple keyword matching fallback
            query_words = set(query.lower().split())
            scored = []
            for doc in self.documents:
                doc_words = set(doc["text"].lower().split())
                score = len(query_words & doc_words) / max(len(query_words), 1)
                scored.append((score, doc))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [doc for _, doc in scored[:top_k]]
        else:
            import numpy as np
            query_emb = embedder.encode(query)

            scores = []
            for doc in self.documents:
                doc_emb = np.array(doc["embedding"])
                # Cosine similarity
                similarity = np.dot(query_emb, doc_emb) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(doc_emb) + 1e-9
                )
                scores.append((float(similarity), doc))

            scores.sort(key=lambda x: x[0], reverse=True)
            return [doc for _, doc in scores[:top_k]]


# ──────────────────────────────────────────────
# SME KNOWLEDGE AGENT
# ──────────────────────────────────────────────
class SMEAgent:
    """
    Virtual SME powered by Phi + your domain documents.

    Usage:
        agent = SMEAgent(domain="Cloud Architecture SME")
        agent.ingest_file("architecture_guidelines.md")
        agent.ingest_text("Best practice: Always use managed identities...")
        answer = agent.ask("What is the recommended authentication pattern?")
    """

    def __init__(self, domain: str = "General SME"):
        self.domain = domain
        self.vector_store = InMemoryVectorStore()
        self.ingester = DocumentIngester()
        print(f"SME Agent initialized for domain: {domain}")

    def ingest_file(self, filepath: str, source_label: str = None):
        """Ingest a document file into the knowledge base."""
        if filepath.endswith(".md") or filepath.endswith(".txt"):
            text = self.ingester.load_text_file(filepath)
        else:
            raise ValueError(f"Unsupported file type. Use .md or .txt")

        chunks = self.ingester.chunk_text(text)
        self.vector_store.add_documents(
            chunks,
            metadata={"source": source_label or filepath, "domain": self.domain}
        )

    def ingest_text(self, text: str, source_label: str = "manual"):
        """Ingest raw text directly."""
        chunks = self.ingester.chunk_text(text)
        self.vector_store.add_documents(
            chunks,
            metadata={"source": source_label, "domain": self.domain}
        )

    def ask(self, question: str, top_k: int = 3) -> str:
        """
        Ask the SME agent a question.
        Retrieves relevant context then uses Phi to synthesize an answer.
        """
        # Step 1: Retrieve relevant context
        relevant_docs = self.vector_store.search(question, top_k=top_k)

        if relevant_docs:
            context = "\n\n---\n\n".join([
                f"[Source: {d['metadata'].get('source', 'knowledge base')}]\n{d['text']}"
                for d in relevant_docs
            ])
        else:
            context = "No specific documents found. Answering from general knowledge."

        # Step 2: Build RAG prompt
        rag_prompt = f"""You are a {self.domain}. Answer the question based on the provided context.
If the context doesn't contain enough information, say so clearly.

CONTEXT:
{context}

QUESTION: {question}

ANSWER (be specific, cite sources when possible):"""

        # Step 3: Call Phi
        answer = self._call_phi(rag_prompt)
        return answer

    def _call_phi(self, prompt: str) -> str:
        """Call Phi via GitHub Models / Azure AI Foundry."""
        from openai import OpenAI

        client = OpenAI(
            base_url=os.environ["AZURE_AI_ENDPOINT"],
            api_key=os.environ["AZURE_AI_KEY"],
        )

        response = client.chat.completions.create(
            model=os.environ.get("PHI_MODEL_NAME", "Phi-4-mini-instruct"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.3,  # Lower = more factual
        )
        return response.choices[0].message.content


# ──────────────────────────────────────────────
# DEMO: Build a Cloud Architecture SME
# ──────────────────────────────────────────────
if __name__ == "__main__":
    # Initialize SME Agent
    sme = SMEAgent(domain="Azure Cloud Architecture SME")

    # Ingest your existing workspace documents
    workspace = r"c:\Users\RAGHUNIM\OneDrive - Wipro\Antropic FDE COE"

    # Ingest available markdown files as SME knowledge
    import os as _os
    for fname in ["Claude_FDE_CoE_Optimized_Leadership-v2.md",
                  "Microsoft_FDE_Job_Description_Wipro.md"]:
        fpath = _os.path.join(workspace, fname)
        if _os.path.exists(fpath):
            sme.ingest_file(fpath, source_label=fname)
            print(f"Ingested: {fname}")

    # Add custom SME knowledge programmatically
    sme.ingest_text("""
    Azure Well-Architected Framework (WAF) has 5 pillars:
    1. Reliability — Design for failure, use availability zones
    2. Security — Zero trust, managed identities, private endpoints
    3. Cost Optimization — Right-size resources, use reserved instances
    4. Operational Excellence — Infrastructure as code, monitoring, alerting
    5. Performance Efficiency — Auto-scaling, caching, CDN

    For AI workloads on Azure:
    - Use Azure AI Foundry for model deployment and management
    - Phi-4-mini is recommended for cost-effective inference
    - Use Azure AI Search for RAG (Retrieval Augmented Generation)
    - Monitor with Azure Monitor + Application Insights
    """, source_label="Azure WAF Knowledge Base")

    # Ask questions
    questions = [
        "What are the key pillars of Azure Well-Architected Framework?",
        "What is the recommended approach for AI model deployment on Azure?",
        "What skills are required for a Microsoft FDE role at Wipro?",
    ]

    print("\n" + "="*60)
    print(f"SME AGENT: {sme.domain}")
    print("="*60)

    for q in questions[:1]:  # Demo with first question
        print(f"\nQ: {q}")
        print("-" * 40)
        answer = sme.ask(q)
        print(f"A: {answer}")
