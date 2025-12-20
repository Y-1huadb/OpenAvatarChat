import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# 用于 Rerank
from sentence_transformers import CrossEncoder


class HandlerRAG:
    def __init__(self, rag_data: str, rag_model: str, mode: str = "vector"):
        """
        mode ∈ ["bm25", "vector", "hybrid", "rerank"]
        """
        self.mode = mode
        self.rag_data = rag_data
        self.rag_model = rag_model
        
        self.bm25 = None
        self.cross_encoder = None
        self.retriever = None  # 用于 hybrid

        # 如果定义了向量数据库路径
        if rag_model:
            if rag_data:
                # 构建新索引
                self.vs, docs = self.build_chroma_index(folder=rag_data, persist_dir=rag_model)
            else:
                # 加载已有
                self.vs = self.load_chroma_index(rag_model)
                docs = None
        else:
            self.vs = None
        
        # 构建/加载 BM25
        if rag_data:
            docs = docs or self.load_documents_from_folder(rag_data)
            self.build_bm25_index(docs)

        # 混合检索
        if self.mode == "hybrid":
            self.build_hybrid_retriever()

        # Reranker
        if self.mode == "rerank":
            self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")


    # -----------------------------
    # 文档加载
    # -----------------------------
    def load_document(self, file: str):
        print(f'Loading {file}')
        name, extension = os.path.splitext(file)

        if extension.lower() == '.pdf':
            loader = PyPDFLoader(file)
            return loader.load()

        elif extension.lower() == '.docx':
            loader = Docx2txtLoader(file)
            docs = loader.load()
            return self.split_by_paragraph(docs)

        elif extension.lower() == '.txt':
            loader = UnstructuredFileLoader(file)
            docs = loader.load()
            return self.split_by_paragraph(docs)

        else:
            print('Document format is not supported!')
            return None


    def split_by_paragraph(self, docs: List[Document]) -> List[Document]:
        results = []
        for doc in docs:
            paragraphs = doc.page_content.split("\n\n")
            for p in paragraphs:
                p = p.strip()
                if p:
                    results.append(Document(page_content=p, metadata=doc.metadata))
        return results


    def load_documents_from_folder(self, folder: str) -> List[Document]:
        all_docs: List[Document] = []

        for fname in os.listdir(folder):
            path = os.path.join(folder, fname)
            if not os.path.isfile(path):
                continue

            _, ext = os.path.splitext(path)
            if ext.lower() not in [".pdf", ".docx", ".txt"]:
                continue

            docs = self.load_document(path)
            if docs:
                all_docs.extend(docs)

        return all_docs


    # -----------------------------
    # 构建 BM25
    # -----------------------------
    def build_bm25_index(self, docs: List[Document]):
        print("Building BM25 index...")
        self.bm25 = BM25Retriever.from_documents(docs)
        print("BM25 index built.")


    # -----------------------------
    # 向量检索 Chroma
    # -----------------------------
    def build_chroma_index(self, folder: str, persist_dir: str):
        docs = self.load_documents_from_folder(folder)
        print(f"Document number: {len(docs)}")

        chunks = docs
        print(f"Chunk number: {len(chunks)}")

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_name="rag_collection",
        )

        print("Chroma index built successfully!")
        return vectorstore, chunks


    def load_chroma_index(self, persist_dir: str):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cuda"},
        )

        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name="rag_collection",
        )
        return vectorstore


    # -----------------------------
    # 混合检索
    # -----------------------------
    def build_hybrid_retriever(self):
        print("Building hybrid retriever (BM25 + Vector)...")

        vector_retriever = self.vs.as_retriever(search_kwargs={"k": 4})

        self.retriever = EnsembleRetriever(
            retrievers=[self.bm25, vector_retriever],
            weights=[0.5, 0.5],  # 可根据效果调整
        )

        print("Hybrid retriever built.")


    # -----------------------------
    # Rerank 重排序
    # -----------------------------
    def rerank(self, query, docs):
        pairs = [[query, d.page_content] for d in docs]
        scores = self.cross_encoder.predict(pairs)

        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        reranked_docs = [d for d, _ in ranked]
        return reranked_docs


    # -----------------------------
    # 格式化输出
    # -----------------------------
    def format_docs_for_prompt(self, docs, max_chars: int = 2000) -> str:
        if not docs:
            return ""
        pieces = []
        total = 0
        for i, doc in enumerate(docs):
            content = getattr(doc, "page_content", str(doc))
            chunk = f"[DOC {i+1}]\n{content}\n"
            if total + len(chunk) > max_chars:
                break
            pieces.append(chunk)
            total += len(chunk)
        return "\n\n".join(pieces)


    # -----------------------------
    # 主检索函数（支持 4 种方式）
    # -----------------------------
    def retrieve_docs(self, query: str, k: int = 4, max_chars: int = 6000):

        print(f"Retrieval mode: {self.mode}")

        # 1. 仅 BM25
        if self.mode == "bm25":
            docs = self.bm25.get_relevant_documents(query)

        # 2. 仅向量检索
        elif self.mode == "vector":
            docs = self.vs.similarity_search(query, k=k)

        # 3. 混合
        elif self.mode == "hybrid":
            docs = self.retriever.get_relevant_documents(query)

        # 4. 向量检索 + rerank
        elif self.mode == "rerank":
            raw_docs = self.vs.similarity_search(query, k=10)
            docs = self.rerank(query, raw_docs)[:k]

        else:
            raise ValueError(f"Unknown retrieval mode: {self.mode}")

        return self.format_docs_for_prompt(docs, max_chars=max_chars)
