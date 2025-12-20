import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma



class HandlerRAG:
    def __init__(self, rag_data: str, rag_model: str):
        self.rag_data = rag_data
        self.rag_model = rag_model
        if not rag_model is None and not rag_model == "":
            if not rag_data is None and not rag_data == "":
                self.vs = self.build_chroma_index(
                    folder=rag_data,
                    persist_dir=rag_model,
                )
            else:
                 self.vs = self.load_chroma_index(rag_model)
        else:
            self.vs = None
            
    def load_document(self, file: str):
        print(f'Loading {file}')
        name, extension = os.path.splitext(file)

        # ---- PDF：每一页就是一个 Document，不再重新切碎 ----
        if extension.lower() == '.pdf':
            loader = PyPDFLoader(file)
            return loader.load()  # 每页一个文档

        # ---- DOCX：Docx2txtLoader 会返回一个超长串，需要“按段落”切 ----
        elif extension.lower() == '.docx':
            loader = Docx2txtLoader(file)
            docs = loader.load()
            return self.split_by_paragraph(docs)

        # ---- TXT：按段落切，不要按字符切 ----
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
            paragraphs = doc.page_content.split("\n\n")  # 按段落切
            for p in paragraphs:
                p = p.strip()
                if p:
                    results.append(Document(
                        page_content=p,
                        metadata=doc.metadata
                    ))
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

    def chunk_data(self, data: List[Document], chunk_size=256, chunk_overlap=150) -> List[Document]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunks = text_splitter.split_documents(data)
        return chunks
    
    def build_chroma_index(
        self,
        folder: str,
        persist_dir: str,
    ):
        # 1. 加载文档（已经按页/段切好）
        docs = self.load_documents_from_folder(folder)
        print(f"Document number: {len(docs)}")

        chunks = docs
        print(f"Chunk number: {len(chunks)}")

        # 3. 创建 embedding 模型
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )

        # 4. 构建向量数据库
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_name="rag_collection",
        )

        print("Chroma index built successfully!")
        return vectorstore

    def load_chroma_index(self, persist_dir: str):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cuda"},  # 或 "cuda"
        )

        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name="rag_collection",
        )
        return vectorstore
    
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
    
    def retrieve_docs(self, query: str, k: int = 3, max_chars: int = 10000) -> str:
        if self.vs is None:
            return None
        print("Find RAG Docs")
        docs = self.vs.similarity_search(query, k=k)
        docs = self.format_docs_for_prompt(docs, max_chars=max_chars)
        return docs