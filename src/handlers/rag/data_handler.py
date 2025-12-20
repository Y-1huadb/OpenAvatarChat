import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_document(file: str):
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
        return split_by_paragraph(docs)

    # ---- TXT：按段落切，不要按字符切 ----
    elif extension.lower() == '.txt':
        loader = UnstructuredFileLoader(file)
        docs = loader.load()
        return split_by_paragraph(docs)

    else:
        print('Document format is not supported!')
        return None


def split_by_paragraph(docs: List[Document]) -> List[Document]:
    """将文档按段落（空行）切分，不打碎句子"""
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


def load_documents_from_folder(folder: str) -> List[Document]:
    all_docs: List[Document] = []

    for fname in os.listdir(folder):
        path = os.path.join(folder, fname)
        if not os.path.isfile(path):
            continue

        _, ext = os.path.splitext(path)
        if ext.lower() not in [".pdf", ".docx", ".txt"]:
            continue

        docs = load_document(path)
        if docs:
            all_docs.extend(docs)

    return all_docs
