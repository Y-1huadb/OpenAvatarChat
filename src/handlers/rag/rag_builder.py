from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from data_handler import load_documents_from_folder


def build_chroma_index(
    folder: str,
    persist_dir: str,
):
    # 1. 加载文档（已经按页/段切好）
    docs = load_documents_from_folder(folder)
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


if __name__ == "__main__":
    build_chroma_index(
        folder="/home/loring/Documents/DigitialHuman/OpenAvatarChat/data",
        persist_dir="/home/loring/Documents/DigitialHuman/OpenAvatarChat/src/handlers/rag/rag_model",
    )
