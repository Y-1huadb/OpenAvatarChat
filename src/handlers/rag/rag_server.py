from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def load_chroma_index(persist_dir: str):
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

def format_docs_for_prompt(docs, max_chars: int = 2000) -> str:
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

def retrieve_docs(query: str, k: int = 4):
    vs = load_chroma_index(
        "/home/loring/Documents/DigitialHuman/OpenAvatarChat/src/handlers/rag/rag_model"
    )
    vs._collection.count()
    print(1)
    docs = vs.similarity_search(query, k=k)
    return docs

if __name__ == "__main__":
    query = "What is support vectors"
    result = retrieve_docs(query, 3)
    print(2)
    # print(result[0])
    print(format_docs_for_prompt(result, max_chars=10000))

