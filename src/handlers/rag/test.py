from rag_handler_test import HandlerRAG
rag_handler = HandlerRAG(
    "data", "src/handlers/rag/rag_model",  mode="hybrid"
)

result = rag_handler.retrieve_docs("What is support vector")
print(result)