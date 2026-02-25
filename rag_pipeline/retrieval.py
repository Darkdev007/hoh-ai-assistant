
from langchain_pinecone import PineconeRerank
from langchain_community.retrievers import PineconeHybridSearchRetriever
from pinecone_text.sparse import BM25Encoder



reranker = PineconeRerank(
    model="bge-reranker-v2-m3",
    top_n=3
)

encoder = BM25Encoder().default()

def retriever_setting(doc_chunks, embeddings, index):
    corpus = [doc.page_content for doc in doc_chunks]
    print("Fitting on corpus")
    encoder.fit(corpus)

    retriever = PineconeHybridSearchRetriever(
        embeddings=embeddings,
        sparse_encoder=encoder,
        index=index,
        top_k=10,
        alpha=0.6,
        text_key="text"
    )

    return retriever


def retriever_function(query, namespace_id, retriever, embeddings, index):
   
    # Pull sparse encoder from the retriever object
    dense_vec = embeddings.embed_query(query)
    sparse_vec = retriever.sparse_encoder.encode_queries(query)

    # Scale with alpha
    alpha = 0.6
    dense_vec = [v * alpha for v in dense_vec]
    sparse_vec["values"] = [v * (1 - alpha) for v in sparse_vec["values"]]
    
    # Query Pinecone directly With filter
    results = index.query(
        vector=dense_vec,
        sparse_vector=sparse_vec,
        top_k=10,
        include_metadata=True,
        filter={"namespace_id": {"$eq": namespace_id}}
    )

    # Convert to LangChain documents
    from langchain_core.documents import Document
    initial_docs = [
        Document(
            page_content=match["metadata"].get("text", ""),
            metadata=match["metadata"]
        )
        for match in results["matches"]
    ]


    # Cross-Encoder reranking
    final_docs = reranker.compress_documents(initial_docs, query)

    # Deduplicate
    seen = set()
    unique_docs = []
    for doc in final_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique_docs.append(doc)
    return unique_docs



