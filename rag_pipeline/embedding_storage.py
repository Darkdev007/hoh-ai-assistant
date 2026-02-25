from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import os

load_dotenv()
os.environ.get("PINECONE_API_KEY")
os.environ.get("OPENAI_API_KEY")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1024)
pc = Pinecone()

# Only create index if it doesn't exist
if "stt" not in pc.list_indexes().names():
    pc.create_index(
        name="stt",
        dimension=1024,
        metric="dotproduct",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print("Creating Pincecone index")
else:
    print("Pinecone index already exists — skipping creation")

index = pc.Index("stt")
print(f"Connected to index: {index.describe_index_stats()}")


def store_embeddings(doc_chunks):
    # Store chunks
    print("Storing embeddings in Pinecone...")
    vector_store = PineconeVectorStore(embedding=embeddings, index=index)
    document_ids = vector_store.add_documents(documents=doc_chunks)
    print(f"Successfully stored {len(document_ids)} chunks in Pinecone")
    print(f"Document IDs: {document_ids[:3]}...")


