import json
import uuid
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_user_id():
    return str(uuid.uuid4())

def create_text_id():
    return str(uuid.uuid4())



file_path = "transcript_storage.json"

def get_stored_transcripts(file_path):
    with open(file_path, "r") as f:
        data = json.load(f) 
        return data

# data = get_stored_transcripts(file_path)

# Convert data to langchain documents
def convert_to_document_chunk(data, user_id, text_id, datestamp):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=20,

    )
    docs = [Document(page_content=v, metadata={"datestamp":datestamp,
                                               "user_id" : user_id,
                                               "text_id" : text_id,
                                               "namespace_id" : f"{user_id}_{text_id}_{datestamp}",
                                               }) for k, v in data.items()]
    doc_chunks = splitter.split_documents(docs)
    return doc_chunks




