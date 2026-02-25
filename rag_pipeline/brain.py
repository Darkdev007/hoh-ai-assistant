from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from rag_pipeline.retrieval import retriever_function
from rag_pipeline.embedding_storage import embeddings, index
from pymongo import MongoClient
from datetime import datetime
import uuid
import os

load_dotenv()

def get_mongo_client():
    uri = os.environ.get("MONGODB_URI")
    client = MongoClient(uri)
    try:
        client.admin.command("ping")
        print("Connected to MongoDB successfully")
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")
    return client

mongo_client = get_mongo_client()
db = mongo_client["hohdb"]
conversations_collection = db["conversations"]

os.environ.get("OPENAI_API_KEY")


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)


conversation_history = {}  # {session_namespace_id: [messages]}

generated_prompt = """You are an assistant to aid people hard of hearing/deaf. Use the following pieces of retrieved context to answer the question.

CONVERSATION HISTORY:
{history_text}

CONTEXT FROM PATIENT RECORDS:
{context}

QUESTION:
{question}

First internally identify what specific information is being asked, then answer directly from the context 

CONSTRAINTS:
1. If the answer is clearly not in the context, explicitly say it was not mentioned. 
   For example: "No, there was no mention of X in this transcript. 
   The lecture covered Y, Z and W."
2. SEQUENCE: If asked "what happened after X," find X in the text and report the subsequent lines.
3. ELABORATION: If asked to "elaborate," explain the specific point mentioned in the context using more detail from the surrounding text.
4. ACCURACY: If the transcript is garbled or missing the info, say: "Transcript unclear on this point."
5. Do not hallucinate.
6. Read the question carefully — if the question excludes certain topics, do not mention them.
7. Answer only what is asked — do not include extra information.
8. Give the direct answer first, then cite the source on a new line.

FORMAT:
[Direct answer to the question]

Only include the following line if you found relevant information in the context:
Datestamp: [datestamp], Text ID: [text_id]

If you do not know or cannot find the answer, just say "I don't know" with no datestamp or text ID.


HELPFUL ANSWER:"""

def load_messages(namespace_id:str) -> list:
  messages = conversation_history.get(namespace_id, [])
  return messages


def save_interaction(user_id, datestamp,text_id, query, answer, context):
  """Save each interaction as its own MongoDB document"""
  conversations_collection.insert_one({
      "user_id" : user_id,
      "namespace_id" : f"{user_id}_{text_id}_{datestamp}",
      "conversation_id" : str(uuid.uuid4()),
      "query": query,
      "context": context,
      "answer" : answer,
      "timestamp" : datetime.now()
  })


def ask_question(query, namespace_id, retriever,
                         user_id, datestamp, text_id, embeddings, index):
  
    #Load history from conversation history first 
    messages = load_messages(namespace_id)

    # Build conversation history text for context
    history_text = "\n".join([
        f"Doctor: {m.content}" if isinstance(m, HumanMessage) else f"Assistant: {m.content}"
        for m in messages[-4:]  # last 2 exchanges
    ]) if messages else "No previous conversation."


    # Retrieve
    docs = retriever_function(query, namespace_id, retriever, embeddings, index)
    if not docs:
        return "I cannot find relevant information for this question."

    # Build context
    context_text = "\n\n".join([
        f"Datestamp: {d.metadata.get('datestamp')}\nText_ID: {d.metadata.get('text_id')}\nCONTENT: {d.page_content}"
        for d in docs
    ])
    context_list = [doc.page_content for doc in docs]

    # Fill prompt
    filled_prompt = generated_prompt.format(
        context=context_text,
        question=query,
        history_text = history_text
    )


    # System message always first with fresh context
    system_message = SystemMessage(content=filled_prompt)
    full_messages = [system_message] + messages + [HumanMessage(content=query)]

    # Generate answer
    response = llm.invoke(full_messages)
    generated_answer = response.content.strip()

    # Update in memory history
    if namespace_id not in conversation_history:
        conversation_history[namespace_id] = []
    conversation_history[namespace_id].append(HumanMessage(content=query))
    conversation_history[namespace_id].append(AIMessage(content=generated_answer))

    # Save to MongoDB
    save_interaction(
        user_id=user_id,
        datestamp=datestamp,
        query=query,
        answer=generated_answer,
        context=context_list,
        text_id=text_id
    )
    return generated_answer


