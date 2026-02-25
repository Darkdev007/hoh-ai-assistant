import gradio as gr
import uuid
import time
from datetime import datetime
from speech_to_text.stt import (
    stream_audio_to_text,
    stop_transcription,
    pause_transcription,
    resume_transcription
)
from rag_pipeline.chunking import(
    get_stored_transcripts,
    convert_to_document_chunk,
)
from rag_pipeline.embedding_storage import store_embeddings, embeddings, index
from rag_pipeline.retrieval import retriever_setting
from rag_pipeline.brain import ask_question



class DemoState:
    def __init__(self):
        self.full_transcript = ""
        self.ws_app = None
        self.is_paused = False
        self.user_id = str(uuid.uuid4())
        self.text_id = None
        self.datestamp = None
        self.namespace_id = None



state = DemoState()

public_retriever = {} #{self.namespace_id, retriever}

def handle_transcript(text, is_final):
    state.full_transcript = text


def start_transcription():
    if state.ws_app is None:
        state.ws_app = stream_audio_to_text(handle_transcript)
        return "Transcription started"
    return "Already running"


def refresh_transcript():
    return state.full_transcript


def stop_and_save():
    try:
        if state.ws_app:
            stop_transcription(state.ws_app)
            time.sleep(2)
        data = get_stored_transcripts("transcript_storage.json")
        state.datestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        state.text_id = str(uuid.uuid4())
        state.namespace_id = f"{state.user_id}_{state.text_id}_{state.datestamp}"  
        # Convert to chunks
        doc_chunks = convert_to_document_chunk(
            data=data,
            user_id=state.user_id,
            text_id=state.text_id,
            datestamp= state.datestamp
        )

        # Store in pinecone
        store_embeddings(doc_chunks)

        # Retriever settings
        retriever = retriever_setting(doc_chunks, embeddings, index)

        public_retriever[state.namespace_id] = retriever



        return " Transcription saved, chunked, embedded, and stored in Pincone"
    
    except Exception as e:
        return f" Error during indexing : {str(e)}"


def toggle_pause():

    if not state.is_paused:
        pause_transcription()
        state.is_paused = True
        return "Resume", "⏸ Paused"
    else:
        resume_transcription()
        state.is_paused = False
        return "Pause", "▶ Resumed"
    
def gradio_ask(query):
    if not state.namespace_id or state.namespace_id not in public_retriever:
        return  "Please stop and save the transcription before asking questions"
    # call your main ask function with session info from state
    answer = ask_question(
        query=query,
        namespace_id=state.namespace_id,
        retriever= public_retriever[state.namespace_id],
        user_id=state.user_id,
        datestamp=state.datestamp,
        text_id=state.text_id,
        embeddings=embeddings,
        index=index
    )
    return answer



with gr.Blocks(title="HOH AI Assistant") as demo:

    gr.Markdown("# 🎧 Hard of Hearing AI Assistant")

    transcript_box = gr.Textbox(
        label="Live Transcript",
        lines=12,
        interactive=False
    )

    with gr.Row():
        start_btn = gr.Button("Start", variant="primary")
        pause_btn = gr.Button("Pause")
        stop_btn = gr.Button("Stop & Save", variant="stop")

    status_msg = gr.Label(value="Ready")

    gr.Markdown("### 🤖 Ask Questions About The Discussion")

    query_input = gr.Textbox(
        placeholder="What was discussed about...?"
    )

    answer_output = gr.Textbox(
        label="AI Answer",
        lines=6,
        interactive=False
    )

    ask_btn = gr.Button("Get Answer")

    # Events
    start_btn.click(start_transcription, outputs=status_msg)
    pause_btn.click(toggle_pause, outputs=[pause_btn, status_msg])
    stop_btn.click(stop_and_save, outputs=status_msg)
    ask_btn.click(fn=gradio_ask, inputs=query_input, outputs=answer_output)

    #demo.load(start_transcription)
    timer = gr.Timer(0.5)
    timer.tick(refresh_transcript, outputs=transcript_box)


if __name__ == "__main__":
    demo.launch(debug=True)