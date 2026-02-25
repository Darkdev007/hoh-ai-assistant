
import pyaudio
import websocket
import json
import threading
import os
from urllib.parse import urlencode
from datetime import datetime
from dotenv import load_dotenv
import time

load_dotenv()

ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")

CONNECTION_PARAMS = {
    "sample_rate": 16000,
    "format_turns": True
}

API_ENDPOINT = f"wss://streaming.assemblyai.com/v3/ws?{urlencode(CONNECTION_PARAMS)}"

FRAMES_PER_BUFFER = 800
SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = pyaudio.paInt16



stop_event = threading.Event()
pause_event = threading.Event()

fully_formatted_text = {}


def format_words(words):
    return " ".join(word.get("text", "").rstrip(".,!?") for word in words)


def stream_audio_to_text(on_transcript_callback):
    fully_formatted_text.clear()
    stop_event.clear()
    pause_event.clear()

    audio = pyaudio.PyAudio()

    stream = audio.open(
        input=True,
        frames_per_buffer=FRAMES_PER_BUFFER,
        channels=CHANNELS,
        format=FORMAT,
        rate=SAMPLE_RATE
    )

    full_transcript = []
    

    def on_open(ws):
        print("🔗 Connected to AssemblyAI")

        def send_audio():
            while not stop_event.is_set():

                if pause_event.is_set():
                    time.sleep(0.1)
                    continue

                try:
                    audio_data = stream.read(
                        FRAMES_PER_BUFFER,
                        exception_on_overflow=False
                    )
                    ws.send(audio_data, websocket.ABNF.OPCODE_BINARY)

                except Exception as e:
                    print("Audio error:", e)
                    break

        threading.Thread(target=send_audio, daemon=True).start()

    def on_message(ws, message):
        data = json.loads(message)

        if data.get("type") == "Turn":
            transcript = data.get("transcript", "")
            is_final = data.get("turn_is_formatted", False)
            words = data.get("words", [])

            if transcript:
                if is_final:
                    formatted_turn = format_words(words)  # ✅ changed
                    full_transcript.append(formatted_turn)
                    full_text = " ".join(full_transcript)
                    on_transcript_callback(full_text, True)
                else:
                    preview = format_words(words)  # ✅ changed
                    preview_text = " ".join(full_transcript + [preview])
                    on_transcript_callback(preview_text, False)

    def on_close(ws, close_status, close_msg):

        raw_text = " ".join(full_transcript)

        

        timestamp = datetime.now().strftime("%H:%M:%S")
        fully_formatted_text[timestamp] = raw_text

        with open("transcript_storage.json", "w") as f:
            json.dump(fully_formatted_text, f)

        print("✅ Transcript saved.")

        stream.stop_stream()
        stream.close()
        audio.terminate()

    ws_app = websocket.WebSocketApp(
        API_ENDPOINT,
        header={"Authorization": ASSEMBLYAI_API_KEY},
        on_open=on_open,
        on_message=on_message,
        on_close=on_close
    )

    ws_thread = threading.Thread(target=ws_app.run_forever)
    ws_thread.daemon = True
    ws_thread.start()

    return ws_app


def stop_transcription(ws_app):
    stop_event.set()
    ws_app.close()


def pause_transcription():
    pause_event.set()


def resume_transcription():
    pause_event.clear()