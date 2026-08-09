import uuid
import base64
import modal
import db
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
     allow_origins=[
        "http://localhost:5173",
        "https://speech-interview-frontend.vercel.app",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Interview screener backend is running"}
 

Whisper = modal.Cls.from_name("voice-interview-whisper", "Whisper")
InterviewLLM = modal.Cls.from_name("voice-interview-llm", "InterviewLLM")
TTS = modal.Cls.from_name("voice-interview-tts", "TTS")

whisper_instance = Whisper()
llm_instance = InterviewLLM()
tts_instance = TTS()

FIRST_QUESTION = "Tell me about yourself and your experience as a developer."


@app.post("/start_interview")
def start_interview():
    session_id = str(uuid.uuid4())

    db.create_session(session_id)
    db.save_message(session_id, "assistant", FIRST_QUESTION)

    audio_bytes = tts_instance.speak.remote(FIRST_QUESTION)
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    return {
        "session_id": session_id,
        "question_text": FIRST_QUESTION,
        "audio_base64": audio_b64,
    }


@app.post("/answer/{session_id}")
async def submit_answer(session_id: str, audio: UploadFile = File(...)):
    if not db.session_exists(session_id):
        return {"error": "Session not found. Start a new interview first."}

    audio_bytes = await audio.read()

    candidate_text = whisper_instance.transcribe.remote(audio_bytes, ".webm")
    db.save_message(session_id, "user", candidate_text)

    history = db.get_history(session_id)
    raw_response = llm_instance.next_question.remote(history)

    # Check if the AI decided to end the interview, and clean up the
    # marker so the candidate never sees this internal signal as text.
    is_complete = "[INTERVIEW_COMPLETE]" in raw_response
    next_question = raw_response.replace("[INTERVIEW_COMPLETE]", "").strip()

    db.save_message(session_id, "assistant", next_question)

    question_audio = tts_instance.speak.remote(next_question)
    audio_b64 = base64.b64encode(question_audio).decode("utf-8")

    return {
        "candidate_said": candidate_text,
        "question_text": next_question,
        "audio_base64": audio_b64,
        "interview_complete": is_complete,
    }