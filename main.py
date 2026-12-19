import logging

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from chatbot import chatbot
from predict import predictor

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Himar Coffee Chatbot API",
    version="1.0.0",
    description="Klasifikasi intent dan chatbot RAG untuk Himar Coffee Garut.",
)

@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}


# ---------- bentuk data ----------
class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500,
                      examples=["Harga Spanish Latte berapa?"])


class IntentResponse(BaseModel):
    intent: str = Field(examples=["tanya_harga"])
    confidence: float = Field(examples=[0.91])


class ChatResponse(IntentResponse):
    reply: str
    routing: str = Field(examples=["rag_groq"])


class ErrorResponse(BaseModel):
    error: dict


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message}})


# ---------- penanganan error ----------
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return error(422, "INVALID_INPUT",
                 "Input tidak valid: 'text' wajib diisi (1-500 karakter).")


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException):
    return error(exc.status_code, "HTTP_ERROR", str(exc.detail))


@app.exception_handler(Exception)
async def unknown_handler(request: Request, exc: Exception):
    logging.exception("Error tak terduga")
    return error(500, "INTERNAL_ERROR", "Terjadi kesalahan pada server.")


# ---------- endpoint ----------
@app.get("/health", tags=["Umum"])
def health():
    return {"status": "ok"}


@app.post("/predict-intent", response_model=IntentResponse,
          responses={422: {"model": ErrorResponse}},
          tags=["Chatbot"], summary="Klasifikasi maksud pertanyaan pelanggan")
def predict_intent(req: TextRequest):
    hasil = predictor.predict(req.text)
    return {"intent": hasil["intent"], "confidence": hasil["confidence"]}


@app.post("/chat", response_model=ChatResponse,
          responses={422: {"model": ErrorResponse}},
          tags=["Chatbot"], summary="Kirim pesan ke chatbot")
def chat(req: TextRequest):
    hasil = chatbot.chat(req.text)
    return {
        "intent": hasil["intent"],
        "confidence": hasil["confidence"],
        "reply": hasil["response"],
        "routing": hasil["routing"],
    }
