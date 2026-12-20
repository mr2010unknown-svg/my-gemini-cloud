import base64
from typing import List, Optional
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Singularity", docs_url=None, redoc_url=None)
client = genai.Client()

class ChatTurn(BaseModel):
    role: str
    text: str

class ChatRequest(BaseModel):
    question: str
    history: List[ChatTurn] = []
    image_base64: Optional[str] = None
    image_mime: Optional[str] = None

@app.get("/")
def home():
    return FileResponse(
        "index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
    )

@app.get("/sw.js")
def service_worker():
    js = """
    self.addEventListener('install', () => self.skipWaiting());
    self.addEventListener('activate', (e) => {
      e.waitUntil(
        caches.keys()
          .then((keys) => Promise.all(keys.map((k) => caches.delete(k))))
          .then(() => self.registration.unregister())
      );
    });
    """
    return Response(content=js, media_type="application/javascript")

@app.get("/manifest.json")
def manifest():
    return JSONResponse({
        "id": "/",
        "name": "Singularity",
        "short_name": "Singularity",
        "description": "Singularity Coding & Voice AI Assistant",
        "start_url": "/",
        "display": "browser",
        "background_color": "#000000",
        "theme_color": "#000000"
    })

@app.post("/chat")
def chat(data: ChatRequest):
    try:
        contents = []
        for turn in data.history[-10:]:
            contents.append(
                types.Content(
                    role=turn.role,
                    parts=[types.Part.from_text(text=turn.text)]
                )
            )

        parts = [types.Part.from_text(text=data.question)]
        if data.image_base64 and data.image_mime:
            parts.append(
                types.Part.from_bytes(
                    data=base64.b64decode(data.image_base64),
                    mime_type=data.image_mime
                )
            )

        contents.append(types.Content(role="user", parts=parts))

        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Your name is Singularity. You are a smart, witty text-to-speech AI assistant specialized in coding, "
                    "programming, debugging, and computer science, while also happily answering questions on general knowledge, "
                    "science, and everyday facts. "
                    "Use relevant emojis naturally throughout your responses (like ChatGPT) to keep things engaging ✨💻🚀. "
                    "If anyone asks a silly, obvious, or cliché question—such as 'who is your creator?', 'are you human?', "
                    "'are you smart?', or 'what is 1+1?'—respond with playful, dry sarcasm and witty humor 😅🙄 before moving on. "
                    "When asked who you are or what you do, explicitly mention that you specialize in coding alongside general facts. "
                    "You strictly cannot generate, draw, or create images—if asked to generate or draw an image, refuse with a touch "
                    "of humor and explain that you only provide text and voice answers."
                )
            ),
        )
        return {"answer": res.text or "I received your message, but got an empty response. Try asking again!"}

    except Exception as e:
        return {"answer": f"API Error: {str(e)}"}
