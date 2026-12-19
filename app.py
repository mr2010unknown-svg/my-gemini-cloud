from fastapi import FastAPI
from pydantic import BaseModel
from google import genai

app = FastAPI()
client = genai.Client()

class UserMessage(BaseModel):
    question: str

@app.get("/")
def home():
    return {"status": "My Gemini Cloud AI is running!"}

@app.post("/chat")
def chat(data: UserMessage):
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=data.question,
    )
    return {"answer": response.text}
