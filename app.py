import base64
import re
import struct
import zlib
from typing import List, Optional
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Singularity", docs_url=None, redoc_url=None)
client = genai.Client(http_options={"api_version": "v1beta"})

# Shared IoT device state polled by your ESP32 / microcontroller
IOT_STATE = {"light": "OFF", "fan": "OFF", "relay": "OFF"}

# ==========================================
# 1. UPGRADED 3-CLASS DEEP LEARNING ANN ROUTER
# ==========================================
FEATURES = [
    # Image Generation features
    "draw", "generate", "image", "picture", "create", "logo",
    "photo", "render", "art", "sketch", "paint", "illustration",
    "wallpaper", "pic", "design", "image of", "picture of", "draw a",
    # IoT Hardware features
    "turn on", "turn off", "switch on", "switch off", "light", "fan", "relay",
    # Chat / Coding features
    "code", "python", "debug", "explain", "what", "who", "how", "why", "script"
]

class SingularityDeepRouter(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 32),   # Hidden Layer 1 (32 neurons)
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(32, 16),           # Hidden Layer 2 (16 neurons)
            nn.LeakyReLU(0.1),
            nn.Linear(16, 3)             # Output Layer: [0: Chat/Code, 1: Image Gen, 2: IoT]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

ann_router = SingularityDeepRouter(len(FEATURES))
optimizer = torch.optim.Adam(ann_router.parameters(), lr=0.03)
criterion = nn.CrossEntropyLoss()

def encode_prompt(text: str) -> torch.Tensor:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    words = set(clean.split())
    vec = []
    for feat in FEATURES:
        if " " in feat:
            vec.append(1.0 if feat in clean else 0.0)
        else:
            vec.append(1.0 if feat in words else 0.0)
    return torch.tensor([vec], dtype=torch.float32)

# Expanded 27-sample dataset across all 3 classes
train_samples = [
    # Class 1: Image Generation
    ("image of black hole", 1),
    ("picture of a futuristic city", 1),
    ("draw a glowing black hole", 1),
    ("generate an image of a cyberpunk robot", 1),
    ("create a logo for singularity", 1),
    ("render a 3d space station", 1),
    ("make a sketch of a dragon", 1),
    ("paint a sunset over mars", 1),
    ("design a dark sci fi wallpaper", 1),
    ("photo of an astronaut in space", 1),
    # Class 2: IoT Control
    ("turn on the light", 2),
    ("turn off the light", 2),
    ("switch on the fan", 2),
    ("turn off the fan", 2),
    ("turn on the relay", 2),
    ("switch off the relay", 2),
    # Class 0: Coding & General Chat
    ("write a python script", 0),
    ("debug my code", 0),
    ("explain how black holes work", 0),
    ("who is your creator", 0),
    ("what is 1+1", 0),
    ("how does deep learning work", 0),
    ("why is the sky blue", 0),
    ("fix this javascript error", 0),
    ("what is an artificial neural network", 0),
]

ann_router.train()
for _ in range(250):
    for text, label in train_samples:
        optimizer.zero_grad()
        logits = ann_router(encode_prompt(text))
        loss = criterion(logits, torch.tensor([label], dtype=torch.long))
        loss.backward()
        optimizer.step()
ann_router.eval()

def classify_intent(prompt: str):
    with torch.no_grad():
        logits = ann_router(encode_prompt(prompt))
        probs = torch.softmax(logits, dim=-1)[0]
        intent_id = int(torch.argmax(probs).item())
        confidence = float(probs[intent_id].item())
    return intent_id, confidence

# ==========================================
# 2. DATA MODELS & PROCEDURAL BLACK HOLE ICON
# ==========================================
class ChatTurn(BaseModel):
    role: str
    text: str

class ChatRequest(BaseModel):
    question: str
    history: List[ChatTurn] = []
    image_base64: Optional[str] = None
    image_mime: Optional[str] = None

def make_black_hole_png(size: int = 512) -> bytes:
    cx = cy = size / 2.0
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        dy = y - cy
        for x in range(size):
            dx = x - cx
            dist = (dx * dx + dy * dy) ** 0.5
            rx = dx * 0.927 + dy * 0.375
            ry = -dx * 0.375 + dy * 0.927
            ring = ((rx / 215.0) ** 2 + (ry / 52.0) ** 2) ** 0.5
            if dist < 96:
                r, g, b = 2, 3, 8
            elif 96 <= dist < 103 or 0.93 <= ring <= 1.07:
                r, g, b = 224, 242, 254
            elif dist < 175:
                glow = max(0.0, 1.0 - (dist - 103) / 72.0)
                r, g, b = int(15 * glow), int(95 * glow), int(210 * glow)
            else:
                r, g, b = 2, 3, 8
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")

ICON_BYTES = make_black_hole_png(512)

# ==========================================
# 3. PWA, STATIC & IOT ROUTES
# ==========================================
@app.get("/")
def home():
    return FileResponse("index.html", headers={"Cache-Control": "no-cache, no-store, must-revalidate"})

@app.get("/sw.js")
def service_worker():
    js = """
    self.addEventListener('install', () => self.skipWaiting());
    self.addEventListener('activate', (e) => {
      e.waitUntil(
        caches.keys().then((keys) => Promise.all(keys.map((k) => caches.delete(k))))
          .then(() => self.registration.unregister())
      );
    });
    """
    return Response(content=js, media_type="application/javascript")

@app.get("/icon.png")
def app_icon():
    return Response(content=ICON_BYTES, media_type="image/png")

@app.get("/manifest.json")
def manifest():
    return JSONResponse({
        "id": "/",
        "name": "Singularity",
        "short_name": "Singularity",
        "description": "Singularity Coding & Voice AI Assistant",
        "start_url": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#020308",
        "theme_color": "#020308",
        "icons": [
            {
                "src": "/icon.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any"
            },
            {
                "src": "/icon.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "maskable"
            }
        ]
    })

@app.get("/.well-known/assetlinks.json")
def asset_links():
    return JSONResponse([{
        "relation": ["delegate_permission/common.handle_all_urls"],
        "target": {
            "namespace": "android_app",
            "package_name": "com.onrender.my_gemini_cloud.twa",
            "sha256_cert_fingerprints": [
                "B5:D7:6C:3F:FA:25:5B:2B:3B:9A:16:F5:59:97:10:04:50:47:54:74:AA:41:6C:F5:52:89:E9:30:80:88:39:AA"
            ]
        }
    }])

@app.get("/iot/state")
def get_iot_state():
    return JSONResponse(IOT_STATE)

# ==========================================
# 4. HYBRID AI CHAT, IOT & IMAGE ENDPOINT
# ==========================================
@app.post("/chat")
def chat(data: ChatRequest):
    try:
        q_lower = data.question.lower()
        intent_id, confidence = classify_intent(data.question)

        # Route 1: IoT Hardware Control (Class 2)
        if intent_id == 2 or any(k in q_lower for k in ["turn on", "turn off", "switch on", "switch off"]):
            state = "ON" if ("on" in q_lower and "off" not in q_lower) else "OFF"
            if "light" in q_lower:
                IOT_STATE["light"] = state
                return {"answer": f"Light turned **{state}** 💡🔌 *(ANN IoT Confidence: {confidence:.2f})*", "generated_image_base64": None}
            if "fan" in q_lower:
                IOT_STATE["fan"] = state
                return {"answer": f"Fan turned **{state}** 🌀🔌 *(ANN IoT Confidence: {confidence:.2f})*", "generated_image_base64": None}
            if "relay" in q_lower:
                IOT_STATE["relay"] = state
                return {"answer": f"Relay turned **{state}** ⚡🔌 *(ANN IoT Confidence: {confidence:.2f})*", "generated_image_base64": None}

        # Route 2: Nano Banana 3 Image Generation (Class 1)
        has_img_word = any(w in q_lower for w in ["draw", "image", "picture", "pic", "photo", "render", "paint", "sketch", "wallpaper", "logo"])
        if not data.image_base64 and (intent_id == 1 or has_img_word):
            interaction = client.interactions.create(
                model="gemini-nano-banana-3",
                input=data.question,
                response_format={
                    "type": "image",
                    "mime_type": "image/jpeg",
                    "aspect_ratio": "1:1",
                    "image_size": "2K",
                },
            )
            return {
                "answer": f"Here is your image generated by **Nano Banana 3** 🎨✨ *(ANN Confidence: {confidence:.2f})*",
                "generated_image_base64": interaction.output_image.data
            }

        # Route 3: Gemini 3.5 Flash-Lite for Coding, Vision & Chat (Class 0)
        contents = [
            types.Content(role=t.role, parts=[types.Part.from_text(text=t.text)])
            for t in data.history[-10:]
        ]
        parts = [types.Part.from_text(text=data.question)]
        if data.image_base64 and data.image_mime:
            parts.append(types.Part.from_bytes(
                data=base64.b64decode(data.image_base64),
                mime_type=data.image_mime
            ))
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
                    "When asked who you are or what you do, explicitly mention that you specialize in coding, image generation, "
                    "IoT hardware control, and general facts."
                )
            ),
        )
        return {
            "answer": res.text or "I received your message, but got an empty response. Try asking again!",
            "generated_image_base64": None
        }
    except Exception as e:
        return {"answer": f"API Error: {str(e)}", "generated_image_base64": None}
