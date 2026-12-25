import asyncio
import base64
import json
import os
import re
import struct
import time
import zlib
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

BUILD_ID = "singularity-v4-omni"
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
TEXT_MODEL = os.getenv("SINGULARITY_TEXT_MODEL", "gemini-3.5-flash-lite")
IMAGE_MODEL = os.getenv("SINGULARITY_IMAGE_MODEL", "gemini-3.1-flash-lite-image")
GUARD_KEY = os.getenv("SINGULARITY_GUARD_KEY", "")
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("SINGULARITY_ALLOWED_ORIGINS", "https://site-one.example,https://site-two.example").split(",")
    if o.strip()
]
ALLOWED_HOSTS = {u.split("://", 1)[-1].split("/", 1)[0] for u in ALLOWED_ORIGINS}

RATE_WINDOW_S = 60.0
MAX_REQ_PER_WINDOW = 90

app = FastAPI(title="Singularity", docs_url=None, redoc_url=None)
client = genai.Client(api_key=API_KEY, http_options={"api_version": "v1beta"}) if API_KEY else None

IOT_STATE: Dict[str, Any] = {
    "light": "OFF",
    "fan": "OFF",
    "relay": "OFF",
    "arm": {"base": 90, "shoulder": 90, "elbow": 90, "gripper": "OPEN", "armed": False},
    "last_updated": 0.0,
}
AUDIT_LOG: deque[Dict[str, Any]] = deque(maxlen=200)
HITS: Dict[str, deque[float]] = defaultdict(deque)
FAIL_STRIKES: Dict[str, deque[float]] = defaultdict(deque)

FEATURES = [
    "draw", "generate", "image", "picture", "create", "logo",
    "photo", "render", "art", "sketch", "paint", "illustration",
    "wallpaper", "pic", "design", "image of", "picture of", "draw a",
    "turn on", "turn off", "switch on", "switch off", "light", "fan", "relay",
    "code", "python", "debug", "explain", "what", "who", "how", "why", "script",
]


class SingularityDeepRouter(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def encode_prompt(text: str) -> torch.Tensor:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    words = set(clean.split())
    vec = [1.0 if (f in clean if " " in f else f in words) else 0.0 for f in FEATURES]
    return torch.tensor([vec], dtype=torch.float32)


def load_or_train_router(weights_path: str = "ann_router.pt") -> SingularityDeepRouter:
    model = SingularityDeepRouter(len(FEATURES))
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        return model

    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    criterion = nn.CrossEntropyLoss()
    train_samples = [
        ("image of black hole", 1), ("picture of a futuristic city", 1),
        ("draw a glowing black hole", 1), ("generate an image of a robot", 1),
        ("create a logo for singularity", 1), ("render a 3d space station", 1),
        ("make a sketch of a dragon", 1), ("paint a sunset over mars", 1),
        ("turn on the light", 2), ("turn off the light", 2),
        ("switch on the fan", 2), ("turn off the fan", 2),
        ("turn on the relay", 2), ("switch off the relay", 2),
        ("write a python script", 0), ("debug my code", 0),
        ("explain how black holes work", 0), ("who is your creator", 0),
        ("what is 1+1", 0), ("how does deep learning work", 0),
    ]
    model.train()
    for _ in range(80):
        for text, label in train_samples:
            optimizer.zero_grad()
            loss = criterion(model(encode_prompt(text)), torch.tensor([label], dtype=torch.long))
            loss.backward()
            optimizer.step()
    model.eval()
    try:
        torch.save(model.state_dict(), weights_path)
    except Exception:
        pass
    return model


ann_router = load_or_train_router()


def classify_intent(prompt: str):
    with torch.no_grad():
        probs = torch.softmax(ann_router(encode_prompt(prompt)), dim=-1)[0]
        intent_id = int(torch.argmax(probs).item())
        return intent_id, float(probs[intent_id].item())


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


class ConnectionHub:
    def __init__(self):
        self.clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket):
        self.clients.discard(ws)

    async def broadcast(self, payload: Dict[str, Any]):
        dead = []
        msg = json.dumps(payload)
        for ws in self.clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


hub = ConnectionHub()

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Singularity-Key"],
    max_age=3600,
)


def client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def singularity_guard(request: Request, call_next):
    ip = client_ip(request)
    now = time.monotonic()
    q = HITS[ip]
    while q and now - q[0] > RATE_WINDOW_S:
        q.popleft()
    q.append(now)
    if len(q) > MAX_REQ_PER_WINDOW:
        AUDIT_LOG.append({"ts": time.time(), "ip": ip, "path": request.url.path, "event": "rate_limit_429"})
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded"},
            headers={"Retry-After": str(int(RATE_WINDOW_S))},
        )
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return resp


class ChatTurn(BaseModel):
    role: str
    text: str


class ChatRequest(BaseModel):
    question: str
    history: List[ChatTurn] = []
    image_base64: Optional[str] = None
    image_mime: Optional[str] = None


class IoTCommand(BaseModel):
    device: Optional[str] = None
    state: Optional[str] = None
    arm: Optional[Dict[str, Any]] = None


class TelemetryEvent(BaseModel):
    site: str
    path: str
    auth_failed: bool = False
    user_agent: str = ""
    claimed_domain: str = ""
    payload_preview: str = ""


def _extract_image_from_interaction(interaction) -> Optional[tuple[str, str]]:
    for step in getattr(interaction, "steps", None) or []:
        for key in ("output", "outputs", "content", "parts"):
            val = getattr(step, key, None)
            items = val if isinstance(val, list) else ([val] if val is not None else [])
            for item in items:
                data = getattr(item, "data", None) or getattr(item, "image_base64", None)
                if data:
                    mime = getattr(item, "mime_type", None) or "image/jpeg"
                    return data, mime
    return None


def _generate_image_sync(prompt: str):
    if not client:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    errors = []
    interactions_api = getattr(client, "interactions", None)
    if interactions_api is not None:
        try:
            interaction = interactions_api.create(
                model=IMAGE_MODEL,
                input=prompt,
                response_format={"type": "image", "mime_type": "image/jpeg", "aspect_ratio": "1:1", "image_size": "512"},
            )
            extracted = _extract_image_from_interaction(interaction)
            if extracted:
                return extracted[0], extracted[1], IMAGE_MODEL
            errors.append("interactions: empty payload")
        except Exception as e:
            errors.append(f"interactions: {type(e).__name__}: {e}")
    try:
        res = client.models.generate_content(
            model=IMAGE_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        for cand in getattr(res, "candidates", None) or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw = inline.data
                    b64 = raw if isinstance(raw, str) else base64.b64encode(raw).decode("ascii")
                    return b64, getattr(inline, "mime_type", None) or "image/png", IMAGE_MODEL
        errors.append("generate_content: no inline_data")
    except Exception as e:
        errors.append(f"generate_content: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


def _generate_text_sync(contents):
    if not client:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return client.models.generate_content(
        model=TEXT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="Your name is Singularity. Concise, helpful assistant for robotics, IoT, security telemetry, and coding."
        ),
    )


@app.get("/")
def home():
    return FileResponse("index.html", headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@app.get("/favicon.ico")
def favicon():
    return Response(content=ICON_BYTES, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/health")
def health():
    return {"ok": True, "build": BUILD_ID, "ws_clients": len(hub.clients)}


@app.get("/version")
def version():
    return JSONResponse({
        "build": BUILD_ID,
        "has_api_key": bool(API_KEY),
        "text_model": TEXT_MODEL,
        "image_model": IMAGE_MODEL,
        "allowed_origins": ALLOWED_ORIGINS,
    })


@app.get("/iot/state")
def get_iot_state():
    return JSONResponse(IOT_STATE)


@app.post("/iot/set")
async def set_iot_state(cmd: IoTCommand):
    if cmd.device in {"light", "fan", "relay"} and cmd.state in {"ON", "OFF"}:
        IOT_STATE[cmd.device] = cmd.state
    if cmd.arm:
        for k in ("base", "shoulder", "elbow"):
            if k in cmd.arm:
                IOT_STATE["arm"][k] = max(0, min(180, int(cmd.arm[k])))
        if "gripper" in cmd.arm and cmd.arm["gripper"] in {"OPEN", "CLOSED"}:
            IOT_STATE["arm"]["gripper"] = cmd.arm["gripper"]
        if "armed" in cmd.arm:
            IOT_STATE["arm"]["armed"] = bool(cmd.arm["armed"])
    IOT_STATE["last_updated"] = time.time()
    await hub.broadcast({"type": "iot_state", "state": IOT_STATE})
    return IOT_STATE


@app.post("/guard/check")
async def guard_check(evt: TelemetryEvent, x_singularity_key: str = Header(default="")):
    if GUARD_KEY and x_singularity_key != GUARD_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
    now = time.monotonic()
    risk = 0.0
    reasons = []
    if evt.auth_failed:
        s = FAIL_STRIKES[evt.site]
        while s and now - s[0] > 300:
            s.popleft()
        s.append(now)
        if len(s) >= 8:
            risk += 0.6
            reasons.append("brute_force_burst")
    if evt.claimed_domain and evt.claimed_domain not in ALLOWED_HOSTS:
        risk += 0.5
        reasons.append("domain_mismatch_spoof_signal")
    if re.search(r"(ignore previous instructions|verify your seed|urgent wire|reset password now)", evt.payload_preview, re.I):
        risk += 0.4
        reasons.append("social_engineering_pattern")
    decision = {"allow": risk < 0.6, "risk": min(risk, 1.0), "reasons": reasons}
    AUDIT_LOG.append({"ts": time.time(), "site": evt.site, "path": evt.path, **decision})
    if not decision["allow"]:
        await hub.broadcast({"type": "security_alert", "event": AUDIT_LOG[-1]})
    return decision


@app.get("/guard/audit")
def guard_audit():
    return {"items": list(AUDIT_LOG)[-50:]}


@app.post("/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    mime = audio.content_type or "audio/webm"
    res = await asyncio.to_thread(
        lambda: client.models.generate_content(
            model=TEXT_MODEL,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                "Transcribe this speech accurately. Return only the transcript.",
            ],
        )
    )
    return {"transcript": (res.text or "").strip()}


@app.post("/chat")
async def chat(data: ChatRequest):
    t0 = time.perf_counter()
    try:
        q_lower = data.question.lower()
        intent_id, confidence = classify_intent(data.question)

        if intent_id == 2 or any(k in q_lower for k in ["turn on", "turn off", "switch on", "switch off"]):
            state = "ON" if ("on" in q_lower and "off" not in q_lower) else "OFF"
            for dev, emoji in [("light", "💡"), ("fan", "🌀"), ("relay", "⚡")]:
                if dev in q_lower:
                    IOT_STATE[dev] = state
                    IOT_STATE["last_updated"] = time.time()
                    await hub.broadcast({"type": "iot_state", "state": IOT_STATE})
                    return {
                        "answer": f"{dev.capitalize()} turned **{state}** {emoji} *(ANN: {confidence:.2f})*",
                        "generated_image_base64": None,
                        "generated_image_mime": None,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                    }

        has_img_word = any(w in q_lower for w in ["draw", "image", "picture", "pic", "photo", "render", "paint", "sketch", "wallpaper", "logo"])
        if not data.image_base64 and (intent_id == 1 or has_img_word):
            try:
                b64, mime, used_model = await asyncio.wait_for(
                    asyncio.to_thread(_generate_image_sync, data.question),
                    timeout=45.0,
                )
                elapsed = round((time.perf_counter() - t0) * 1000, 1)
                return {
                    "answer": f"Generated by **{used_model}** *({elapsed}ms)*",
                    "generated_image_base64": b64,
                    "generated_image_mime": mime,
                    "elapsed_ms": elapsed,
                }
            except Exception as img_err:
                print(f"[IMG_ERR] {img_err}", flush=True)
                elapsed = round((time.perf_counter() - t0) * 1000, 1)
                return {
                    "answer": f"Image unavailable right now ({elapsed}ms): {img_err}",
                    "generated_image_base64": None,
                    "generated_image_mime": None,
                    "elapsed_ms": elapsed,
                }

        contents = [types.Content(role=t.role, parts=[types.Part.from_text(text=t.text)]) for t in data.history[-10:]]
        parts = [types.Part.from_text(text=data.question)]
        if data.image_base64 and data.image_mime:
            parts.append(types.Part.from_bytes(data=base64.b64decode(data.image_base64), mime_type=data.image_mime))
        contents.append(types.Content(role="user", parts=parts))

        res = await asyncio.wait_for(asyncio.to_thread(_generate_text_sync, contents), timeout=45.0)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "answer": res.text or "Empty response. Try again!",
            "generated_image_base64": None,
            "generated_image_mime": None,
            "elapsed_ms": elapsed,
        }
    except Exception as e:
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "answer": f"API Error ({elapsed}ms): {str(e)}",
            "generated_image_base64": None,
            "generated_image_mime": None,
            "elapsed_ms": elapsed,
        }


@app.post("/chat/stream")
async def chat_stream(data: ChatRequest):
    async def event_gen():
        result = await chat(data)
        text = result.get("answer", "")
        for chunk in text.split(" "):
            yield f"data: {json.dumps({'token': chunk + ' '})}\n\n"
            await asyncio.sleep(0.015)
        yield f"data: {json.dumps({'done': True, 'payload': result})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.websocket("/ws/control")
async def ws_control(ws: WebSocket):
    await hub.connect(ws)
    await ws.send_text(json.dumps({"type": "iot_state", "state": IOT_STATE}))
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            if msg.get("type") == "iot_set":
                await set_iot_state(IoTCommand(**msg.get("data", {})))
    except WebSocketDisconnect:
        hub.disconnect(ws)
    except Exception:
        hub.disconnect(ws)
