"""
Evenly backend: serves the website and the analysis endpoint.

  POST /api/analyze   multipart field "audio" = a 16 kHz mono WAV file
  ->  { "duration_s": 300.0,
        "windows": [ {"start": 0.0, "probs": [Block, Fluent, Interjection,
                                              Prolongation, SoundRep, WordRep]}, ... ] }

The model is the ensemble chosen on validation (macro-F1 0.641):
  WavLM (microsoft/wavlm-base-plus)  and  Whisper-small encoder (openai/whisper-small), both frozen.
For each: mean+std over time of every hidden layer -> normalise with the training statistics
-> three small heads (seeds 42, 43, 44) whose probabilities are averaged.
Final probabilities = 0.6 * Whisper + 0.4 * WavLM.

Put these files from your Kaggle notebook outputs in backend/models/ :
    wavlm_head_42.pt   wavlm_head_43.pt   wavlm_head_44.pt   wavlm_norm.npz     (WavLM notebook, v2.0)
    whisper_head_42.pt whisper_head_43.pt whisper_head_44.pt whisper_norm.npz   (Whisper notebook, v6.0)
If the Whisper files are missing, the server runs WavLM alone and says so.
Run with STUB=1 to test the website without the models (random probabilities).
"""
import io, os
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
SITE = HERE.parent / "index.html"
SR, WIN = 16000, 48000          # 16 kHz, 3-second windows (same as training)
MIN_TAIL = 16000                # a leftover piece shorter than 1 s is dropped
CLASSES = ["Block", "Fluent", "Interjection", "Prolongation", "SoundRep", "WordRep"]
STUB = os.environ.get("STUB") == "1"
W_WHISPER = float(os.environ.get("W_WHISPER", "0.6"))   # fixed from validation (v7.0)
WHISPER_KEEP = 150                                        # first 150 encoder frames = 3 seconds

app = FastAPI(title="Evenly")
state = {}


def make_heads(torch, nn, prefix, norm_file):
    class Head(nn.Module):            # must match the notebooks exactly
        def __init__(self, n_layers, dim):
            super().__init__()
            self.layer_w = nn.Parameter(torch.zeros(n_layers))
            self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 6))

        def forward(self, e):
            w = self.layer_w.softmax(0)
            return self.net((e * w[None, :, None]).sum(1))

    norm = np.load(MODELS / norm_file)
    mu, sd = norm["mu"].astype(np.float32), norm["sd"].astype(np.float32)   # sd already includes +1e-5
    heads = []
    for seed in (42, 43, 44):
        h = Head(mu.shape[0], mu.shape[1])
        h.load_state_dict(torch.load(MODELS / f"{prefix}_head_{seed}.pt", map_location="cpu"))
        heads.append(h.eval())
    return mu, sd, heads


def load_model():
    import torch, torch.nn as nn
    from transformers import AutoFeatureExtractor, WavLMModel, WhisperFeatureExtractor, WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state.update(torch=torch, device=device)
    mu, sd, heads = make_heads(torch, nn, "wavlm", "wavlm_norm.npz")
    name = "microsoft/wavlm-base-plus"
    state["wavlm"] = dict(mu=mu, sd=sd, heads=heads, extractor=AutoFeatureExtractor.from_pretrained(name),
                          model=WavLMModel.from_pretrained(name).to(device).eval())
    have_whisper = all((MODELS / f).exists() for f in ["whisper_norm.npz", "whisper_head_42.pt", "whisper_head_43.pt", "whisper_head_44.pt"])
    if have_whisper:
        mu, sd, heads = make_heads(torch, nn, "whisper", "whisper_norm.npz")
        dtype = torch.float16 if device == "cuda" else torch.float32
        enc = WhisperModel.from_pretrained("openai/whisper-small", torch_dtype=dtype).encoder.to(device).eval()
        state["whisper"] = dict(mu=mu, sd=sd, heads=heads, dtype=dtype, extractor=WhisperFeatureExtractor.from_pretrained("openai/whisper-small"), model=enc)
    else:
        print("WARNING: Whisper files not found in backend/models/, running WavLM alone")
    print(f"models ready on {device}: WavLM" + (" + Whisper-small" if have_whisper else ""))


@app.on_event("startup")
def startup():
    if STUB:
        print("STUB mode: returning random probabilities")
    else:
        load_model()


def windows_of(audio):
    out = []
    for i in range(0, len(audio), WIN):
        piece = audio[i:i + WIN]
        if len(piece) < MIN_TAIL and i > 0:
            break
        out.append((i / SR, np.pad(piece, (0, WIN - len(piece)))))
    return out


def head_average(m, e):
    """e: (batch, layers, dim) numpy -> mean softmax probability of the 3 heads, (batch, 6)."""
    torch = state["torch"]
    e = torch.from_numpy((e - m["mu"]) / m["sd"])
    with torch.no_grad():
        return torch.stack([torch.softmax(h(e), dim=1) for h in m["heads"]]).mean(0).numpy()


def embed_wavlm(batch):
    torch, m = state["torch"], state["wavlm"]
    x = m["extractor"](batch, sampling_rate=SR, return_tensors="pt").input_values.to(state["device"])
    h = torch.stack(m["model"](x, output_hidden_states=True).hidden_states, dim=1)
    return torch.cat([h.mean(2), h.std(2)], dim=-1).float().cpu().numpy()


def embed_whisper(batch):
    torch, m = state["torch"], state["whisper"]
    x = m["extractor"](batch, sampling_rate=SR, return_tensors="pt").input_features.to(state["device"]).to(m["dtype"])
    h = torch.stack(m["model"](x, output_hidden_states=True).hidden_states, dim=1)[:, :, :WHISPER_KEEP].float()
    return torch.cat([h.mean(2), h.std(2)], dim=-1).cpu().numpy()


def predict(pieces):
    if STUB:
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(6), size=len(pieces)) ** 2
        return (p / p.sum(1, keepdims=True)).astype(float)
    probs = []
    with state["torch"].no_grad():
        for i in range(0, len(pieces), 8):
            batch = [p for _, p in pieces[i:i + 8]]
            p = head_average(state["wavlm"], embed_wavlm(batch))
            if "whisper" in state:
                p = W_WHISPER * head_average(state["whisper"], embed_whisper(batch)) + (1 - W_WHISPER) * p
            probs.append(p)
    return np.concatenate(probs)


@app.get("/api/health")
def health():
    return {"ok": True, "stub": STUB, "classes": CLASSES, "models": ["wavlm"] + (["whisper-small"] if "whisper" in state else [])}


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)):
    data = await audio.read()
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:
        raise HTTPException(400, "Could not read the audio. Send a WAV file.")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        raise HTTPException(400, f"Expected 16 kHz audio, got {sr} Hz.")
    if len(y) < SR:
        raise HTTPException(400, "The recording is shorter than one second.")
    pieces = windows_of(y)
    probs = predict(pieces)
    return {"duration_s": len(y) / SR,
            "windows": [{"start": round(s, 2), "probs": [round(float(v), 4) for v in p]}
                        for (s, _), p in zip(pieces, probs)]}


@app.get("/")
def site():
    return FileResponse(SITE)
