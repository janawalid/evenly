# Evenly: run the website with the real model

## 1. Get the model files from Kaggle
From the WavLM notebook (v2.0) Output tab download:
  wavlm_head_42.pt, wavlm_head_43.pt, wavlm_head_44.pt, wavlm_norm.npz
From the Whisper-small notebook (v6.0) Output tab download:
  whisper_head_42.pt, whisper_head_43.pt, whisper_head_44.pt, whisper_norm.npz
Put all eight in `backend/models/`. (Not whisper_emb.npy, it is not needed.)
The server uses 0.6 x Whisper + 0.4 x WavLM, the ensemble chosen on validation. With only the WavLM files it runs WavLM alone.

## 2. Install (once)
  cd backend
  python -m venv .venv
  .venv\Scripts\activate          (Windows)      or      source .venv/bin/activate   (Mac/Linux)
  pip install -r requirements.txt

## 3. Run
  uvicorn app:app --port 8000
The first start downloads WavLM and Whisper-small (about 1 GB in total) and needs Internet. Wait for "model ready".

## 4. Open
  http://localhost:8000
This address also lets the browser use your microphone.

## Test without the model
  Windows (cmd):   set STUB=1 && uvicorn app:app --port 8000
  Mac/Linux:       STUB=1 uvicorn app:app --port 8000
The website then gets random probabilities from the server. Use it to check the website only.

## What is where
  index.html      the website (works alone with mock data, or with the backend)
  backend/app.py  loads WavLM and the three heads, cuts audio into 3 s windows, returns probabilities

## Speed
Each 3-second window goes through both models. On a CPU this is slow, roughly 2 seconds per window in a rough test
(so about 3 to 4 minutes for a 5-minute recording). A GPU makes it much faster.
