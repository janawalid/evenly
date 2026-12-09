<p align="center">
  <a href="https://janawalid.github.io/evenly/">
    <img src="docs/logo.svg" width="72" alt="Evenly logo">
  </a>
</p>

<h1 align="center">Evenly</h1>

<p align="center">
  Stuttering pattern detection from speech, with a small web app around it.<br>
  <a href="https://janawalid.github.io/evenly/"><a href="#results">Results</a>
  &nbsp;·&nbsp; <a href="#run-it">Run it locally</a>
</p>

<p align="center">
  <a href="https://janawalid.github.io/evenly/">
    <img src="https://img.shields.io/badge/Try%20the%20live%20demo-1b5fae?style=for-the-badge" alt="Try the live demo">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10--3.12-blue" alt="Python 3.10 to 3.12">
  <img src="https://img.shields.io/badge/PyTorch-WavLM%20%2B%20Whisper-ee4c2c" alt="PyTorch, WavLM and Whisper">
  <img src="https://img.shields.io/badge/FastAPI-backend-009688" alt="FastAPI">
  <img src="https://img.shields.io/badge/test%20macro--F1-0.635-1b5fae" alt="Test macro-F1 0.635">
</p>

<p align="center">
  <a href="https://janawalid.github.io/evenly/">
    <img src="docs/landing.png" alt="Evenly landing page" width="760">
  </a>
</p>
<p align="center"><sub>Click the screenshot to open the live demo (sample data).</sub></p>


Evenly takes a recording of someone talking, cuts it into 3-second pieces and labels each piece as fluent or as one of five stuttering types: block, prolongation, sound repetition, word repetition and interjection. The report shows where in the recording each pattern appears, how often, and which moments are worth reviewing with a speech therapist.

It started as a deep learning course project. It is a demo, not a medical device, and it does not diagnose anything.

## Results

All models use the same split of SEP-28k, grouped by podcast episode so that no episode appears in two sets. The metric is macro-F1, the average of the six per-class F1 scores, because about half of the clips are fluent and plain accuracy would hide failures on the rare classes. Single models are the mean of three seeds (42, 43, 44) with the standard deviation.

| Model | Validation | Test |
|---|---|---|
| MFCC statistics + SVM | 0.298 | 0.309 |
| MFCC statistics + gradient boosting | 0.269 ± 0.008 | 0.293 ± 0.003 |
| MFCC statistics + random forest | 0.127 | 0.128 |
| StutterCNN (built from scratch) | 0.400 ± 0.005 | 0.412 ± 0.008 |
| StutterCNN with noise filter | 0.407 ± 0.002 | 0.416 ± 0.014 |
| Frozen WavLM + small classifier | 0.577 ± 0.004 | 0.581 ± 0.005 |
| Frozen Whisper-small encoder + classifier | 0.618 ± 0.004 | 0.602 ± 0.005 |
| Frozen Whisper-medium encoder + classifier | 0.626 ± 0.003 | not run |
| **WavLM + Whisper-small ensemble (used by the app)** | **0.641** | **0.635** |

The ensemble weight (0.6 on Whisper) was chosen on validation. The test set was then scored once with that weight fixed: macro-F1 0.635, accuracy 0.728. The close match with the validation score (0.641) suggests the selection did not inflate the result much. The ensemble beats both of its parts on the test set (3-seed averages: Whisper-small 0.610, WavLM 0.590).

Per class on the test set (4,307 clips):

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| Fluent | 0.841 | 0.802 | 0.821 | 2,176 |
| Interjection | 0.824 | 0.793 | 0.808 | 845 |
| Word repetition | 0.672 | 0.749 | 0.709 | 331 |
| Prolongation | 0.562 | 0.595 | 0.578 | 311 |
| Sound repetition | 0.532 | 0.564 | 0.548 | 250 |
| Block | 0.322 | 0.371 | 0.344 | 394 |

Blocks are the hard case: a silent tense pause looks a lot like fluent speech, and 127 of the 394 test blocks were labelled fluent.

### What I tried that did not help

- **Noise filtering.** Spectral gating at strength 0.5 changed the CNN's score by less than the spread between seeds.
- **SpecAugment** on the CNN gave +0.008 on a single run, below the threshold I had set in advance.
- **Rebalancing.** Cutting the fluent class to the size of the largest other class, with and without augmenting the rare classes, scored 0.563 and 0.572 against 0.577 for plain class weights.
- **Ensembling the CNN with WavLM** gave nothing over WavLM alone.
- **Whisper-medium** was +0.008 over Whisper-small, below my 0.01 margin, and much slower, so I kept small.

What did help: swapping BatchNorm for GroupNorm (steadier validation scores), a lower learning rate with more patience, moving from a CNN trained from scratch to pretrained speech models, and averaging WavLM with Whisper.

## How it works

![Architecture](docs/architecture.png)

1. The browser records or loads audio and converts it to 16 kHz mono WAV.
2. The server cuts it into 3-second windows, the clip length the models were trained on.
3. Each window goes through a frozen WavLM and a frozen Whisper-small encoder. For every hidden layer, the mean and standard deviation over time are kept.
4. A small classifier head (learned layer weights, one hidden layer) turns those features into six probabilities. Three heads per model, trained with different seeds, are averaged.
5. The two models' probabilities are mixed, 0.6 Whisper and 0.4 WavLM, and the page builds the timeline from them.

The CNN is a separate experiment, not part of the app: four convolution blocks (32, 64, 128, 256 channels) with GroupNorm, global average pooling, 389,862 parameters, trained on 64 × 301 log-mel spectrograms.

## Screens

| | |
|---|---|
| ![Landing page](docs/landing.png) | ![Recording](docs/record.png) |
| ![Past sessions](docs/history.png) | |

## Run it

You need Python 3.10 to 3.12 and about 1 GB of free disk space for the model downloads.

```
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Open http://localhost:8000. The first start downloads WavLM and Whisper-small from Hugging Face. Browsers only allow microphone access on localhost or https, so use that address, not the HTML file.

The trained classifier heads are in `backend/models/`. Without the server, `index.html` opens in demo mode with sample data, which is clearly marked on the page.

On a CPU, analysis takes roughly 2 seconds per 3-second window, so a 5-minute recording takes several minutes. A GPU is much faster. `STUB=1 uvicorn app:app` runs the server with random probabilities for testing the interface only.

## Repository layout

```
index.html              the web app (plain HTML, CSS and JavaScript)
backend/app.py          FastAPI server: windowing, embeddings, classifier heads, ensemble
backend/models/         trained heads and normalisation statistics (a few MB)
docs/                   screenshots, logo and the architecture figure
```

## Limitations

- The model reads 3 seconds at a time and gives each piece one label, so two stuttering types in one piece show up as one.
- It was trained on podcast speech from SEP-28k, with clips marked as music or no speech removed. A different microphone or room can raise the number of flagged pieces.
- The split separates episodes, not speakers, so scores for people it has never heard are probably lower.
- Block is the hardest class: about 0.34 F1 on the test set.
- Clips with ties between stuttering types, 11.8% of the data, were dropped, which makes the task easier than real speech.
- Three seeds and one split give a rough picture, not a significance test.

## Data and references

- Lea, C. et al. 2021. SEP-28k: A Dataset for Stuttering Event Detection from Podcasts with People Who Stutter.
- Chen, S. et al. 2022. WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.
- Radford, A. et al. 2022. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper).

The dataset's audio is not included in this repository. Check the SEP-28k license before using it.
