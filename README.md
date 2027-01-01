# FiboTri-Tachkil: A Neural Diacritization Corrector and Phonological Assistance System for Arabic Dyslexic Learners

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8%20CPU%2FGPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![PVR Guarantee](https://img.shields.io/badge/PVR%20(00%20Violations)-0.00%25-success)](#42-formal-verification-and-runtime-profiling)

**🇫🇷 [Version française disponible dans README_fr.md](README_fr.md)**

**FiboTri-Tachkil** is an open-source, neuro-symbolic Arabic diacritization (*Tachkīl*) corrector and phonological scaffolding platform designed for **Arabic-speaking dyslexic learners**. It combines deep sequence modeling (**`FiboTriTransformer200`** and **`FiboTriNet200`**) with the algebraic invariants of **Al-Khalīl's Fibonacci automaton** (A_Omega, **hard penalty $-10^4$** on the 49 forbidden transitions), **exact Forward-Backward CRF-NLL** transition learning (T_eff = T + A_Omega), a 5-rule inter-word ***Alif Sandhi*** transducer, a **Levenshtein + CRF differential diagnostic engine**, **neural Arabic TTS** (`edge-tts` + offline fallback), and direct coupling with **Metarabia** (*'Ilm al-'Arūḍ*: 16 *Buḥūr*, 47 *Tafā'īl*, and 7,521 rhythmic signatures in **MySQL 8.0**).


## 1. Key Innovations

- **Guaranteed Zero Phonotactic Violations (`PVR = 0.00%`)**: Every decoded sequence satisfies Al-Khalīl's minimal 3-state automaton $(q_0, q_1, q_2)$ — strictly eliminating *Iltiqā' as-Sākinayn* (`'00'`) both intra-word and across inter-word *Hamzat al-Waṣl* / solar *Lām* boundaries.
- **Dyslexia-First Differential Diagnosis & 3 Adaptive Scaffolding Modes** (Page 1 of the web studio):
  - **Triple Levenshtein alignment**: Tripolar modal space $M$ (15 classes), Binary rhythmic skeleton $B$ (7 classes), and Letter sequence (*Ḥurūf*).
  - **4 clinical error clusters** driven by the CRF lattice severity index $\lambda(X, Y_{\text{user}}) = S(\hat{Y}_{\text{opt}}) - S(Y_{\text{user}}) \ge 0$ (and normalized $\tilde{\lambda} \in [0, 1]$):
    1. Vocalic omissions ($y_t^{(\text{user})} = \emptyset$),
    2. Polarity substitutions (*Fatḥa / Kasra / Ḍamma / Sukūn*),
    3. Gemination & prolongation deficits (*Shadda / Madd / Tanwīn*),
    4. Inter-word *Sandhi* breaks.
  - **Adaptive modes**:
    - **Mode 1** (*Level 3*): Full vocalization + Al-Khalīl syllabic coloring (`CV`, `CVC`, `CV0`, `CVN`, `CّV`, `φ`).
    - **Mode 2** (*Level 2*): Targeted display of high-$\lambda_t$ errors ($\ge 0.25$), Arabic homographs (`ARABIC_HOMOGRAPHS_LEXICON`), and *Sandhi* liaisons.
    - **Mode 3** (*Levels 0–1*): Autonomous unvocalized reading with word-by-word reveal + **disambiguated neural Arabic TTS** (`ar-SA` / `ar-EG` / `ar-MA`).
- **Dual Neuro-Symbolic Backbones + Metarab Coupling**:
  - **`FiboTriTransformer200`** (*10,565,536 params* in 12 layers; *5,826,976* in 6 layers; *2,180,384* in 4-layer Pre-LN CPU variant): `MultiScaleSyllabicCNN1D` ($k=3, 5$) front-end + `TransformerEncoder` + $\pi$-Gated dual head ($B \to M$) + `FibonacciConstrainedCRF`.
  - **`FiboTriNet200`** (*4,326,816 params*): Multi-scale 1D-CNN ($k=3, 5, 7$) + 2-layer BiLSTM (512D) + $\pi$-Gated dual head + `FibonacciConstrainedCRF` with exact **CRF-NLL** (`negative_log_likelihood`) learning `crf.transitions` under $A_\Omega$ (CPU-trainable PoC).
  - **Metarabia ('Ilm al-'Arūḍ)**: Exact surjective projection $\pi(Y_{\text{tri}}) \equiv \text{valeur\_rhythm}$ connecting vocalization directly to the 16 classical meters (*Buḥūr*), 47 feet (*Tafā'īl*), and 7,521 combinations stored in MySQL 8.0 (`metarab`).

---

## 2. Quick Start

### 2.1 Installation
```bash
git clone https://github.com/imadyn/EdTechArab.git
cd EdTechArab
```

**Ubuntu / Debian / Linux** *(uses a virtual environment to avoid PEP 668 `externally-managed-environment` errors on Ubuntu 23.04 / 24.04+)*:
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Recommended on CPU-only Linux machines (avoids downloading ~2.5 GB of CUDA wheels):
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```
*(If your Linux machine has an NVIDIA GPU, skip the `--index-url .../cpu` line so `pip install -r requirements.txt` installs CUDA-enabled PyTorch directly.)*

**Windows (PowerShell)**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional for offline ONNX Arabic TTS: install `piper-tts` and place an Arabic `*.onnx` model inside `data/tts_models/`.)*

### 2.2 Run the Hybrid Web Studio (Home Page + Laboratory Hub — FR / EN / AR)
```bash
# Pretrained checkpoints are already included in data/checkpoints/
# (fibotrinet200_poc.pt and fibotritransformer200_poc.pt) — run immediately:
python run_studio.py --host 127.0.0.1 --port 8000

# Optional: retrain or resume training using the *.resume.pt snapshots
python scripts/train_studio_checkpoints.py --resume

# Optional: exact CRF-NLL fine-tuning of crf.transitions
python scripts/train_studio_checkpoints.py --arch FiboTriNet200 --use-crf-nll --init-from-checkpoint data/checkpoints/fibotrinet200_poc.pt --epochs 2 --lr 3e-4 --lr-crf 5e-3
```
Open **`http://127.0.0.1:8000`**. The top-level navigation is streamlined into **2 main entries**:
1. **Dyslexia Corrector: Differential Diagnosis & Scaffolding** *(Default Home Page)*: differential diagnosis, accessibility toolbar (font size `A/A+/A++`, Dyslexia+ word spacing, warm cream anti-glare theme), live `FiboTriTransformer200` / `FiboTriNet200` selector, direct bridge to the Modal Lab & Metarab, 3 adaptive modes & Arabic TTS.
2. **FiboTri-Tachkil Laboratory** *(Hub opening the 5 scientific sub-tabs)*:
   - **1. Input Lab & Modal Inspector** ($\le 200$ letters): vocalization, tripolar modal ribbon $V=\{0,1,2,3,\phi\}$, Sandhi trace & 3-state automaton animation.
   - **2. Poetic Scansion — Metarabia (*'Ilm al-'Arūḍ*)**: Bayt scansion (*Ṣadr* + *'Ajuz*), *Tafā'īl* search, morpho-prosodic word analyzer & 16 *Buḥūr* referential.
   - **3. Corpus Manager & Al-Khalīl Filter**: MySQL dataset catalog, ingestion adjusted by data type, anti-`00` repair audit.
   - **4. Neuro-Symbolic Training Console**: composite loss hyperparameters ($\alpha, \beta, \gamma, \delta$) & architecture selector.
   - **5. Benchmark & Export**: verified published SOTA vs. measured PoC ablation, *Dys-Tashkeel Benchmark*, runtime profiling, state-space reduction ($R_n, u_n, T_n$ vs $13^n$) & LaTeX / CSV export.

### 2.3 Neural Execution Mode, Automatic Fallback & Checkpoints (`data/checkpoints/`)

- **Primary Neural Mode (`pytorch_active`)**: By default, the application runs using the pretrained PyTorch neural models in `data/checkpoints/` (`fibotrinet200_poc.pt` for `FiboTriNet200` and `fibotritransformer200_poc.pt` for `FiboTriTransformer200`) combined with constrained Viterbi-CRF decoding ($\mathbf{T} + A_\Omega$, `PVR = 0.00%`).
- **Automatic Fallback Mode (`heuristic_fallback`)**: If checkpoints are absent from `data/checkpoints/` (or PyTorch is unavailable), the application automatically switches to a symbolic/morpho-syntactic fallback method (`_infer_morphosyntactic_priors` + 5-rule *Alif Sandhi* + Fibonacci Viterbi-CRF $A_\Omega$), preserving `PVR = 0.00%`.
- **Role of files in `data/checkpoints/`**:
  - `fibotrinet200_poc.pt` & `fibotritransformer200_poc.pt`: Active pretrained neural checkpoints loaded automatically for runtime inference.
  - `fibotrinet200_poc.pt.resume.pt` & `fibotritransformer200_poc.pt.resume.pt`: Full training state snapshots (model + optimizer/scheduler states) reserved exclusively for **retraining / resuming training** (`python scripts/train_studio_checkpoints.py --resume`); not loaded at inference time.
  - `fibotrinet200_pre_crf_nll.pt`: Reference pre-CRF-NLL checkpoint backup for ablation / fine-tuning (`--init-from-checkpoint`).

### 2.4 MySQL 8.0 Installation with Docker (Optional — Recommended for Persistence)

The repository includes a ready-to-use `docker-compose.yml` for **MySQL 8.0** configured with `utf8mb4` / `utf8mb4_bin` (required for Arabic *Tachkīl* diacritics) and a persistent volume (`fibotri_mysql_data`):

```bash
# Start MySQL 8.0 in the background
docker compose up -d mysql

# Check container health
docker compose ps
```

- **Automatic schema & seeding**: Running `python run_studio.py` automatically creates and seeds the live `metarab` schema via `backend/db/repository.py` (`init_db()`). You can also initialize it manually:
  ```bash
  python -c "from backend.db.repository import init_db; init_db()"
  ```
- **Custom configuration / port conflict**: Copy `.env.example` to `.env` to override credentials or port (e.g., set `MYSQL_PORT=3307` if port `3306` is already occupied locally by WAMP/XAMPP/MySQL):
  ```bash
  cp .env.example .env
  ```
  Remember to pass the same `MYSQL_PORT` environment variable to Python if changed from `3306`.
- **Stop / reset**:
  ```bash
  docker compose down      # Stop container (keeps data volume)
  docker compose down -v   # Stop container and delete data volume
  ```
- **Automatic fallback**: If Docker/MySQL is stopped or unreachable, `backend/db/repository.py` transparently falls back to the embedded SQLite mirror (`data/metarab_fibotri_mysql.db`).

---

## 3. Repository Structure

```text
FiboTriTachkil/
├── run_studio.py                          # Standalone HTTP server & CLI demo
├── requirements.txt                       # Core, PyTorch, NumPy, FastAPI, MySQL, edge-tts dependencies
├── docker-compose.yml                     # Optional MySQL 8.0 Docker service (utf8mb4_bin)
├── .env.example                           # Sample MySQL 8.0 environment variables
├── LICENSE                                # MIT License
├── .gitignore                             # Excludes datasets, caches & local DBs (tracks data/checkpoints/*.pt)
├── .gitattributes                         # Consistent LF line endings & binary handling
├── README.md                              # English documentation (aligned with paper Section 4)
├── README_fr.md                           # French documentation
├── backend/
│   ├── core/
│   │   ├── algebra.py                     # B/M algebra, π projection, (q0,q1,q2) automaton, Sandhi
│   │   ├── model_torch.py                 # FiboTriTransformer200, FiboTriNet200, FibonacciConstrainedCRF & exact CRF-NLL
│   │   ├── diagnostic_scaffolding.py      # Levenshtein, 4 dyslexia clusters, 3 adaptive modes, homographs
│   │   ├── arabic_tts.py                  # Hybrid Arabic TTS (edge-tts + SHA-256 cache + Piper/SAPI)
│   │   ├── live_trainer.py                # Real-time CPU PyTorch trainer (MySQL / Tashkeela / upload, optional --use-crf-nll)
│   │   ├── metarab_prosody.py             # Hybrid 'Arūḍ engine (16 Buḥūr, 47 Tafā'īl, 7,521 signatures)
│   │   ├── metarab_data.json              # Referential extracted from metarab.sql
│   │   ├── benchmark.py                   # Verified SOTA comparison, JSON loaders & LaTeX/CSV export
│   │   └── i18n.py                        # Multilingual dictionaries (FR / EN / AR)
│   ├── db/
│   │   └── repository.py                  # MySQL 8.0 persistence layer + embedded mirror
│   └── api/
│       └── server.py                      # REST API (FastAPI + stdlib HTTP fallback)
├── database/
│   └── schema_mysql_hybrid.sql            # Unified MySQL 8.0 schema (InnoDB / utf8mb4_bin)
├── docker/
│   └── mysql/
│       └── init/
│           └── 01_init_metarab.sql        # Docker init script ensuring utf8mb4 / utf8mb4_bin
├── data/
│   └── checkpoints/                       # Tracked PyTorch checkpoints (standard Git)
│       ├── fibotrinet200_poc.pt           # Active inference checkpoint (FiboTriNet200 + CRF-NLL)
│       ├── fibotrinet200_poc.pt.resume.pt # Full training state snapshot for retraining (--resume)
│       ├── fibotrinet200_pre_crf_nll.pt   # Reference pre-CRF-NLL backup (--init-from-checkpoint)
│       ├── fibotritransformer200_poc.pt   # Active inference checkpoint (FiboTriTransformer200 4L Pre-LN)
│       └── fibotritransformer200_poc.pt.resume.pt # Full training state snapshot for retraining (--resume)
├── frontend/
│   ├── index.html                         # FR/EN/AR studio (Home: Dyslexia Corrector + Lab hub)
│   └── images/                            # Metarab logos & emblems
├── scripts/
│   ├── download_hf_dataset.py             # Downloads optional Hugging Face Arabic diacritization dataset
│   ├── train_studio_checkpoints.py        # Trains & saves live PyTorch studio checkpoints (*.pt, optional --use-crf-nll)
│   ├── profile_runtime_latency.py         # Section 4.2: 100-request API latency profiler
│   ├── train_poc_ablation.py              # Section 4.3 / Table 2: PyTorch FiboTriNet200 PoC ablation
│   └── run_dys_tashkeel_benchmark.py      # Section 4.4 / Table 3: Dys-Tashkeel Benchmark
├── docs/
│   ├── FiboTri_Tachkil_Dyslexia_LNNS_EN_CRF_NLL.docx # Updated Springer LNNS manuscript (CRF-NLL + DER/WER tables)
│   ├── figures/
│   │   ├── Fig2_FiboTri_Tachkil_4Tier_Architecture.png # 300 DPI four-tier architecture diagram
│   │   └── Fig2_FiboTri_Tachkil_4Tier_Architecture.svg # Vector SVG source
│   ├── benchmarks/
│   │   ├── runtime_profiling_results.json # Exact Section 4.2 measured metrics
│   │   ├── poc_ablation_results.json      # Exact Table 2 measured metrics
│   │   ├── studio_checkpoints_results.json # Extended CPU checkpoints & unseen test.txt scores
│   │   └── dys_tashkeel_results.json      # Exact Table 3 measured metrics
│   ├── TECHNICAL_DOCUMENTATION.md
│   └── articles/                          # Foundational Articles 1 & 2 PDFs
└── tests/
    └── test_fibotri_poc.py                # 22 unit, integration, PyTorch, CRF-NLL, TTS, training, benchmark & HTTP tests
```

---

## 4. Software Implementation and Proof-of-Concept Evaluation

This section mirrors **Section 4** of the accompanying paper (*"A Neural Diacritization Corrector and Phonological Assistance System for Arabic Dyslexic Learners: A Neuro-Symbolic Approach Based on FiboTri-Tachkil"*). All reported numbers are empirically measured and saved verbatim in `docs/benchmarks/`.

### 4.1 Four-Tier Open-Source Architecture

![FiboTri-Tachkil Four-Tier Software Architecture](docs/figures/Fig2_FiboTri_Tachkil_4Tier_Architecture.png)

*Fig. 2. Compact four-tier software architecture of the FiboTri-Tachkil platform ([vector SVG](docs/figures/Fig2_FiboTri_Tachkil_4Tier_Architecture.svg)): Presentation Tier, API Gateway Tier, Application Tier, and compact Data Tier.*

1. **Tier 1 — Presentation Tier (*User Interface*, `frontend/index.html`)**: Multilingual **Desktop Web Client** and responsive **Mobile / Tablet Client** (FR/EN/AR) featuring the **Dyslexia Corrector Home Page** (Modes 1–3, reading-comfort controls, disambiguated Arabic TTS) and the **FiboTri-Tachkil Laboratory** hub hosting the 5 scientific sub-modules.
2. **Tier 2 — API Gateway Tier (*API / Caching / Security*, `backend/api/server.py`, `run_studio.py`)**: FastAPI REST gateway (with stdlib `ThreadingHTTPServer` fallback) enforcing sequence window bounding ($N_{\max} \le 200$), validation, rate-limiting, SHA-256 TTS & model caching, and asynchronous dispatch (**LB / Dispatch**: `Uvicorn` / `ThreadPool`) across stateless endpoints:

   | Method & Endpoint | Purpose |
   |---|---|
   | `GET /api/v1/health` | Service status, max window (`N_max = 200`), languages (`fr`, `en`, `ar`), active neural engines |
   | `GET /api/v1/models/status` | Live PyTorch checkpoint status for `FiboTriTransformer200` and `FiboTriNet200` |
   | `GET /api/v1/models/crf-transitions` | Inspect learned $15 \times 15$ `crf.transitions` matrix & effective $\mathbf{T} + A_\Omega$ heatmap |
   | `POST /api/v1/vocalize` | Bounded vocalization (live PyTorch via `force_neural` / auto-detection + CRF $A_\Omega$) |
   | `POST /api/v1/segment` | Smart word-boundary segmentation ($\le 200$ active Arabic letters) |
   | `POST /api/v1/diagnostic/scaffold` | Differential Levenshtein + CRF $\lambda$ ($\tilde{\lambda}$) + 3 adaptive scaffolding modes |
   | `GET /api/v1/tts/status` | Live status of `edge_tts`, `piper_offline`, and `windows_sapi_ar` |
   | `POST /api/v1/tts/synthesize` | Disambiguated Arabic audio (`audio/mpeg` or `audio/wav`) with SHA-256 disk cache |
   | `GET /api/v1/corpus/list` | Paginated MySQL corpus samples (`?page=1&page_size=10&dataset_id=...`) |
   | `POST /api/v1/train/pytorch/start` | Launch real CPU PyTorch training (`mysql_metarab`, `tashkeela_local`, `custom_upload`) |
   | `GET /api/v1/train/pytorch/status` | Live progress, epoch metrics, logs & saved checkpoint state |
   | `POST /api/v1/train/pytorch/stop` | Graceful stop after current batch + Viterbi-CRF final eval |
   | `GET /api/v1/benchmark/summary` | Verified SOTA vs. measured PoC ablation, *Dys-Tashkeel*, runtime profiling, LaTeX & CSV |
   | `POST /api/v1/metarab/analyse-bayt` | Hybrid Bayt scansion (*Ṣadr* + *'Ajuz* → *Baḥr* & *Tafā'īl*) |
   | `POST /api/v1/metarab/search-tafail` | Meter identification from 4 / 6 / 8 prosodic feet |
   | `GET /api/v1/metarab/analyser-mot` | Al-Khalīl × FiboTri morpho-prosodic word analysis |

3. **Tier 3 — Application Tier (*Business Logic & Inference*, `backend/core/`)**: Encapsulates three decoupled service blocks:
   - **1. Neuro-Symbolic Engine** (`algebra.py`, `model_torch.py`): *Alif Sandhi* transducer, Fibonacci algebra & $\pi$-projection, `FiboTriNet200` / `FiboTriTransformer200`, and constrained Viterbi-CRF decoding over $\mathbf{T} + A_\Omega$ (`PVR = 0.00%`).
   - **2. Remediation & Prosody** (`diagnostic_scaffolding.py`, `arabic_tts.py`, `metarab_prosody.py`): Triple Levenshtein alignment & CRF severity index $\lambda$, adaptive scaffolding (Modes 1–3) with disambiguated Arabic TTS, and Metarab prosodic scansion (*'Ilm al-'Arūḍ*).
   - **3. Training & Benchmark** (`live_trainer.py`, `benchmark.py`): Live PyTorch CPU/GPU trainer (CE / exact CRF-NLL), automatic unseen `test.txt` evaluation, and verified SOTA LaTeX/CSV export.
4. **Tier 4 — Data Tier (*Compact Persistence*, `database/schema_mysql_hybrid.sql`, `backend/db/repository.py`, `data/`)**: Consolidates **MySQL 8.0** (`InnoDB` / `utf8mb4_bin` for Metarab referentials `ref_bahr`, `ref_rhythm`, `bahr_combine_bis`, neuro-symbolic corpora, training logs, and learner scansion records) with the local file store (`.pt` model checkpoints, cached corpora, and SHA-256 Arabic TTS audio).

### 4.2 Formal Verification and Runtime Profiling

Run the automated test suite and 100-request API profiler:

```bash
python -m unittest discover -s tests -v
python scripts/profile_runtime_latency.py --url http://127.0.0.1:8000 --num-requests 100 --warmup 5
```

- **Automated Verification (`tests/test_fibotri_poc.py`)**: **22 / 22 tests passed** (covering combinatorial recurrences $u_n, R_n, T_n$, surjective projection $\pi$, mask $A_\Omega$, 5-rule *Sandhi*, live PyTorch `FiboTriTransformer200` forward pass, `test_crf_nll_gradient_and_learned_transitions`, `test_cpu_training_optimizations_preln_and_packed_bilstm`, `test_live_pytorch_manual_training_api_and_ui`, `test_neural_checkpoints_status_and_live_inference`, `test_benchmark_sota_sources_and_measured_poc_ablation`, corpus pagination, 4-category dyslexia classification, hybrid Arabic TTS cascade, Metarab *Buḥūr* scansion, MySQL persistence, and live HTTP routes).
- **Runtime Profiling** (`docs/benchmarks/runtime_profiling_results.json`, 100 real bounded MSA segments from Fadel et al. 2019 / Tashkeela `test.txt`, live `pytorch_active` inference with **`FiboTriTransformer200`**, **7,238 active letters**, mean **72.38 letters/segment**, CPU):
  - **Mean end-to-end HTTP latency**: **`46.69 ms / segment`** (median `41.29 ms`, p95 `82.38 ms`, throughput **`21.42 segments/s`**).
  - **Mean server-side inference latency**: **`37.06 ms / segment`** (median `33.35 ms`).
  - **Phonotactic Violation Rate (PVR)**: **`0.00%`** (**0** violations across all 7,238 active letters).
  - *Comparison with live `FiboTriNet200` (`4.33M`, `7,246` letters, `pytorch_active`)*: **`61.98 ms`** server / **`71.03 ms`** E2E HTTP (`14.08 segments/s`, p95 `113.36 ms`, `PVR = 0.00%`). *(Earlier pre-checkpoint symbolic-only baseline: `2.90 ms` server / `14.22 ms` E2E HTTP, `70.31 seg/s`.)*

### 4.3 Proof-of-Concept Neural Ablation (Table 2)

Reproduce the real PyTorch ablation on CPU (or scale to GPU on Google Colab / Kaggle T4):

```bash
# CPU PoC run (used for Table 2 below)
python scripts/train_poc_ablation.py --num-segments 5000 --epochs 3 --batch-size 32 --lr 0.002 --seed 42

# Scaling example on Colab / Kaggle T4 GPU
python scripts/train_poc_ablation.py --num-segments 10000 --epochs 12 --batch-size 64 --device cuda
```

Evaluated with `FiboTriNet200` (**4,326,816 parameters**, PyTorch `2.8.0+cpu`) on **5,000 curated Fibonacci-valid MSA segments** ($15 \le L \le 140$) from Fadel et al. (2019) / Tashkeela (`train=4,000`, `val=500`, `test=500` — `26,890` tokens / `6,804` words, seed `42`):

| Configuration | DER (%) | DER excl. $\varphi$ (%) | WER (%) | PVR (%) | Violations | Latency (ms/seg) |
|---|---:|---:|---:|---:|---:|---:|
| Unconstrained Softmax ($\mathcal{L}_{\text{CE}}$) | 11.79 | 13.76 | 31.76 | 0.30 | 68 | 29.88 |
| Soft-Constrained ($+ \mathcal{L}_{\text{Fibo}} + D_{\text{KL}}$) | 14.27 | 16.70 | 38.45 | 0.16 | 37 | 29.50 |
| **Full FiboTri-Tachkil ($+$ Viterbi-CRF $A_\Omega$)** | **14.24** | **16.67** | **38.37** | **0.00** | **0** | **35.82** |

*Note on PoC convergence*: Under a 3-epoch CPU budget, the 4-term composite loss ($\alpha=1.0, \beta=0.4, \gamma=0.3, \delta=0.5$) trades early accuracy for regularization, halving soft PVR (`0.30% → 0.16%`). Applying the hard **Viterbi-CRF $A_\Omega$** decoder then eliminates all remaining violations (**`0.00%`**, 0/26,890 tokens) while slightly improving both DER (`14.27% → 14.24%`) and WER (`38.45% → 38.37%`) at only `+6.32 ms/seg` CPU overhead. Raw logs: [`docs/benchmarks/poc_ablation_results.json`](docs/benchmarks/poc_ablation_results.json).

**Extended CPU Scaling on 200 Unseen `test.txt` Segments (`10,726` tokens / `2,660` words)** — applying Pre-LN (`norm_first=True`), `pack_padded_sequence`, 2-phase loss curriculum, Warmup + Cosine LR, and label smoothing (`0.05`) on CPU only ([`docs/benchmarks/studio_checkpoints_results.json`](docs/benchmarks/studio_checkpoints_results.json)):

| Active Studio Model (Viterbi-CRF $A_\Omega$) | Params | Train Segs | DER w/ CE (%) | DER w/o CE (%) | WER w/ CE (%) | WER w/o CE (%) | PVR (%) | Latency (ms/seg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FiboTriTransformer200`** (4L Pre-LN + CRF-NLL, 3 ep.) | 2.18M | 13,658 | 9.33 | 6.74 | 27.86 | 15.71 | **0.00** | 21.60 |
| `FiboTriNet200` (CE + $A_\Omega$ mask only) | 4.33M | 13,658 | 6.19 | 5.24 | 18.23 | 11.92 | **0.00** | 25.20 |
| `FiboTriNet200` + CRF-NLL ($\mathbf{T} = 0$, mask $A_\Omega$ only) | 4.33M | 12,366 | 6.00 | 5.01 | 17.71 | 11.24 | **0.00** | 23.70 |
| `FiboTriNet200` + Exact CRF-NLL (2 ep., learned $\mathbf{T} + A_\Omega$) | 4.33M | 12,366 | 5.97 | 4.98 | 17.41 | 11.13 | **0.00** | 25.40 |
| `FiboTriNet200` + Exact CRF-NLL (5 ep., learned $\mathbf{T} + A_\Omega$) | 4.33M | 13,658 | 4.78 | 3.98 | 13.95 | 8.91 | **0.00** | 29.10 |
| `FiboTriNet200` Scaled Chunked (+6 ep., 27,019 segs, $\mathbf{T} + A_\Omega$) | 4.33M | 27,019 | 3.78 | 3.05 | 11.02 | 6.54 | **0.00** | 30.70 |
| **`FiboTriNet200` Scaled + Exact CRF-NLL (+2 ep., 27,019 segs, $\mathbf{T} + A_\Omega$)** | **4.33M** | **27,019** | **3.67** | **2.94** | **10.56** | **6.32** | **0.00** | **42.30** |

*Latest validation split (`val.txt`, 1,334 chunked segs)*: **`FiboTriNet200` (27,019 segs, +2 ep. exact CRF-NLL)** reaches **`val_DER = 3.70% / val_WER = 10.75%`** (`PVR = 0.00%`), where Viterbi-CRF ($\mathbf{T} + A_\Omega$) improves over raw argmax (`3.82% / 11.43%`, `PVR = 0.15%`) by **`−0.12 pt DER / −0.68 pt WER`** (`crf.transitions` active stats: `min = −10.74, max = +1.34, mean = −0.94`), and **`FiboTriTransformer200` (4L Pre-LN, 3 ep., CRF-NLL, 719 val segs)** reaches **`val_DER = 9.16% / val_WER = 26.85%`** (`PVR = 0.00%`). Sequence-level CRF-NLL optimizes $\mathcal{L}_{\text{CRF}}^{(\text{tri})}(\theta, \mathbf{T}) = \frac{1}{|I|}[\log Z(X; \theta, \mathbf{T}, A_\Omega) - S(X, Y_{\text{tri}}; \theta, \mathbf{T}, A_\Omega)]$ with $\mathbf{T}_{\text{eff}} = \mathbf{T} + A_\Omega$, $\delta = 0$, and dual AdamW parameter groups (`lr_net = 3e-4`, `lr_crf = 5e-3`). Enabling automatic word-boundary chunking ($\le 140$ letters) unlocked **27,019 training / 1,334 validation segments** with zero leakage; on the 200 unseen `test.txt` segments, `FiboTriNet200` reaches **`3.67%` DER (`2.94%` w/o CE)** and **`10.56%` WER (`6.32%` w/o CE)**—outperforming **Shakkala (2017)** on DER w/ CE (`3.67%` vs `3.73%`), WER w/ CE (`10.56%` vs `11.19%`), and WER w/o CE (`6.32%` vs `6.53%`) on CPU alone while strictly guaranteeing **`0.00%` PVR**.

### 4.4 Differential Diagnostic Evaluation — *Dys-Tashkeel Benchmark* (Table 3)

Reproduce the synthetic clinical perturbation benchmark:

```bash
python scripts/run_dys_tashkeel_benchmark.py --num-sentences 300 --seed 42
```

Evaluated over **300 clean gold-standard MSA sentences** (**1,199 perturbed instances**) from Fadel et al. (2019) / Tashkeela (`test.txt` + `val.txt`, seed `42`):

| Dyslexia Error Category | Precision (%) | Recall (%) | F1-Score (%) | Mean Severity $\mu(\lambda)$ ($\Delta S$) | Mean Local $\Delta s_t$ | Mean Norm. $\bar{\tilde{\lambda}}$ |
|---|---:|---:|---:|---:|---:|---:|
| Vocalic Omissions ($y_t^{(\text{user})} = \emptyset$) | 100.00 | 94.33 | 97.08 | 7,404.92 | 251.25 | 0.6234 |
| Polarity Substitutions | 100.00 | 93.33 | 96.55 | 2.12 | 2.27 | 0.0098 |
| Gemination & Prolongation Deficits | 100.00 | 91.64 | 95.64 | 4.14 | 4.50 | 0.0193 |
| Inter-Word *Sandhi* Breaks | 99.01 | 100.00 | 99.50 | 13,971.15 | 10.34 | 1.0000 |
| **Macro Average** | **99.75** | **94.83** | **97.19** | **5,345.58** | — | — |

The severity index $\lambda$ cleanly separates benign modal/gemination errors (`2.12` and `4.14`, normalized $\bar{\tilde{\lambda}} < 0.02$) from structurally disruptive vocalic omissions (`7,404.92`, $\bar{\tilde{\lambda}} = 0.6234$) and inter-word *Sandhi* breaks triggering the hard $-10^4$ automaton constraint (`13,971.15`, $\bar{\tilde{\lambda}} = 1.0000$). Raw logs: [`docs/benchmarks/dys_tashkeel_results.json`](docs/benchmarks/dys_tashkeel_results.json).

### 4.5 Verified SOTA Literature Comparison (Benchmark & Exports)

To ensure strict scientific transparency, the **Benchmark & Export** view (`GET /api/v1/benchmark/summary`) strictly separates **verified published SOTA** (trained on full Tashkeela, ~55k GPU lines, *including « no diacritic »* convention) from our **locally measured PoC ablation** (Table 2, 5,000 segments, 3 CPU epochs). Metrics not reported by original authors (notably PVR `'00'` and latency) are explicitly marked **`N/R`**:

| Model | DER w/ CE | DER w/o CE | WER w/ CE | WER w/o CE | PVR (`00`) / Lat. | Verified Source & Scope |
|---|---:|---:|---:|---:|---:|---|
| **Shakkala** (Barqawi & Zerrouki, 2017) | 3.73% | 2.88% | 11.19% | 6.53% | N/R | [Fadel et al., WAT 2019 (Table 6)](https://aclanthology.org/D19-5224/) — *Fadel Tashkeela* |
| **BNG-RNN** (Fadel et al., 2019b) | 1.78% | 1.39% | 5.38% | 3.04% | N/R | [Fadel et al., WAT 2019 (Table 6)](https://aclanthology.org/D19-5224/) — *Fadel Tashkeela* |
| **D³** (AlKhamissi et al., 2020) | 1.83% | 1.48% | 5.34% | 3.11% | N/R | [arXiv:2011.00538](https://arxiv.org/abs/2011.00538) (Table 2, `0% hints`) — *Fadel Tashkeela* |
| **PTCAD** (Skiredj & Berrada, 2024) | 1.13% | N/R | 4.27% | N/R | N/R | [arXiv:2401.04848](https://arxiv.org/abs/2401.04848) (Table 9) — *Fadel Tashkeela* |
| **SUKOUN** (Kharsa et al., 2024) | 1.16% | 0.96% | 3.34% | 1.96% | N/R | [ESWA 2024](https://doi.org/10.1016/j.eswa.2024.123416) (Fadel split via Aldallal et al., 2025 Table 6) |
| **Sadeed** (Aldallal et al., 2025) | 1.68% | 0.79% | 4.49% | 1.83% | N/R | [arXiv:2504.21635](https://arxiv.org/abs/2504.21635) (Table 6, *Fadel original*; `1.24%/2.94%` corrected) |
| **AraBERT** (Zubeiri, Souri & El Mohajir, 2025) | 0.81% | N/R | N/R | N/R | N/R | [IJ-AI 14(1), 702–711](https://doi.org/10.11591/ijai.v14.i1.pp702-711) (distinct protocol, Acc. `98.15%`, Bi-LSTM `1.02%`) |

All tables above (plus Table 2, Table 3, and Section 4.2 runtime profiling) are loaded dynamically from `docs/benchmarks/*.json`, displayed under **FiboTri-Tachkil Laboratory → 5. Benchmark & Export**, and exportable in publication-ready **LaTeX (`booktabs`)** and **CSV**.

---

## 5. Arabic TTS Pipeline

The hybrid cascade in [`backend/core/arabic_tts.py`](backend/core/arabic_tts.py) preserves Arabic *ḥarakāt*, *Shadda* (canonically reordered as `Consonant + U+0651 + Vowel`), and hemistich pauses:
1. **Option A (default, active)**: `edge-tts` neural voices (`ar-SA-HamedNeural`, `ar-SA-ZariyahNeural`, `ar-EG-SalmaNeural`, `ar-EG-ShakirNeural`, `ar-MA-JamalNeural`, `ar-MA-MounaNeural`) with deterministic **SHA-256 disk caching** (`data/tts_cache/`).
2. **Option B (offline)**: Auto-detects `piper-tts` (`*.onnx` placed in `data/tts_models/` or `FIBOTRI_PIPER_MODEL`) and installed Windows SAPI `ar-*` voices.
3. **Browser fallback**: Structured HTTP `503` triggers `window.speechSynthesis` client-side.

---

## 6. Preparing Datasets (Not Committed to Git)

The Fadel et al. (2019) / Tashkeela splits used by the benchmark scripts are excluded via `.gitignore`. Download them into `data/tashkeela/`:

```bash
mkdir -p data/tashkeela
curl -sSL -o data/tashkeela/train.txt https://raw.githubusercontent.com/AliOsm/arabic-text-diacritization/master/dataset/train.txt
curl -sSL -o data/tashkeela/val.txt   https://raw.githubusercontent.com/AliOsm/arabic-text-diacritization/master/dataset/val.txt
curl -sSL -o data/tashkeela/test.txt  https://raw.githubusercontent.com/AliOsm/arabic-text-diacritization/master/dataset/test.txt
```

---


