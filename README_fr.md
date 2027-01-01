# FiboTri-Tachkil : Correcteur Neural de Vocalisation et Système d'Assistance Phonologique pour Apprenants Arabes Dyslexiques

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8%20CPU%2FGPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![Garantie PVR](https://img.shields.io/badge/PVR%20(Violations%2000)-0.00%25-success)](#42-vérification-formelle-et-profilage-temps-réel)

**🇬🇧 [English version available in README.md](README.md)**

**FiboTri-Tachkil** est une plateforme open-source neuro-symbolique de vocalisation automatique arabe (*Tachkīl*) et d'échafaudage phonologique orientée vers les **apprenants arabophones dyslexiques**. Elle associe des modèles profonds séquentiels (**`FiboTriTransformer200`** et **`FiboTriNet200`**) aux invariants algébriques de **l'automate de Fibonacci d'Al-Khalīl** ($A_\Omega$, **pénalité dure $-10^4$** sur les 49 transitions interdites), un apprentissage **CRF-NLL exact** par Forward-Backward ($\mathbf{T}_{\text{eff}} = \mathbf{T} + A_\Omega$), un transducteur contextuel ***Alif Sandhi*** en 5 règles, un **moteur de diagnostic différentiel Levenshtein + CRF**, une **synthèse vocale TTS arabe neuronale** (`edge-tts` + cache + repli hors-ligne) et un couplage direct avec **Metarab** (*'Ilm al-'Arūḍ* : 16 *Buḥūr*, 47 *Tafā'īl*, 7 521 signatures rythmiques sous **MySQL 8.0**).

**Références fondatrices & manuscrit mis à jour :**
- [Rhythms of Arabic words and Fibonacci words (Benkoudad, Azizi & El Amrani, 2021)](docs/articles/Arab_Fibo_Article_1.pdf)
- [From the Fibonacci Sequence to Tripolar Modal Logic (Kharbach, Benkoudad & Kaddari, 2026)](docs/articles/Arab_Fibo_Article_2.pdf)
- [Manuscrit associé (mis à jour avec CRF-NLL exact & tableaux DER/WER)](docs/FiboTri_Tachkil_Dyslexia_LNNS_EN_CRF_NLL.docx)

---

## 1. Apports Principaux

- **Garantie stricte sans violation phonotactique (`PVR = 0,00 %`)** : toute séquence décodée respecte l'automate minimal à 3 états $(q_0, q_1, q_2)$ — éliminant *Iltiqā' as-Sākinayn* (`'00'`) intra-mot et aux frontières *Sandhi* (*Hamzat al-Waṣl*, *Lām* solaire).
- **Page 1 dédiée à la dyslexie : Diagnostic Différentiel & 3 Modes Adaptatifs** :
  - **Triple alignement de Levenshtein** : espace modal tripolaire $M$ (15 classes), squelette rythmique binaire $B$ (7 classes) et chaîne de lettres (*Ḥurūf*).
  - **4 catégories cliniques d'erreurs** quantifiées par l'indice de sévérité CRF $\lambda(X, Y_{\text{user}}) = S(\hat{Y}_{\text{opt}}) - S(Y_{\text{user}}) \ge 0$ (et $\tilde{\lambda}$ normalisé $\in [0, 1]$) : omissions vocaliques, substitutions de polarité, déficits de gémination/prolongation, ruptures *Sandhi* inter-mots.
  - **3 modes d'échafaudage progressif** :
    - **Mode 1** (*Niveau 3*) : vocalisation intégrale + coloration syllabique (`CV`, `CVC`, `CV0`, `CVN`, `CّV`, `φ`).
    - **Mode 2** (*Niveau 2*) : affichage ciblé des erreurs à fort $\lambda_t \ge 0,25$, homographes arabes et liaisons *Sandhi*.
    - **Mode 3** (*Niveaux 0–1*) : lecture autonome avec révélation mot par mot + **TTS arabe neuronal désambiguïsé** (`ar-SA` / `ar-EG` / `ar-MA`).
- **Moteurs principaux préservés & Couplage Metarab** :
  - **`FiboTriTransformer200`** (*10 565 536 paramètres* en 12 couches ; *5 826 976* en 6 couches ; *2 180 384* en variante 4 couches Pre-LN CPU) : front-end `MultiScaleSyllabicCNN1D` ($k=3, 5$) + `TransformerEncoder` + double tête $\pi$-Gated ($B \to M$) + `FibonacciConstrainedCRF`.
  - **`FiboTriNet200`** (*4 326 816 paramètres*) : CNN 1D ($k=3, 5, 7$) + BiLSTM 2 couches (512D) + double tête $\pi$-Gated + `FibonacciConstrainedCRF` avec apprentissage **CRF-NLL exact** (`negative_log_likelihood`) de `crf.transitions` sous $A_\Omega$ (PoC entraînable sur CPU).
  - **Metarab (*'Ilm al-'Arūḍ*)** : projection surjective exacte $\pi(Y_{\text{tri}}) \equiv \text{valeur\_rhythm}$ reliant le *Tachkīl* aux 16 mers (*Buḥūr*), 47 pieds (*Tafā'īl*) et 7 521 combinaisons MySQL 8.0 (`metarab`).

---

## 2. Démarrage Rapide

### Installation (Ubuntu / Linux & Windows)

```bash
git clone https://github.com/imadyn/EdTechArab.git
cd EdTechArab
```

**Ubuntu / Debian / Linux** *(environnement virtuel recommandé pour éviter l'erreur PEP 668 `externally-managed-environment` sous Ubuntu 23.04 / 24.04+)* :
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Recommandé sur machine CPU uniquement (évite le téléchargement CUDA de ~2,5 Go) :
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```
*(Si votre machine Linux dispose d'un GPU NVIDIA, ignorez la ligne `--index-url .../cpu` pour installer PyTorch avec support CUDA.)*

**Windows (PowerShell)** :
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Lancement du Studio

```powershell
# Les checkpoints pré-entraînés sont déjà inclus dans data/checkpoints/
# (fibotrinet200_poc.pt et fibotritransformer200_poc.pt) — lancement direct :
python run_studio.py --host 127.0.0.1 --port 8000

# Optionnel : réentraîner ou reprendre l'entraînement depuis les snapshots *.resume.pt
python scripts/train_studio_checkpoints.py --resume

# Optionnel : affinage CRF-NLL exact des poids crf.transitions
python scripts/train_studio_checkpoints.py --arch FiboTriNet200 --use-crf-nll --init-from-checkpoint data/checkpoints/fibotrinet200_poc.pt --epochs 2 --lr 3e-4 --lr-crf 5e-3
```

Ouvrez **`http://127.0.0.1:8000`**. La navigation principale est simplifiée en **2 onglets** :
1. **Correcteur Dyslexie : Diagnostic Différentiel & Scaffolding** *(Page d'accueil par défaut)* : diagnostic différentiel, barre de confort dyslexie (`A/A+/A++`, espacement élargi, fond crème anti-éblouissement), sélecteur live **`FiboTriTransformer200` / `FiboTriNet200`**, pont direct vers le Laboratoire Modal et Metarab, 3 modes adaptatifs & TTS arabe.
2. **Laboratoire FiboTri-Tachkil** *(Hub regroupant les 5 sous-modules scientifiques)* :
   - **1. Saisie & Inspection Modale** ($\le 200$ lettres).
   - **2. Scansion Poétique — Metarab (*'Ilm al-'Arūḍ*)** : scansion de *Bayt*, recherche par *Tafā'īl*, analyseur de mot & 16 *Buḥūr* MySQL.
   - **3. Gestion Corpus** & Filtre d'Al-Khalīl MySQL.
   - **4. Entraînement Neuro-Symbolique**.
   - **5. Benchmark & Export** : SOTA publié vérifié vs. ablation PoC mesurée, *Dys-Tashkeel Benchmark*, profilage runtime, réduction combinatoire & exports **`LaTeX` / `CSV`**.

### Mode d'Exécution Neural, Méthode de Secours & Checkpoints (`data/checkpoints/`)

- **Exécution principale par modèle neuronal (`pytorch_active`)** : par défaut, l'application fonctionne avec les checkpoints PyTorch pré-entraînés présents dans `data/checkpoints/` (`fibotrinet200_poc.pt` pour `FiboTriNet200` et `fibotritransformer200_poc.pt` pour `FiboTriTransformer200`), couplés au décodage contraint Viterbi-CRF ($\mathbf{T} + A_\Omega$, `PVR = 0,00 %`).
- **Méthode de secours automatique (`heuristic_fallback`)** : en cas d'absence de checkpoints `.pt` dans `data/checkpoints/` (ou si PyTorch n'est pas disponible), l'application bascule automatiquement vers une méthode de secours symbolique/morpho-syntaxique (`_infer_morphosyntactic_priors` + 5 règles *Alif Sandhi* + automate Viterbi-CRF $A_\Omega$), tout en conservant la garantie `PVR = 0,00 %`.
- **Rôle des fichiers dans `data/checkpoints/`** :
  - `fibotrinet200_poc.pt` et `fibotritransformer200_poc.pt` : checkpoints d'inférence actifs chargés automatiquement au lancement de l'application.
  - `fibotrinet200_poc.pt.resume.pt` et `fibotritransformer200_poc.pt.resume.pt` : sauvegardes complètes de l'état d'entraînement (poids du modèle + état de l'optimiseur et du scheduler), dédiées exclusivement au **réentraînement / à la reprise d'entraînement** (`python scripts/train_studio_checkpoints.py --resume`) ; ils ne sont pas chargés pour l'inférence.
  - `fibotrinet200_pre_crf_nll.pt` : sauvegarde de référence pré-CRF-NLL destinée aux comparaisons / affinages (`--init-from-checkpoint`).

### Installation de MySQL 8.0 avec Docker (Optionnel — Recommandé pour la persistance)

Le dépôt inclut un fichier `docker-compose.yml` prêt à l'emploi pour **MySQL 8.0** configuré en `utf8mb4` / `utf8mb4_bin` (indispensable aux diacritiques arabes *Tachkīl*) avec un volume persistant (`fibotri_mysql_data`) :

```powershell
# Démarrer MySQL 8.0 en arrière-plan
docker compose up -d mysql

# Vérifier l'état de santé du conteneur
docker compose ps
```

- **Initialisation automatique du schéma** : au premier lancement de `python run_studio.py`, `backend/db/repository.py` (`init_db()`) crée et peuple automatiquement le schéma `metarab`. Initialisation manuelle possible :
  ```powershell
  python -c "from backend.db.repository import init_db; init_db()"
  ```
- **Personnalisation / conflit de port** : copiez `.env.example` vers `.env` pour modifier les identifiants ou le port (ex. `MYSQL_PORT=3307` si le port `3306` est déjà utilisé localement par WAMP/XAMPP/MySQL) :
  ```powershell
  Copy-Item .env.example .env
  ```
  Pensez à exporter la même variable d'environnement `MYSQL_PORT` pour Python si vous utilisez un autre port que `3306`.
- **Arrêt / réinitialisation** :
  ```powershell
  docker compose down      # Arrête le conteneur (conserve le volume de données)
  docker compose down -v   # Arrête le conteneur et supprime le volume de données
  ```
- **Repli automatique** : si Docker/MySQL est arrêté ou inaccessible, `backend/db/repository.py` bascule automatiquement vers le miroir local embarqué SQLite (`data/metarab_fibotri_mysql.db`).

---

## 3. Structure du Dépôt

Voir l'arborescence complète dans [`README.md`](README.md#3-repository-structure). Les principaux ajouts récents incluent :
- `backend/core/diagnostic_scaffolding.py` (diagnostic différentiel, 4 clusters dyslexie, 3 modes adaptatifs, homographes),
- `backend/core/arabic_tts.py` (cascade `edge-tts` + cache SHA-256 + `piper-tts` / Windows SAPI hors-ligne),
- `backend/core/live_trainer.py` (moteur d'entraînement manuel PyTorch CPU temps réel : MySQL, *Tashkeela*, import `.txt`, option `--use-crf-nll`),
- `backend/core/benchmark.py` (comparaison SOTA vérifiée, chargement dynamique JSON & exports LaTeX/CSV),
- `scripts/train_studio_checkpoints.py` (entraînement/activation des checkpoints PyTorch locaux `*.pt`, option `--use-crf-nll`),
- `data/checkpoints/` (checkpoints suivis en Git standard : `fibotrinet200_poc.pt` et `fibotritransformer200_poc.pt` pour l'inférence active ; `*.resume.pt` réservés au **réentraînement / reprise** via `--resume` ; `fibotrinet200_pre_crf_nll.pt` comme sauvegarde de référence pré-CRF-NLL),
- `docker-compose.yml`, `.env.example` et `docker/mysql/init/01_init_metarab.sql` (installation optionnelle de MySQL 8.0 sous Docker en `utf8mb4_bin`),
- `scripts/profile_runtime_latency.py`, `scripts/train_poc_ablation.py`, `scripts/run_dys_tashkeel_benchmark.py`,
- `docs/FiboTri_Tachkil_Dyslexia_LNNS_EN_CRF_NLL.docx` (manuscrit Springer LNNS mis à jour avec CRF-NLL et tableaux DER/WER),
- `docs/figures/Fig2_FiboTri_Tachkil_4Tier_Architecture.{png,svg}` (figure d'architecture logicielle 4-tiers 300 DPI + source vectorielle SVG),
- `docs/benchmarks/*.json` (dont `studio_checkpoints_results.json` avec les scores inédits `test.txt`).

---

## 4. Implémentation Logicielle et Évaluation Proof-of-Concept

Cette section est alignée sur la **Section 4** de l'article joint. Toutes les métriques ci-dessous ont été mesurées réellement et sauvegardées dans `docs/benchmarks/`.

### 4.1 Architecture Open-Source en Quatre Couches

![Architecture logicielle 4-tiers de FiboTri-Tachkil](docs/figures/Fig2_FiboTri_Tachkil_4Tier_Architecture.png)

*Fig. 2. Architecture logicielle compacte en quatre couches de la plateforme FiboTri-Tachkil ([source vectorielle SVG](docs/figures/Fig2_FiboTri_Tachkil_4Tier_Architecture.svg)) : Presentation Tier, API Gateway Tier, Application Tier et Data Tier compact.*

1. **Tier 1 — Presentation Tier (*Interface Utilisateur*, `frontend/index.html`)** : client web bureautique et client mobile/tablette responsif (FR/EN/AR) organisés autour de la **page d'accueil Correcteur Dyslexie** (Modes 1–3, accessibilité visuelle, TTS arabe désambiguïsé) et du hub **`Laboratoire FiboTri-Tachkil`** (5 sous-modules scientifiques).
2. **Tier 2 — API Gateway Tier (*API / Cache / Sécurité*, `backend/api/server.py`, `run_studio.py`)** : passerelle REST FastAPI (avec repli `ThreadingHTTPServer`) appliquant la borne de fenêtre ($N_{\max} \le 200$), la validation, le cache TTS/modèles et le routage asynchrone (**LB / Dispatch** : `Uvicorn` / `ThreadPool`) vers `/api/v1/health`, `/api/v1/models/{status,crf-transitions}`, `/api/v1/vocalize`, `/api/v1/segment`, `/api/v1/diagnostic/scaffold`, `/api/v1/tts/{status,synthesize}`, `/api/v1/corpus/list?page=1&page_size=10`, `/api/v1/train/pytorch/{start,status,stop}`, `/api/v1/benchmark/summary` et `/api/v1/metarab/*`.
3. **Tier 3 — Application Tier (*Logique Métier & Inférence*, `backend/core/`)** : structuré en 3 blocs de services :
   - **1. Neuro-Symbolic Engine** (`algebra.py`, `model_torch.py`) : transducteur *Alif Sandhi*, algèbre de Fibonacci & projection $\pi$, `FiboTriNet200` / `FiboTriTransformer200` et décodage Viterbi-CRF contraint ($\mathbf{T} + A_\Omega$, `PVR = 0,00 %`).
   - **2. Remediation & Prosody** (`diagnostic_scaffolding.py`, `arabic_tts.py`, `metarab_prosody.py`) : triple alignement de Levenshtein & indice de sévérité $\lambda$, échafaudage progressif (Modes 1–3) + TTS arabe, et scansion prosodique Metarab (*'Ilm al-'Arūḍ*).
   - **3. Training & Benchmark** (`live_trainer.py`, `benchmark.py`) : entraînement PyTorch (CE / CRF-NLL exact), évaluation automatique sur `test.txt` et exports SOTA LaTeX/CSV.
4. **Tier 4 — Data Tier (*Persistance Compacte*, `database/schema_mysql_hybrid.sql`, `backend/db/repository.py`, `data/`)** : consolide **MySQL 8.0** (`InnoDB` / `utf8mb4_bin` pour les référentiels Metarab, corpus, journaux d'entraînement et diagnostics) et le stockage local (poids `.pt`, corpus en cache et audio TTS SHA-256).

### 4.2 Vérification Formelle et Profilage Temps Réel

```powershell
python -m unittest discover -s tests -v
python scripts/profile_runtime_latency.py --url http://127.0.0.1:8000 --num-requests 100 --warmup 5
```

- **Tests automatisés (`tests/test_fibotri_poc.py`)** : **22 / 22 tests réussis** (incluant les passes PyTorch réelles de `FiboTriTransformer200` Pre-LN, `test_crf_nll_gradient_and_learned_transitions`, `test_cpu_training_optimizations_preln_and_packed_bilstm`, `test_live_pytorch_manual_training_api_and_ui`, `test_neural_checkpoints_status_and_live_inference`, `test_benchmark_sota_sources_and_measured_poc_ablation`, la pagination corpus, les 4 catégories dyslexie, la cascade TTS, la scansion Metarab et les endpoints HTTP).
- **Profilage sur 100 requêtes réelles** (`docs/benchmarks/runtime_profiling_results.json`, segments MSA bornés de Fadel et al. 2019 / Tashkeela `test.txt`, inférence live `pytorch_active` avec **`FiboTriTransformer200`**, **7 238 lettres actives**, moyenne **72,38 lettres/segment**, CPU) :
  - **Latence HTTP bout-en-bout moyenne** : **`46,69 ms / segment`** (médiane `41,29 ms`, p95 `82,38 ms`, débit **`21,42 segments/s`**).
  - **Latence d'inférence serveur moyenne** : **`37,06 ms / segment`** (médiane `33,35 ms`).
  - **Taux de violation phonotactique (PVR)** : **`0,00 %`** (**0** violation sur les 7 238 lettres).
  - *Comparatif `FiboTriNet200` live (`4,33M`, `7 246` lettres, `pytorch_active`)* : **`61,98 ms`** serveur / **`71,03 ms`** HTTP E2E (`14,08 segments/s`, p95 `113,36 ms`, `PVR = 0,00 %`). *(Ancienne baseline symbolique avant checkpoints PyTorch : `2,90 ms` srv / `14,22 ms` HTTP, `70,31 seg/s`.)*

### 4.3 Étude d'Ablation PoC sur `FiboTriNet200` (Tableau 2)

```powershell
# Exécution PoC sur CPU (résultats ci-dessous)
python scripts/train_poc_ablation.py --num-segments 5000 --epochs 3 --batch-size 32 --lr 0.002 --seed 42
# Mise à l'échelle sur GPU Colab / Kaggle T4
python scripts/train_poc_ablation.py --num-segments 10000 --epochs 12 --batch-size 64 --device cuda
```

Évalué avec `FiboTriNet200` (**4 326 816 paramètres**, PyTorch `2.8.0+cpu`) sur **5 000 segments MSA valides de Fibonacci** ($15 \le L \le 140$) issus de Tashkeela (`train=4 000`, `val=500`, `test=500` — `26 890` tokens / `6 804` mots, graine `42`) :

| Configuration | DER (%) | DER hors $\varphi$ (%) | WER (%) | PVR (%) | Violations | Latence (ms/seg) |
|---|---:|---:|---:|---:|---:|---:|
| Unconstrained Softmax ($\mathcal{L}_{\text{CE}}$) | 11,79 | 13,76 | 31,76 | 0,30 | 68 | 29,88 |
| Soft-Constrained ($+ \mathcal{L}_{\text{Fibo}} + D_{\text{KL}}$) | 14,27 | 16,70 | 38,45 | 0,16 | 37 | 29,50 |
| **Full FiboTri-Tachkil ($+$ Viterbi-CRF $A_\Omega$)** | **14,24** | **16,67** | **38,37** | **0,00** | **0** | **35,82** |

*Note de convergence PoC* : à 3 époques sur CPU, la perte composite à 4 termes ($\alpha=1,0, \beta=0,4, \gamma=0,3, \delta=0,5$) divise déjà le PVR par près de 2 (`0,30 % → 0,16 %`). Le décodeur dur **Viterbi-CRF $A_\Omega$** élimine ensuite **100 % des violations résiduelles (`0,00 %`)** tout en améliorant légèrement le DER (`14,27 % → 14,24 %`) et le WER (`38,45 % → 38,37 %`) pour seulement `+6,32 ms/seg` sur CPU.

**Passage à l'échelle CPU sur 200 segments inédits `test.txt` (`10 726` tokens / `2 660` mots)** — avec Pre-LN (`norm_first=True`), `pack_padded_sequence`, curriculum en 2 phases, Warmup + Cosine LR et `label_smoothing=0,05` ([`docs/benchmarks/studio_checkpoints_results.json`](docs/benchmarks/studio_checkpoints_results.json)) :

| Modèle Studio actif (Viterbi-CRF $A_\Omega$) | Params | `train` | DER av. I'rāb (%) | DER s. I'rāb (%) | WER av. I'rāb (%) | WER s. I'rāb (%) | PVR (%) | Latence (ms/seg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FiboTriTransformer200`** (4L Pre-LN + CRF-NLL, 3 ép.) | 2,18M | 13 658 | 9,33 | 6,74 | 27,86 | 15,71 | **0,00** | 21,60 |
| `FiboTriNet200` (CE + masque $A_\Omega$ seul) | 4,33M | 13 658 | 6,19 | 5,24 | 18,23 | 11,92 | **0,00** | 25,20 |
| `FiboTriNet200` + CRF-NLL ($\mathbf{T} = 0$, masque $A_\Omega$ seul) | 4,33M | 12 366 | 6,00 | 5,01 | 17,71 | 11,24 | **0,00** | 23,70 |
| `FiboTriNet200` + CRF-NLL exact (2 ép., $\mathbf{T}$ appris + $A_\Omega$) | 4,33M | 12 366 | 5,97 | 4,98 | 17,41 | 11,13 | **0,00** | 25,40 |
| `FiboTriNet200` + CRF-NLL exact (5 ép., $\mathbf{T}$ appris + $A_\Omega$) | 4,33M | 13 658 | 4,78 | 3,98 | 13,95 | 8,91 | **0,00** | 29,10 |
| `FiboTriNet200` Échelle Découpée (+6 ép., 27 019 segs, $\mathbf{T} + A_\Omega$) | 4,33M | 27 019 | 3,78 | 3,05 | 11,02 | 6,54 | **0,00** | 30,70 |
| **`FiboTriNet200` Échelle + CRF-NLL exact (+2 ép., 27 019 segs, $\mathbf{T} + A_\Omega$)** | **4,33M** | **27 019** | **3,67** | **2,94** | **10,56** | **6,32** | **0,00** | **42,30** |

*Dernière validation (`val.txt`, 1 334 segs découpés)* : **`FiboTriNet200` (27 019 segs, +2 ép. CRF-NLL exact)** atteint **`val_DER = 3,70 % / val_WER = 10,75 %`** (`PVR = 0,00 %`), où le décodage Viterbi-CRF ($\mathbf{T} + A_\Omega$) améliore l'argmax brut (`3,82 % / 11,43 %`, `PVR = 0,15 %`) de **`−0,12 pt DER / −0,68 pt WER`** (`crf.transitions` actives : `min = −10,74`, `max = +1,34`, `mean = −0,94`), et **`FiboTriTransformer200` (4L Pre-LN, 3 ép., CRF-NLL, 719 segs val)** atteint **`val_DER = 9,16 % / val_WER = 26,85 %`** (`PVR = 0,00 %`). L'entraînement séquentiel CRF-NLL optimise $\mathcal{L}_{\text{CRF}}^{(\text{tri})}(\theta, \mathbf{T}) = \frac{1}{|I|}[\log Z(X; \theta, \mathbf{T}, A_\Omega) - S(X, Y_{\text{tri}}; \theta, \mathbf{T}, A_\Omega)]$ avec $\mathbf{T}_{\text{eff}} = \mathbf{T} + A_\Omega$, $\delta = 0$ et deux groupes AdamW (`lr_net = 3e-4`, `lr_crf = 5e-3`). Le découpage automatique aux frontières de mots ($\le 140$ lettres) a débloqué **27 019 segments d'entraînement / 1 334 segments de validation** sans fuite de données ; sur les 200 segments inédits `test.txt`, `FiboTriNet200` atteint **`3,67 %` DER (`2,94 %` s. I'rāb)** et **`10,56 %` WER (`6,32 %` s. I'rāb)** — dépassant **Shakkala (2017)** sur **3 métriques clés sur 4** (`3,67 %` vs `3,73 %` DER av. I'rāb ; `10,56 %` vs `11,19 %` WER av. I'rāb ; `6,32 %` vs `6,53 %` WER s. I'rāb) sur CPU uniquement tout en garantissant **`PVR = 0,00 %`** strict.

### 4.4 Évaluation du Diagnostic Différentiel — *Dys-Tashkeel Benchmark* (Tableau 3)

```powershell
python scripts/run_dys_tashkeel_benchmark.py --num-sentences 300 --seed 42
```

Exécuté sur **300 phrases *gold* MSA** (**1 199 instances perturbées**) issues de Tashkeela (`test.txt` + `val.txt`, graine `42`) :

| Catégorie d'erreur dyslexique | Précision (%) | Rappel (%) | F1-Score (%) | Sévérité moyenne $\mu(\lambda)$ ($\Delta S$) | $\Delta s_t$ local | $\bar{\tilde{\lambda}}$ normalisé |
|---|---:|---:|---:|---:|---:|---:|
| Vocalic Omissions ($y_t^{(\text{user})} = \emptyset$) | 100,00 | 94,33 | 97,08 | 7 404,92 | 251,25 | 0,6234 |
| Polarity Substitutions | 100,00 | 93,33 | 96,55 | 2,12 | 2,27 | 0,0098 |
| Gemination & Prolongation Deficits | 100,00 | 91,64 | 95,64 | 4,14 | 4,50 | 0,0193 |
| Inter-Word *Sandhi* Breaks | 99,01 | 100,00 | 99,50 | 13 971,15 | 10,34 | 1,0000 |
| **Macro Average** | **99,75** | **94,83** | **97,19** | **5 345,58** | — | — |

### 4.5 Comparaison SOTA Publiée & Vérifiée (Benchmark & Exports)

Par souci de rigueur scientifique, l'onglet **Benchmark & Export** (`GET /api/v1/benchmark/summary`) sépare strictement le **SOTA publié et vérifié** (corpus *Tashkeela* complet, ~55 000 lignes GPU, convention *including « no diacritic »*) de l'**ablation PoC mesurée localement** (Tableau 2, 5 000 segments, 3 époques CPU, `PVR = 0,00 %`). Les métriques non publiées par les auteurs originaux (PVR `00`, latence) sont explicitement marquées **`N/R`** :

| Modèle | DER av. I'rāb | DER s. I'rāb | WER av. I'rāb | WER s. I'rāb | PVR (`00`) / Lat. | Source vérifiée & Périmètre |
|---|---:|---:|---:|---:|---:|---|
| **Shakkala** (Barqawi & Zerrouki, 2017) | 3,73 % | 2,88 % | 11,19 % | 6,53 % | N/R | [Fadel et al., WAT 2019 (Table 6)](https://aclanthology.org/D19-5224/) — *Fadel Tashkeela* |
| **BNG-RNN** (Fadel et al., 2019b) | 1,78 % | 1,39 % | 5,38 % | 3,04 % | N/R | [Fadel et al., WAT 2019 (Table 6)](https://aclanthology.org/D19-5224/) — *Fadel Tashkeela* |
| **D³** (AlKhamissi et al., 2020) | 1,83 % | 1,48 % | 5,34 % | 3,11 % | N/R | [arXiv:2011.00538](https://arxiv.org/abs/2011.00538) (Table 2, `0% hints`) — *Fadel Tashkeela* |
| **PTCAD** (Skiredj & Berrada, 2024) | 1,13 % | N/R | 4,27 % | N/R | N/R | [arXiv:2401.04848](https://arxiv.org/abs/2401.04848) (Table 9) — *Fadel Tashkeela* |
| **SUKOUN** (Kharsa et al., 2024) | 1,16 % | 0,96 % | 3,34 % | 1,96 % | N/R | [ESWA 2024](https://doi.org/10.1016/j.eswa.2024.123416) (split Fadel via Aldallal et al., 2025 Table 6) |
| **Sadeed** (Aldallal et al., 2025) | 1,68 % | 0,79 % | 4,49 % | 1,83 % | N/R | [arXiv:2504.21635](https://arxiv.org/abs/2504.21635) (Table 6, *Fadel original* ; `1,24 % / 2,94 %` corrigé) |
| **AraBERT** (Zubeiri, Souri & El Mohajir, 2025) | 0,81 % | N/R | N/R | N/R | N/R | [IJ-AI 14(1), 702–711](https://doi.org/10.11591/ijai.v14.i1.pp702-711) (protocole distinct, Acc. `98,15 %`, Bi-LSTM `1,02 %`) |

L'ensemble de ces tableaux (SOTA vérifié, Tableau 2, Tableau 3 et profilage Section 4.2) est chargé dynamiquement depuis `docs/benchmarks/*.json`, affiché dans **Laboratoire FiboTri-Tachkil → 5. Benchmark & Export**, et exportable en **LaTeX (`booktabs`)** et **CSV**.

---

## 5. Synthèse Vocale TTS Arabe & Préparation des Données

- **Option A (`edge-tts`, actif)** : 6 voix neuronales (`ar-SA`, `ar-EG`, `ar-MA`) + cache disque SHA-256 (`data/tts_cache/`).
- **Option B (hors-ligne)** : détection automatique de `piper-tts` (`data/tts_models/*.onnx`) et des voix Windows SAPI `ar-*`, avec repli navigateur `window.speechSynthesis` en HTTP `503`.
- Les jeux de données **Tashkeela** (`data/tashkeela/`) sont exclus de Git via `.gitignore` ; téléchargez-les avec les commandes `curl` indiquées dans [`README.md`](README.md#6-preparing-datasets-not-committed-to-git).
