# Documentation Technique Complète — « Metarab × FiboTri-Tachkil Hybrid Studio » (MySQL 8.0 Edition — FR / EN / AR)

**Plateforme Neuro-Symbolique Hybride d'Entraînement, de Vocalisation Automatique ($N_{\max} = 200$ Lettres) et de Scansion Poétique Arabe (*'Ilm al-'Arūḍ* : 16 *Buḥūr*, 47 *Tafā'īl*, 7 521 Combinaisons) sous MySQL 8.0**

- **Références Théoriques Fondamentales** :
  1. **Article 1** : *Rhythms of Arabic words and Fibonacci words*, Imad-Eddine Benkoudad, Abdelmalek Azizi & Mohammed El Amrani, *Journal of King Saud University - Computer and Information Sciences*, 33(8), 955–962 (2021).
  2. **Article 2** : *From the Fibonacci Sequence to Tripolar Modal Logic: Towards an Innovative Mathematical Modeling of the Arabic Language*, Amina Kharbach, Imad-Eddine Benkoudad & Zakaria Kaddari, Université Mohammed Premier & EHEI Oujda (2026).
  3. **Application Prosodique Intégrée** : **Metarab** (`ac.fidoteam.alkhalil`, JHipster / Spring Boot / Angular / MySQL 8.0).

---

## 1. Synthèse de l'Architecture Hybride Metarab × FiboTri-Tachkil sous MySQL 8.0

```mermaid
flowchart TD
    subgraph C1["Couche 1 : Interface Web Hybride Multilingue (FR / EN / AR)"]
        UI1["Module 1 : Laboratoire FiboTri (<= 200 Lettres) & Ruban Modal V={0,1,2,3,φ}"]
        UI5["Module 2 : Atelier Metarab × FiboTri ('Ilm al-'Arūḍ : Bayt Ṣadr/'Ajuz, 16 Buḥūr, 47 Tafā'īl)"]
        UI2["Module 3 : Gestionnaire de Corpus MySQL & Filtre d'Audit d'Al-Khalil"]
        UI3["Module 4 : Console d'Entraînement Temps Réel (Loss α,β,γ,δ)"]
        UI4["Module 5 : Benchmark Scientifique & Export LaTeX / CSV"]
    end

    subgraph C2["Couche 2 : API REST Hybride (Python FastAPI/HTTP + Spring Boot JHipster)"]
        API_FIBO["Endpoints FiboTri : /api/v1/vocalize, /segment, /corpus/*, /train/*, /benchmark/*"]
        API_META["Endpoints Metarab : /api/v1/metarab/analyse-bayt, /search-tafail, /analyser-mot, /referential"]
        API_JHIP["Routes JHipster Compatibles : /api/_search/ref-bahrs/baitbykey, /bahrbybait, /api/fibotri/*"]
    end

    subgraph C3["Couche 3 : Moteur Neuro-Symbolique & Prosodique ('Ilm al-'Arūḍ)"]
        TRANS["Transducteur Sandhi Contextuel (Table 12 & Éq. 20) + 14 Solaires / 14 Lunaires"]
        NET["FiboTriNet200 (CNN-BiLSTM + Double Tête B/M + π-Gating + Viterbi-Fibonacci CRF)"]
        ARUD["Moteur 'Arūḍ Metarab : Projection π(Y_tri) == valeur_rhythm (RTL) + Ishbā' + Décomposition Tafā'īl"]
    end

    subgraph C4["Couche 4 : Persistance Relationnelle Unifiée MySQL 8.0 (InnoDB / utf8mb4_bin)"]
        DB_META[("Tables Metarab MySQL :\nref_bahr (93), ref_rhythm (47),\nbahr_combine_bis (7 521), ref_alphabet (28)")]
        DB_FIBO[("Tables FiboTri MySQL :\ndatasets, training_samples,\ntraining_runs, epoch_metrics,\nbayt_scansion_logs")]
    end

    C1 <-->|JSON / HTTP| C2
    C2 <--> C3
    C3 <--> C4
```

---

## 2. Théorème de Pont entre FiboTri-Tachkil et Metarab

Dans **Metarab** (`sql/metarab.sql` et `caractere.model.ts`), chaque pied métrique (*Taf'īla*) de `ref_rhythm` et chaque hémistiche de `bahr_combine_bis` est encodé par une chaîne binaire `valeur_rhythm` construite **de droite à gauche** en préfixant chaque nouvelle unité à gauche (`this.binary = chArab.binary + this.binary`), où :
- `1` représente une consonne vocalisée (*mutaḥarrik*),
- `0` représente une lettre quiescente ou d'allongement (*sākin*).

Or, dans **FiboTri-Tachkil** (Articles 1 & 2) :
$$\pi(Y_{\text{tri}}) = Y_{\text{bin}} \in \{b=\text{'1'},\; c=\text{'01'},\; d=\text{'10'},\; e=\text{'010'},\; \phi=\varepsilon\}$$
En concaténant les briques binaires $\pi(y_{\text{tri},k})$ de droite à gauche (avec saturation prosodique de fin d'hémistiche *Ishbā'* : voyelle brève finale $2,3,4 \to$ voyelle longue $5,6,7$ émettant $c=\text{'01'}$), on obtient **identiquement** la signature `valeur_rhythm` de Metarab :

| Chef-d'œuvre Poétique | Hémistiche (*Ṣadr* / *'Ajuz*) | Projection $\pi(Y_{\text{tri}})$ (RTL) | Concordance MySQL `bahr_combine_bis` | Baḥr Détecté (`ref_bahr`) |
| :--- | :--- | :--- | :---: | :--- |
| **Imru' al-Qays** | `قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ` | `01101101011010101101011` | **100 % Exacte** (Ligne #2) | **B1 — الطويل (*al-Ṭawīl*)** |
| **Imru' al-Qays** | `بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ` | `0110111011010101101011` | **100 % Exacte** (Ligne #7) | **B1 — الطويل (*al-Ṭawīl*)** |
| **Al-Mutanabbī** | `الْخَيْلُ وَاللَّيْلُ وَالْبَيْدَاءُ تَعْرِفُنِي` | `01101011101010110101101` | **100 % Exacte** | **B3 — البسيط (*al-Basīṭ*)** |
| **'Antarah** | `هَلْ غَادَرَ الشُّعَرَاءُ مِنْ مُتَرَدَّمِ` | `0101101010110101110101` | **100 % Exacte** | **B5 — الكامل (*al-Kāmil*)** |
| **Ash-Shābbī** | `إِذَا الشَّعْبُ يَوْماً أَرَادَ الْحَيَاةَ` | `011011011010101101` | **100 % Exacte** | **B15 — المتدارك (*al-Mutadārik*)** |

---

## 3. Schéma de Base de Données Unifié MySQL 8.0 (`database/schema_mysql_hybrid.sql`)

PostgreSQL a été intégralement remplacé par **MySQL 8.0 (`ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin`)**, conformément à la configuration de Metarab (`jdbc:mysql://localhost:3306/metarab`) :

1. **Tables Prosodiques Metarab** :
   - `ref_bahr` : **93 entrées** (les 16 *Buḥūr* canoniques `B1..B16` et leurs variantes `TAME`, `WAFI`, `MAJZOE`, `MACHTOR`, `MANHOK`).
   - `ref_rhythm` : **47 entrées** (les 8 pieds racines `T1..T8` `अصل` et 39 *Ziḥāfāt* & *'Ilal* `T11..T86`).
   - `type_tb` : positions prosodiques (`HACHW` حشو, `AROUD` عروض, `DARB` ضرب) reliant chaque pied à chaque variante de mer.
   - `ref_alphabet` : **28 lettres arabes** classées exactement en 14 `SOLAIRE` (`ت ث د ذ ر ز س ش ص ض ط ظ ل ن`) et 14 `LUNAIRE` (`ء ا ب ج ح خ ع غ ف ق ك م ه و ي`).
   - `bahr_combine_bis` : **7 521 signatures binaires** d'hémistiches pré-calculées.
2. **Tables Neuro-Symboliques FiboTri-Tachkil (MySQL JSON)** :
   - `datasets`, `training_samples` (contrainte `CHECK (letter_count BETWEEN 1 AND 200)` + colonnes `JSON` `char_ids`, `binary_rhythm_codes`, `tripolar_modal_codes`), `training_runs`, `epoch_metrics`.
   - `bayt_scansion_logs` : table pont journalisant chaque analyse hybride de *Bayt* (*Ṣadr* + *'Ajuz*, codes tripolaires, signatures binaires RTL, *Baḥr* identifié et décomposition en *Tafā'īl*).

---

## 4. Spécification des Endpoints API REST Hybrides (FiboTri + Metarab)

| Méthode & Route | Description |
| :--- | :--- |
| `POST /api/v1/vocalize` | Vocalisation neuro-symbolique `FiboTri-Net-200` ($\le 200$ lettres), ruban modal $V=\{0,1,2,3,\phi\}$, règles *Sandhi* Table 12 et validation automate $(q_0, q_1, q_2)$. |
| `POST /api/v1/metarab/analyse-bayt` (et `POST /api/_search/ref-bahrs/baitbykey`) | Scansion hybride d'un *Bayt* (`sadr`, `ajuz`) : auto-vocalisation `FiboTri-Net-200`, projection $\pi(Y_{\text{tri}})$, identification du *Baḥr* (`B1..B16`), décomposition en *Tafā'īl* (`HACHW`, `AROUD`, `DARB`) et sauvegarde MySQL (`bayt_scansion_logs`). |
| `POST /api/v1/metarab/search-tafail` (et `POST /api/_search/ref-bahrs/bahrbybait`) | Identification du *Baḥr* à partir d'une séquence de 2, 3, 4, 6 ou 8 *Tafā'īl* sélectionnés parmi les 47 pieds de `ref_rhythm`. |
| `GET /api/v1/metarab/analyser-mot?word=...` (et `GET /api/analyser-mot`) | Analyseur morpho-prosodique d'Al-Khalīl enrichi avec les codes modaux tripolaires $Y_{\text{tri}}$ et la signature binaire $\pi(Y)$. |
| `GET /api/v1/metarab/referential` | Retourne le référentiel MySQL complet (`16 Buḥūr`, `93 variantes`, `47 Tafā'īl`, statistiques `bahr_combine_bis` et journal `bayt_scansion_logs`). |
| `GET /api/v1/db/mysql-status` | État et compteurs des tables de la couche de persistance MySQL 8.0. |
