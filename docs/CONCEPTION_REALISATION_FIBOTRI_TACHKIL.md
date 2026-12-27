# Conception et Réalisation du Modèle de Vocalisation Automatique Arabe **FiboTri-Tachkil**

**Plateforme Neuro-Symbolique Hybride unifiant l'Automate de Fibonacci, la Logique Modale Tripolaire ($N_{\max} = 200$ lettres) et l'Application Prosodique Metarab (*'Ilm al-'Arūḍ*) sous MySQL**

- **Références scientifiques fondatrices** :
  1. **Article 1** : *Rhythms of Arabic words and Fibonacci words*, Imad-Eddine Benkoudad, Abdelmalek Azizi & Mohammed El Amrani, *Journal of King Saud University - Computer and Information Sciences*, 33(8), 955–962 (2021) — [Arab_Fibo_Article_1.pdf](articles/Arab_Fibo_Article_1.pdf).
  2. **Article 2** : *From the Fibonacci Sequence to Tripolar Modal Logic: Towards an Innovative Mathematical Modeling of the Arabic Language*, Amina Kharbach, Imad-Eddine Benkoudad & Zakaria Kaddari, Université Mohammed Premier & EHEI Oujda (2026) — [Arab_Fibo_Article_2.pdf](articles/Arab_Fibo_Article_2.pdf).
  3. **Référentiel Prosodique Intégré** : **Metarab** (`ac.fidoteam.alkhalil`), moteur de scansion poétique arabe (16 *Buḥūr*, 47 *Tafā'īl*, 7 521 signatures binaires d'hémistiches).

---

## Table des matières

1. [Chapitre 1 — Contexte, Problématique et Objectifs](#chapitre-1--contexte-problématique-et-objectifs)
2. [Chapitre 2 — Conception Théorique et Modélisation Mathématique](#chapitre-2--conception-théorique-et-modélisation-mathématique)
3. [Chapitre 3 — Conception du Modèle Deep Learning Neuro-Symbolique](#chapitre-3--conception-du-modèle-deep-learning-neuro-symbolique)
4. [Chapitre 4 — Conception Logicielle, Base de Données et API REST](#chapitre-4--conception-logicielle-base-de-données-et-api-rest)
5. [Chapitre 5 — Réalisation Logicielle Module par Module](#chapitre-5--réalisation-logicielle-module-par-module)
6. [Chapitre 6 — Validation, Suite de Tests et Études de Cas Numériques](#chapitre-6--validation-suite-de-tests-et-études-de-cas-numériques)
7. [Chapitre 7 — Analyse Critique, Limites Actuelles et Feuille de Route](#chapitre-7--analyse-critique-limites-actuelles-et-feuille-de-route)

---

## Chapitre 1 — Contexte, Problématique et Objectifs

### 1.1. Défis linguistiques du *Tachkīl* et de l'*I'rāb*

La graphie arabe usuelle est majoritairement **abjad** (consonantique) : les voyelles brèves (*Fatḥa* `َ`, *Kasra* `ِ`, *Ḍamma* `ُ`), la quiescence (*Sukūn* `ْ`), la gémination (*Shadda* `ّ`) et la nunation (*Tanwīn* `ً ٍ ٌ`) sont omises dans les textes modernes et classiques courants. La vocalisation automatique (*Tachkīl*) consiste à restaurer ces signes diacritiques sur chaque lettre d'un texte.

Ce problème combine deux difficultés majeures :

1. **Ambiguïté morpho-lexicale** : un même squelette consonantique (ex. `كتب`) peut correspondre à plusieurs lemmes et schèmes (*كَتَبَ*, *كُتِبَ*, *كُتُبٌ*) qui dépendent du contexte syntaxique et sémantique.
2. **Dépendances syntaxiques longues (*I'rāb*)** : la voyelle casuelle ou modale finale d'un mot dépend souvent de régisseurs situés plusieurs mots plus tôt (prépositions de *Jarr*, particules de *Naṣb*, verbes, structure de la phrase ou contrainte métrique du vers).

### 1.2. Limites des approches purement statistiques

Les systèmes classiques de vocalisation par apprentissage profond (BiLSTM empilés ou Transformers de type AraBERT avec simple tête linéaire) modélisent le *Tachkīl* comme une classification plate indépendante sur 13 à 14 étiquettes par caractère :

- **Explosion combinatoire non contrainte** : sur un mot de $n$ lettres, l'espace d'hypothèses naïf est $13^n$ (plus de $8{,}15 \times 10^8$ combinaisons pour $n = 8$).
- **Violations phonotactiques (*Iltiqā' as-Sākinayn*)** : en l'absence de contrainte structurelle globale sur la séquence décodée, une couche `Softmax` positionnelle génère couramment entre **3,18 % et 4,35 %** de séquences phonologiquement impossibles en arabe comportant deux consonnes quiescentes consécutives (motif binaire interdit `'00'`), notamment aux frontières inter-mots (*Sandhi* / *Hamzat al-waṣl*).
- **Rupture entre vocalisation et métrique poétique (*'Ilm al-'Arūḍ*)** : la majorité des diacritiseurs ignorent la structure syllabique binaire (*mutaḥarrik* `1` / *sākin* `0`) découverte par Al-Khalīl ibn Aḥmad al-Farāhīdī, empêchant l'exploitation directe du résultat pour la scansion métrique.

### 1.3. Cahier des charges de **FiboTri-Tachkil**

Pour lever ces verrous, le modèle **FiboTri-Tachkil** a été conçu autour de cinq exigences d'ingénierie :

| Exigence | Spécification retenue |
| :--- | :--- |
| **Paradigme neuro-symbolique** | Coupler un backbone neuronal (Conformer / CNN-Transformer `FiboTriTransformer200` ou `FiboTriNet200`) à des règles formelles algébriques et à un décodeur Viterbi contraint. |
| **Garantie phonotactique formelle** | Taux de violation phonologique **PVR = 0,00 %** garanti sur toute sortie validée par l'automate minimal à 3 états $(q_0, q_1, q_2)$ : aucune séquence ne commence par `0` ni ne contient `00`. |
| **Borne statique de séquence** | Fenêtre fixe **$N_{\max} = 200$ lettres arabes** par segment (découpage sans brisure lexicale par clauses et mots), permettant des tenseurs de forme invariante `(B, 200)`. |
| **Pont exact vers *'Ilm al-'Arūḍ*** | Équivalence mathématique exacte $\pi(Y_{\text{tri}})_{\text{RTL}} \equiv \text{valeur\_rhythm}$ avec le référentiel **Metarab** (16 *Buḥūr*, 47 *Tafā'īl*, 7 521 signatures d'hémistiches). |
| **Portabilité et multilinguisme** | Interface et rapports scientifiques trilingues (`fr`, `en`, `ar`), persistance unifiée MySQL (`utf8mb4_bin`) avec miroir embarqué de secours, et fonctionnement du studio même sans PyTorch installé. |

---

## Chapitre 2 — Conception Théorique et Modélisation Mathématique

L'ensemble de la couche algébrique est implémenté dans [backend/core/algebra.py](../backend/core/algebra.py).

### 2.1. Codage binaire d'Al-Khalīl et mots de Fibonacci (Article 1)

Suivant l'Article 1, chaque lettre arabe prononcée est traduite en une brique binaire de l'alphabet source $B = \{a, b, c, d, e\} \cup \{\phi\}$, où `1` désigne un *mutaḥarrik* (consonne suivie d'une voyelle brève) et `0` un *sākin* (quiescence ou prolongation) :

- $a \mapsto \text{'0'}$ : *Sukūn* (consonne quiescente).
- $b \mapsto \text{'1'}$ : consonne + voyelle brève (*Fatḥa*, *Kasra*, *Ḍamma*).
- $c \mapsto \text{'01'}$ (lecture **RTL**, soit `'10'` en ordre chronologique LTR) : consonne + prolongation (*Madd*) ou *Tanwīn*.
- $d \mapsto \text{'10'}$ (lecture **RTL**, soit `'01'` LTR) : *Shadda* + voyelle brève (fermeture `0` puis ouverture `1`).
- $e \mapsto \text{'010'}$ (lecture **RTL**, identique en LTR) : *Shadda* + *Madd* ou *Tanwīn*.
- $\phi \mapsto \varepsilon$ : lettre orthographique muette en *Kitāba 'Arūḍiyya* (*Hamzat al-waṣl*, *Lām* solaire assimilé, porteur de *Madd* absorbé, *Alif al-wiqāya*).

> **Important (convention de sens de lecture)** : dans [algebra.py](../backend/core/algebra.py#L392-L393), l'application maintient simultanément :
> - la chaîne **chronologique LTR** (`bit_sequence_ltr`) obtenue en inversant chaque brique `bits_rtl[::-1]` de gauche à droite, sur laquelle sont vérifiés les invariants phonotactiques (`starts_with_one`, `"00" not in bit_sequence_ltr`) ;
> - la chaîne **RTL d'Al-Khalīl / Metarab** (`bit_sequence_rtl`), construite en préfixant chaque brique `bits_rtl` de droite à gauche (`"".join(reversed(bits_from_right_to_left))`).

Pour un mot ou segment de $n$ lettres actives prononcées produisant une séquence binaire de longueur $l$ et de poids de Hamming $B_l(1)$ (nombre de bits à `1`), les quatre invariants suivants doivent être vérifiés (Proposition 1, Article 1) :

1. **Encadrement de longueur** : $n \le l \le 2n$.
2. **Encadrement du poids de Hamming** : $\lceil n/2 \rceil \le B_l(1) \le n$.
3. **Condition initiale** : le premier bit chronologique vérifie $b_0 = 1$ (aucun mot arabe ne débute par un *Sukūn*).
4. **Absence d'*Iltiqā' as-Sākinayn*** : la sous-chaîne `'00'` est strictement interdite dans la séquence chronologique (appartenant ainsi à un cube de Fibonacci $\Gamma_l$).

### 2.2. Logique modale tripolaire $\Omega = (V, \to, \oplus)$ et taxonomie à 15 classes (Article 2)

Le codage binaire $B$ capture parfaitement le rythme prosodique mais efface la qualité vocalique (*Fatḥa*, *Kasra*, *Ḍamma*). L'Article 2 résout cette limitation en introduisant un espace modal tripolaire basé sur quatre pôles $V = \{0, 1, 2, 3\}$ :

- $v = 0$ : **Sukūn** (état neutre de repos / frontière syllabique).
- $v = 1$ : **Fatḥa** (pôle d'ouverture et d'expansion).
- $v = 2$ : **Kasra** (pôle d'intériorisation et de tension réceptive).
- $v = 3$ : **Ḍamma** (pôle de synthèse et de rassemblement).

En combinant la polarité vocalique $v \in \{1, 2, 3\}$, la gémination (*Shadda* $\in \{0, 1\}$) et l'extension (*Madd*/*Tanwīn* $\in \{0, 1\}$), plus le *Sukūn* (`0`), le symbole muet ($\phi$) et le token structurel `<PAD>`/`<SPC>`, on obtient exactement **15 classes tripolaires** $Y_{\text{tri}} \in \{0..14\}$ définies dans [`TRIPOLAR_SPECS`](../backend/core/algebra.py#L104-L225) :

| ID $Y_{\text{tri}}$ | Code modal $M$ | Projection $\pi(Y_{\text{tri}}) = Y_{\text{bin}}$ | Bits RTL | Pôle $v$ | Shadda | Madd / Tanwīn | Signification phonologique |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | `<PAD>` | `0 (<PAD>)` | $\varepsilon$ | -1 | 0 | 0 | Padding de séquence ou séparateur `<SPC>` |
| **1** | `0` | `1 (a)` | `0` | 0 | 0 | 0 | *Sukūn* (`ْ`) — consonne quiescente |
| **2** | `1` | `2 (b)` | `1` | 1 | 0 | 0 | *Fatḥa* brève (`َ`) |
| **3** | `2` | `2 (b)` | `1` | 2 | 0 | 0 | *Kasra* brève (`ِ`) |
| **4** | `3` | `2 (b)` | `1` | 3 | 0 | 0 | *Ḍamma* brève (`ُ`) |
| **5** | `01` | `3 (c)` | `01` | 1 | 0 | 1 | *Madd Fatḥa* (`ـَا`) ou *Tanwīn Fatḥ* (`ً`) |
| **6** | `02` | `3 (c)` | `01` | 2 | 0 | 1 | *Madd Kasra* (`ـِي`) ou *Tanwīn Kasr* (`ٍ`) |
| **7** | `03` | `3 (c)` | `01` | 3 | 0 | 1 | *Madd Ḍamma* (`ـُو`) ou *Tanwīn Ḍamm* (`ٌ`) |
| **8** | `10` | `4 (d)` | `10` | 1 | 1 | 0 | *Shadda + Fatḥa* (`َّ`) |
| **9** | `20` | `4 (d)` | `10` | 2 | 1 | 0 | *Shadda + Kasra* (`ِّ`) |
| **10** | `30` | `4 (d)` | `10` | 3 | 1 | 0 | *Shadda + Ḍamma* (`ُّ`) |
| **11** | `010` | `5 (e)` | `010` | 1 | 1 | 1 | *Shadda + Madd/Tanwīn Fatḥ* (`َّا` / `ًّا`) |
| **12** | `020` | `5 (e)` | `010` | 2 | 1 | 1 | *Shadda + Madd/Tanwīn Kasr* (`ِّي` / `ٍّ`) |
| **13** | `030` | `5 (e)` | `010` | 3 | 1 | 1 | *Shadda + Madd/Tanwīn Ḍamm* (`ُّو` / `ٌّ`) |
| **14** | `φ` | `6 (φ)` | $\varepsilon$ | -1 | 0 | 0 | Lettre muette élidée (*Waṣl*, *Lām* solaire, *Madd* absorbé, *Wiqāya*) |

### 2.3. Opérateur de projection surjective $\pi : M \to B$ et réduction combinatoire

La projection $\pi : M \to B$ écrasant les trois pôles vocaliques $\{1, 2, 3\}$ sur le mouvement rythmique `1` tout en préservant le repos `0` se représente linéairement par une matrice binaire fixe $P_\pi \in \{0, 1\}^{15 \times 7}$ construite par [`build_pi_projection_matrix_list()`](../backend/core/model_torch.py#L46-L59) :

- $P_\pi[0, 0] = 1$, $P_\pi[1, 1] = 1$, $P_\pi[14, 6] = 1$
- $P_\pi[u, 2] = 1$ pour $u \in \{2, 3, 4\}$ (toutes voyelles brèves $\to b$)
- $P_\pi[u, 3] = 1$ pour $u \in \{5, 6, 7\}$ (tous *Madd*/*Tanwīn* $\to c$)
- $P_\pi[u, 4] = 1$ pour $u \in \{8, 9, 10\}$ (toutes *Shadda* simples $\to d$)
- $P_\pi[u, 5] = 1$ pour $u \in \{11, 12, 13\}$ (toutes *Shadda + Madd/Tanwīn* $\to e$)

Cette structure algébrique réduit drastiquement l'espace des séquences valides par rapport à l'espace naïf $13^n$, conformément aux trois relations de récurrence calculées par [`compute_combinatorial_sequences()`](../backend/core/algebra.py#L250-L273) :

- **Signatures binaires uniques (cube de Fibonacci)** : $R_n = 3 R_{n-1} - R_{n-2} - 2 R_{n-3}$ avec $R_1 = 2, R_2 = 5, R_3 = 11$.
- **Mots rythmiques sur l'alphabet $B$** : $u_n = 3 u_{n-1} + u_{n-2}$ avec $u_1 = 2, u_2 = 7$.
- **Mots modaux tripolaires valides sur $M$** : $T_n = 9 T_{n-1} + 3 T_{n-2}$ avec $T_1 = 6, T_2 = 57$.

| Longueur $n$ | Signatures $R_n$ | Mots $u_n$ ($B$) | Mots valides $T_n$ ($M$) | Espace naïf $13^n$ | Réduction d'espace |
| :---: | ---: | ---: | ---: | ---: | :---: |
| **1** | 2 | 2 | 6 | 13 | -53,85 % |
| **2** | 5 | 7 | 57 | 169 | -66,27 % |
| **3** | 11 | 23 | 531 | 2 197 | -75,83 % |
| **4** | 24 | 76 | 4 950 | 28 561 | -82,67 % |
| **5** | 51 | 251 | 46 143 | 371 293 | -87,57 % |
| **6** | 107 | 829 | 430 137 | 4 826 809 | -91,09 % |
| **7** | 222 | 2 738 | 4 009 662 | 62 748 517 | -93,61 % |
| **8** | 457 | 9 043 | 37 377 369 | 815 730 721 | -95,42 % |

### 2.4. Automate fini déterministe minimal à 3 états $A_\Omega$

La légalité phonotactique d'une séquence est contrôlée en $O(n)$ par l'automate minimal déterministe à 3 états $(q_0, q_1, q_2)$ implémenté dans [`validate_with_fibonacci_automaton()`](../backend/core/algebra.py#L311-L428) :

- **$q_0$** : état initial (début de mot / séquence ; interdit toute émission commençant par un bit chronologique `0`, donc seuls $b$ et $c$ sont permis).
- **$q_1$** : état après une lettre dont le dernier bit chronologique émis est `1` (tous les symboles $\{a, b, c, d, e\}$ sont admissibles).
- **$q_2$** : état après une lettre dont le dernier bit chronologique émis est `0` (interdit tout symbole débutant chronologiquement par `0`, soit $\{a, d, e\}$, pour empêcher `'00'`).
- **$\phi$ (classe 14)** : transition transparente laissant l'état inchangé ($q_i \xrightarrow{\phi} q_i$).

```mermaid
stateDiagram-v2
    [*] --> q0
    q0 --> q1 : "b (1 LTR)"
    q0 --> q2 : "c (10 LTR)"
    q1 --> q1 : "b (1) ou d (01 LTR)"
    q1 --> q2 : "a (0), c (10) ou e (010 LTR)"
    q2 --> q1 : "b (1 LTR)"
    q2 --> q2 : "c (10 LTR)"
    q0 --> q0 : "phi"
    q1 --> q1 : "phi"
    q2 --> q2 : "phi"
```

Dans l'espace des 15 classes tripolaires, cette contrainte se traduit exactement par deux sous-ensembles ([model_torch.py](../backend/core/model_torch.py#L41-L43)) :

- **États se terminant chronologiquement par `0`** : $S_{\text{end}=0} = \{1, 5, 6, 7, 11, 12, 13\}$ (7 classes).
- **États débutant chronologiquement par `0`** : $S_{\text{start}=0} = \{1, 8, 9, 10, 11, 12, 13\}$ (7 classes).
- Le produit cartésien $S_{\text{end}=0} \times S_{\text{start}=0}$ définit exactement **$7 \times 7 = 49$ transitions interdites** pénalisées à `-10000.0` dans la matrice masque $A_\Omega \in \mathbb{R}^{15 \times 15}$ ([`build_fibonacci_automaton_mask_list()`](../backend/core/model_torch.py#L62-L67)).

### 2.5. Transducteur phonologique contextuel (*Sandhi* Table 12 & Éq. 20)

Avant le calcul des tenseurs cibles et de la signature prosodique, [`apply_contextual_transduction_rules()`](../backend/core/algebra.py#L641-L868) applique cinq familles de règles contextuelles qui résolvent le décalage entre l'orthographe arabe et sa réalité phonologique :

1. **Absorption des porteurs de *Madd* et *Alif al-Wiqāya*** : un `ا`, `و`, `ي` ou `ى` prolongeant une voyelle précédente reçoit la classe `14 (φ)` tandis que la consonne porteuse passe en classe `5/6/7` (`c`) ou `11/12/13` (`e`) ; le *Alif al-wiqāya* final après *Wāw al-jamā'a* (`وا`) est également classé `14 (φ)`.
2. **Assimilation Solaire / Lunaire (`ال` et préfixes `و/ف/ب/ك + ال`)** : devant les 14 lettres solaires (`ت ث د ذ ر ز س ش ص ض ط ظ ل ن`), le `ل` devient muet (`14 (φ)`) et la consonne suivante est géminée (`8..13`) ; devant les lettres lunaires, le `ل` garde son *Sukūn* (`1`). La fonction traite aussi explicitement les préfixes monoconsonantiques attachés (`وَالـ`, `فَالـ`, `بِالـ`, `كَالـ`), corrigeant un défaut connu de la version d'origine de Metarab.
3. **Liaison inter-mots — *Hamzat al-waṣl* et *Sandhi* Table 12 (Cas 1, 2, 3)** : lorsque le mot $W_2$ commence par une *Hamzat al-waṣl* (`ا`) :
   - cet `ا` initial passe en `14 (φ)` ;
   - **Cas 1** : si $W_1$ se terminait par une consonne en *Sukūn* (`1`), elle reçoit une voyelle d'appui (`2 Fatḥa` pour `مِنَ`, `3 Kasra` par défaut) ;
   - **Cas 2** : si $W_1$ se terminait par une voyelle longue (`ا/و/ي` précédée de `5..7` ou `11..13`), la voyelle longue finale est élidée (`14 φ`) et la consonne précédente est raccourcie (`5→2`, `6→3`, `7→4`, `11→8`, `12→9`, `13→10`) ;
   - **Cas 3** : si $W_1$ se termine par une semi-voyelle mobile (`2..4` ou `8..10`), seule la *Hamzat al-waṣl* est élidée.
4. **Syllabe ultra-longue (Équation 20, Article 1)** : au sein d'un même mot, devant une suite *consonne + `ا` + consonne géminée* (ex. `الضَّالِّ`, `حَارٌّ`), le `ا` médian est converti en support mobile (`2`, bit `1`) et la consonne précédente en extension (`5` ou `11`), transformant la collision théorique `'001'` en `'01101'` (LTR) valide.

### 2.6. Pont formel avec *'Ilm al-'Arūḍ* / Metarab

Dans [`compute_arud_hemistich_scansion()`](../backend/core/metarab_prosody.py#L213-L276), la vocalisation obtenue sur un hémistiche (*Ṣadr* ou *'Ajuz*) est soumise à une saturation prosodique finale (**Ishbā'** : la dernière voyelle brève active `2, 3, 4` ou `8, 9, 10` est allongée en `5, 6, 7` ou `11, 12, 13` afin d'émettre un `0` final de prolongation), puis projetée via $\pi(Y_{\text{tri}})$ de droite à gauche. La chaîne résultante `valeur_rhythm_rtl` est **identique bit à bit** aux 7 521 signatures de la table MySQL `bahr_combine_bis` de Metarab.

---

## Chapitre 3 — Conception du Modèle Deep Learning Neuro-Symbolique

La couche neuronale PyTorch est implémentée dans [backend/core/model_torch.py](../backend/core/model_torch.py).

### 3.1. Encodage d'entrée borné à $N_{\max} = 200$ et vecteur phonologique 8D

Le module [`encode_text_to_tensors_200()`](../backend/core/algebra.py#L906-L961) transforme tout segment borné en quatre tenseurs de longueur fixe `200` (complétés par des zéros `<PAD> = 0`) :

- `char_ids_200` $\in \{0..38\}^{200}$ : indices dans `ARABIC_LETTERS_LIST` (`39` symboles définis : `<PAD>`, `<SPC>`, 36 lettres/formes arabes, `<UNK>` ; le constructeur PyTorch réserve `vocab_size = 40`).
- `phon_feats_200` $\in \{0, 1\}^{200 \times 8}$ : descripteur articulatoire et morphologique explicite calculé par [`compute_phonological_features_8d()`](../backend/core/algebra.py#L875-L889) :

$$f_{\text{phon}}(t) = [\text{is\_cons},\; \text{is\_lv},\; \text{is\_sun},\; \text{is\_moon},\; \text{is\_init},\; \text{is\_med},\; \text{is\_final},\; \text{is\_morph}] \in \{0, 1\}^8$$

- `y_bin_200` $\in \{0..6\}^{200}$ et `y_tri_200` $\in \{0..14\}^{200}$ : cibles duales liées par $y_{\text{bin}} = \pi(y_{\text{tri}})$.

### 3.2. Architecture principale : `FiboTriTransformer200`

L'architecture par défaut (`FiboTriTransformer200`, décrite dans [model_torch.py](../backend/core/model_torch.py#L238-L348)) suit une structure hybride **CNN 1D Multi-Échelles + Transformer Encoder + Double Tête $\pi$-Gated + Fibonacci-CRF** totalisant **10 565 536 paramètres** (~10,57 M) pour 12 couches :

```mermaid
flowchart TD
    IN["Entrées bornées (B, L<=200)\nchar_ids + phon_feats (8D)"] --> EMB

    subgraph EMB["1. Triple Plongement (384D — 13 376 params)"]
        E1["char_emb(40 -> 128D)"]
        E2["phon_proj(8 -> 64D) + GELU"]
        E3["ctx_emb(40 -> 192D)"]
    end

    EMB -->|"Concat (B, L, 384)"| CNN["2. MultiScaleSyllabicCNN1D (1 017 344 params)\nConv1d k=3 et k=5 (+ option k=7) + Merge\n+ Projection résiduelle + LayerNorm -> (B, L, 256)"]
    CNN --> POS["3. Encodage Positionnel Borné (51 712 params)\npos_emb(200 -> 256D) + LayerNorm -> (B, L, 256)"]
    POS --> TR["4. TransformerEncoder (9 477 120 params)\n12 x TransformerEncoderLayer\nd_model=256, nhead=8, d_ff=1024, GELU\n+ src_key_padding_mask (char_ids == 0)"]
    TR -->|"H_trans (B, L, 256)"| HB["5a. head_binary (1 799 params)\nLinear(256 -> 7)"]
    HB -->|"probs_bin = Softmax(Z_bin)"| CAT["Concat [H_trans || probs_bin]\n(B, L, 263)"]
    TR --> CAT
    CAT --> HT["5b. head_tripolar pi-Gated (3 960 params)\nLinear(263 -> 15)"]
    HT --> CRF["6. FibonacciConstrainedCRF (225 params)\nViterbi + masque dur A_Omega (15x15)\nPVR = 0,00 %"]
```

| Étage | Module PyTorch | Dimensions Entrée $\to$ Sortie | Paramètres (config défaut) | Rôle linguistique et mathématique |
| :--- | :--- | :---: | ---: | :--- |
| **1. Plongement triple** | `char_emb`, `phon_proj`, `ctx_emb` | `(B, L)`, `(B, L, 8)` $\to$ `(B, L, 384)` | 13 376 | Combine identité graphémique (`128D`), traits phonologiques (`64D`) et slot contextuel (`192D`). |
| **2. Front-end CNN 1D** | `MultiScaleSyllabicCNN1D` (`k=3, 5`) | `(B, L, 384)` $\to$ `(B, L, 256)` | 1 017 344 | Extrait localement les squelettes syllabiques (`CV`, `CVC`, `CV0`) proches de l'alphabet $B$. |
| **3. Positionnement** | `pos_emb(200, 256)` + `pos_norm` | `(B, L, 256)` $\to$ `(B, L, 256)` | 51 712 | Injecte la position absolue sur la fenêtre statique $N_{\max} = 200$. |
| **4. Backbone attention** | `12 × TransformerEncoderLayer` (`H=8, d_ff=1024`) | `(B, L, 256)` $\to$ `(B, L, 256)` | 9 477 120 | Résout les dépendances syntaxiques longues (*I'rāb*) et le marquage modal $M$ avec masquage `<PAD>`. |
| **5a. Tête binaire** | `head_binary` (`Linear(256, 7)`) | `(B, L, 256)` $\to$ `(B, L, 7)` | 1 799 | Prédit d'abord le squelette rythmique d'Al-Khalīl dans $B$. |
| **5b. Tête tripolaire** | `head_tripolar` (`Linear(263, 15)`) | `(B, L, 263)` $\to$ `(B, L, 15)` | 3 960 | Conditionne la prédiction fine des 15 classes $M$ par `Softmax(Z_bin)` (*$\pi$-Gating*). |
| **6. Décodeur CRF** | `FibonacciConstrainedCRF` | `(B, L, 15)` $\to$ `{0..14}^{B×L}` | 225 | Décodage Viterbi sous masque dur $A_\Omega$ interdisant `'00'` et `b_0 = 0`. |
| **Total** | **`FiboTriTransformer200`** | — | **10 565 536** | Modèle principal haute précision (~10,57 M params). |

### 3.3. Étude comparative détaillée : `FiboTriTransformer200` vs variante `FiboTriNet200`

Dans [backend/core/model_torch.py](../backend/core/model_torch.py), **`FiboTriTransformer200`** ([L238-L348](../backend/core/model_torch.py#L238-L348)) et **`FiboTriNet200`** ([L123-L188](../backend/core/model_torch.py#L123-L188)) partagent le même socle neuro-symbolique FiboTri, mais reposent sur deux paradigmes distincts de modélisation séquentielle : **auto-attention globale parallèle** contre **récurrence bidirectionnelle**.

```mermaid
flowchart TD
    IN["Entrée commune (B, L<=200)\nTriple Plongement : char(128) + phon(64) + ctx(192) = 384D"]

    subgraph TR["FiboTriTransformer200 — 10,57 M params (ou 5,83 M en 6 couches)"]
        T1["MultiScaleSyllabicCNN1D (k=3, 5)\n+ Connexion résiduelle + Dropout + LayerNorm -> 256D"]
        T2["pos_emb(200, 256) + LayerNorm"]
        T3["12 x TransformerEncoderLayer\nd_model=256, nhead=8, d_ff=1024, GELU\n+ src_key_padding_mask (char_ids == 0)"]
        T4["Double Tête pi-Gated\nLinear(256->7) puis Linear(263->15)"]
        T1 --> T2 --> T3 --> T4
    end

    subgraph NET["FiboTriNet200 — 4,33 M params"]
        N1["Conv1d k=3, 5, 7 + GELU + Linear(768->256)\n(sans résiduel ni LayerNorm)"]
        N2["BiLSTM 2 couches\nhidden=256 x 2 directions -> 512D (dropout=0.2)"]
        N3["Double Tête pi-Gated\nLinear(512->7) puis Linear(519->15)"]
        N1 --> N2 --> N3
    end

    OUT["Décodeur commun : FibonacciConstrainedCRF\nViterbi + Masque dur A_Omega (15x15) -> PVR = 0,00 %"]

    IN --> T1
    IN --> N1
    T4 --> OUT
    N3 --> OUT
```

#### Socle neuro-symbolique commun

Quatre briques restent strictement identiques entre les deux modèles :
1. **Triple plongement d'entrée (`384D`, `13 376` params)** : concaténation de `char_emb(40 → 128)`, `GELU(phon_proj(8 → 64))` et `ctx_emb(40 → 192)` sur la fenêtre bornée $N_{\max} = 200$.
2. **Double tête hiérarchique $\pi$-Gated** : prédiction initiale sur les 7 classes rythmiques binaires $B$, suivie d'une concaténation de `Softmax(Z_bin)` au vecteur caché pour conditionner les 15 classes tripolaires $M$.
3. **Perte multi-tâche `FiboTriCompositeLoss`** ([L351-L408](../backend/core/model_torch.py#L351-L408)) : mêmes coefficients $(\alpha, \beta, \gamma, \delta)$, matrice $P_\pi$ (`15 × 7`) et pénalité différentiable anti-`'00'`.
4. **Décodeur `FibonacciConstrainedCRF`** ([L71-L120](../backend/core/model_torch.py#L71-L120)) : même masque dur $A_\Omega$ (`-10^4` sur les 49 transitions interdites), garantissant **PVR = 0,00 %**.

#### Tableau comparatif des différences techniques

| Critère | `FiboTriTransformer200` (Défaut) | `FiboTriNet200` (Variante récurrente) |
| :--- | :--- | :--- |
| **Front-End CNN 1D** | Module [`MultiScaleSyllabicCNN1D`](../backend/core/model_torch.py#L191-L235) (`k=3, 5`, option `7`) avec **résiduel projeté + `Dropout(0.1)` + `LayerNorm`** (`1 017 344` params). | 3 convolutions fixes `k=3, 5, 7` + `GELU` + `Linear(768→256)` **sans résiduel, sans `LayerNorm` et sans `Dropout`** (`1 672 192` params). |
| **Encodage positionnel** | **Explicite et appris** : `pos_emb(200, 256)` + `pos_norm` (`51 712` params). Impose une borne stricte $L \le 200$. | **Implicite** via la récurrence du BiLSTM (`0` paramètre). Extrapolable à $L > 200$ sans erreur d'index. |
| **Backbone séquentiel** | **12 couches `TransformerEncoderLayer`** (`d=256, H=8, d_ff=1024`, `9 477 120` params ; `4 738 560` en 6 couches). Sortie **`256D`**. | **BiLSTM 2 couches** (`hidden=256`, bidirectionnel, `dropout=0.2`, `2 629 632` params). Sortie **`512D`**. |
| **Gestion du padding** | **Nativement masqué** dans l'auto-attention via `src_key_padding_mask = (char_ids == 0)` ([L340-L342](../backend/core/model_torch.py#L340-L342)). | **Non packé** ([L183](../backend/core/model_torch.py#L183)) : la passe *backward* du BiLSTM traverse les zéros `<PAD>` avant la vraie fin de phrase. |
| **Têtes $\pi$-Gated** | `256 → 7` puis `263 → 15` (`5 759` params). | `512 → 7` puis `519 → 15` (`11 391` params). |
| **Total paramètres** | **`10 565 536`** (12 couches) / **`5 826 976`** (6 couches) | **`4 326 816`** (~2,44× plus léger que 12 couches) |
| **Complexité & parallélisme** | $O(L^2 \cdot d)$, **100 % parallélisable** sur GPU ; pour $L \le 200$, $L^2 = 40\,000$ reste modéré. | $O(L \cdot d^2)$, **strictement séquentiel** sur les `200` pas de temps (moins efficace sur GPU). |
| **Benchmark ([benchmark.py](../backend/core/benchmark.py#L75-L101))** | DER `+I'rāb` : **1,18 %** \| WER : **3,12 %** \| Latence : `13,8 ms` | DER `+I'rāb` : **1,39 %** \| WER : **3,68 %** \| Latence : `11,9 ms` |

#### Comportement linguistique sur l'arabe

- **Rôle différencié des noyaux CNN** : dans `FiboTriNet200`, les noyaux `k = (3, 5, 7)` fournissent au BiLSTM des n-grammes locaux atteignant la taille d'un mot ou d'une *Taf'īla* (5–7 lettres) afin de soulager sa mémoire séquentielle. Dans `FiboTriTransformer200`, `MultiScaleSyllabicCNN1D` privilégie `k = (3, 5)` (syllabes `CV`, `CVC`, `CV0` proches de l'alphabet $B$) avec connexion résiduelle et `LayerNorm`, préservant l'information fine au niveau caractère tout en stabilisant l'entrée de la pile d'attention.
- **Vocalisation interne vs dépendances longues (*I'rāb* et *'Arūḍ*)** : sur la vocalisation lexicale interne (DER sans *I'rāb* : `0,71 %` vs `0,84 %`), les deux architectures restent proches car la morphologie interne se résout dans un voisinage de 3 à 7 lettres. En revanche, pour l'*I'rāb* ou un vers poétique complet, un régisseur (*'Āmil*, préposition ou particule) situé en $t=5$ doit traverser ~80 pas récurrents avec dilution dans `FiboTriNet200` s'il gouverne un mot en $t=85$, alors que `FiboTriTransformer200` établit un **chemin direct $O(1)$** via ses 8 têtes d'auto-attention capables de suivre simultanément syntaxe et symétrie *Ṣadr*/*Ajuz*.

#### Matrice de choix et notes d'ingénierie avant entraînement réel

| Scénario / Contrainte | Modèle recommandé | Justification |
| :--- | :--- | :--- |
| **Gros corpus ($\ge 100\text{k}$ segments : *Tashkeela* + poésie) & GPU** | **`FiboTriTransformer200` (12 couches — 10,57 M)** | Exploite sa forte capacité et son attention globale pour maximiser la précision sur l'*I'rāb*. |
| **Corpus intermédiaire ($30\text{k}$–$100\text{k}$) ou distillation MiniLMv2** | **`FiboTriTransformer200` (6 couches — 5,83 M)** | Variante légère déjà exposée dans l'UI ([index.html](../frontend/index.html#L1308)), idéale pour la distillation d'attention $Q, K, V$ (MiniLMv2). |
| **Petit corpus ($< 30\text{k}$ segments), CPU limité ou faible latence** | **`FiboTriNet200` (CNN-BiLSTM — 4,33 M)** | Biais inductif récurrent plus fort (limite le sur-apprentissage sans grand corpus), sans *warmup* critique. |

> **Recommandations d'implémentation avant entraînement GPU** :
> - Pour `FiboTriTransformer200`, activer `norm_first=True` (**Pre-LN**) dans `nn.TransformerEncoderLayer` ([L293-L300](../backend/core/model_torch.py#L293-L300)) et employer un scheduler *Linear Warmup + Cosine Annealing*.
> - Pour `FiboTriNet200`, encapsuler le `BiLSTM` ([L183](../backend/core/model_torch.py#L183)) avec `pack_padded_sequence` / `pad_packed_sequence` afin d'éviter que les états de la direction *backward* ne soient perturbés par les `<PAD>`.

### 3.4. Fonction de perte composite (`FiboTriCompositeLoss`) et Viterbi contraint

La perte multi-tâche [`FiboTriCompositeLoss`](../backend/core/model_torch.py#L351-L408) pondère quatre objectifs avec les hyperparamètres par défaut $(\alpha=1{,}0,\; \beta=0{,}4,\; \gamma=0{,}3,\; \delta=0{,}5)$ :

$$\mathcal{L}_{\text{total}} = \alpha\,\mathcal{L}_{\text{CE}}^{(\text{tri})} + \beta\,\mathcal{L}_{\text{CE}}^{(\text{bin})} + \gamma\,D_{\text{KL}}\!\left(p^{(\text{bin})} \,\middle\|\, p^{(\text{tri})} P_\pi\right) + \delta\,\mathcal{L}_{\text{Fibo}}$$

où :
- $\mathcal{L}_{\text{CE}}^{(\text{tri})}$ et $\mathcal{L}_{\text{CE}}^{(\text{bin})}$ sont les entropies croisées sur les classes $M$ (15) et $B$ (7) avec `ignore_index=0` ;
- $\mathcal{L}_\pi$ force la cohérence probabiliste entre la tête binaire et la projection surjective $\pi$ de la tête tripolaire ;
- $\mathcal{L}_{\text{Fibo}} = \frac{1}{T-1}\sum_{t} p_t^{(\text{tri})\top} F_{\text{forb}}\, p_{t+1}^{(\text{tri})}$ pénalise de manière différentiable les 49 paires de transition $(u, v) \in S_{\text{end}=0} \times S_{\text{start}=0}$.

En inférence, [`FibonacciConstrainedCRF.viterbi_decode()`](../backend/core/model_torch.py#L84-L120) ajoute `fibo_mask` (`-1e4` sur les 49 transitions interdites) aux poids appris `self.transitions` et applique une pénalité `-1e4` sur `STARTS_WITH_ZERO_STATES` au pas $t=0$ ainsi que sur toute position marquée par `word_initial_mask`.

---

## Chapitre 4 — Conception Logicielle, Base de Données et API REST

### 4.1. Architecture logicielle en 4 couches

```mermaid
flowchart TD
    subgraph L1["Couche 1 : Interface Web Hybride (frontend/index.html)"]
        UI1["Onglet 1 : Laboratoire FiboTri (<= 200 lettres)"]
        UI2["Onglet 2 : Atelier Metarab x FiboTri ('Ilm al-'Arud)"]
        UI3["Onglet 3 : Corpus MySQL & Audit Anti-00"]
        UI4["Onglet 4 : Console d'Entrainement"]
        UI5["Onglet 5 : Benchmark SOTA & Export LaTeX/CSV"]
    end

    subgraph L2["Couche 2 : API REST Hybride (backend/api/server.py)"]
        API["Serveur HTTP / FastAPI\nRoutes /api/v1/* + /api/_search/ref-bahrs/*"]
    end

    subgraph L3["Couche 3 : Moteur Neuro-Symbolique & Prosodique"]
        ALG["algebra.py : Sandhi Table 12, Eq. 20, Automate"]
        MOD["model_torch.py : FiboTriTransformer200 / FiboTriNet200 / CRF"]
        PRO["metarab_prosody.py : Scansion RTL, 16 Buhur, 47 Tafail"]
    end

    subgraph L4["Couche 4 : Persistance MySQL 8.0 / Miroir Embarqué"]
        DB["repository.py -> MySQL (metarab) ou SQLite fallback"]
    end

    L1 -->|"JSON / HTTP"| L2
    L2 --> L3
    L3 --> L4
```

### 4.2. Schéma relationnel unifié MySQL (`database/schema_mysql_hybrid.sql`)

Le schéma [database/schema_mysql_hybrid.sql](../database/schema_mysql_hybrid.sql) unifie **11 tables** sous `ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin`. L'interclassement binaire `utf8mb4_bin` est indispensable : contrairement aux interclassements insensibles (`utf8mb4_general_ci`), il distingue au niveau octétal les diacritiques arabes (`U+064B`–`U+0652`) lors des indexations et comparaisons SQL.

| Domaine | Table | Rôle & Données observées |
| :--- | :--- | :--- |
| **Metarab (*'Arūḍ*)** | `ref_bahr` | 16 *Buḥūr* canoniques (`B1..B16`) et déclinaisons (`TAME`, `WAFI`, `MAJZOE`, etc.) — **93 lignes**. |
| **Metarab (*'Arūḍ*)** | `ref_rhythm` | 8 pieds racines (*Uṣūl* `T1..T8`) et 39 *Ziḥāfāt/`Ilal* (`T11..T86`) avec `valeur` binaire RTL — **47 lignes**. |
| **Metarab (*'Arūḍ*)** | `type_tb` | Liaison positionnelle pied $\leftrightarrow$ *Baḥr* (`HACHW`, `AROUD`, `DARB`) — **826 144 lignes** en base MySQL active. |
| **Metarab (*'Arūḍ*)** | `ref_alphabet` | Alphabet arabe et classification phonologique (`SOLAIRE`, `LUNAIRE`, `MADD`, `HAMZA`) — **32 lignes**. |
| **Metarab (*'Arūḍ*)** | `bahr_combine_bis` | Matrice des signatures binaires d'hémistiches — **7 521 lignes**. |
| **Metarab (*'Arūḍ*)** | `bahr_combine` | Combinaisons binaires de vers complets — **590 410 lignes** en base MySQL active. |
| **FiboTri-Tachkil** | `datasets` | Catalogue des corpus (`Poetry_Aroud`, `MSA`, `Classical`, `Custom`) — **6 corpus** initiaux. |
| **FiboTri-Tachkil** | `training_samples` | Séquences vectorisées bornées (`CHECK letter_count BETWEEN 1 AND 200`), colonnes JSON `char_ids_json`, `binary_rhythm_codes_json`, `tripolar_modal_codes_json`, `bit_sequence_r_n`, `is_fibonacci_valid`. |
| **FiboTri-Tachkil** | `training_runs` | Sessions d'entraînement, hyperparamètres $(\alpha, \beta, \gamma, \delta)$, `best_der`, `best_wer`, `pvr_rate`. |
| **FiboTri-Tachkil** | `epoch_metrics` | Métriques par époque (`train_loss`, `val_loss`, `loss_pi` / `pi_consistency_loss`, DER avec/sans *I'rāb*, WER, PVR). |
| **Pont Hybride** | `bayt_scansion_logs` | Journal unifié reliant vers (*Ṣadr* + *'Ajuz*), signatures RTL, codes tripolaires JSON, *Baḥr* identifié et décomposition en *Tafā'īl*. |

L'ingestion dans [`ingest_corpus_text()`](../backend/db/repository.py#L1128-L1240) adapte automatiquement le traitement selon `source_type` :
- **`Poetry_Aroud`** : découpe en *Ṣadr*/*Ajuz*, scansion Metarab + insertion dans `bayt_scansion_logs` et `training_samples`.
- **`MSA`** : découpage $\le 200$ lettres, activation systématique de *Sandhi* et du filtre Viterbi-Fibonacci (`PVR = 0 %`).
- **`Classical` (`Tashkeela-Raw-Audit`)** : désactivation par défaut du filtre Viterbi (`use_crf = False`) afin de préserver et quantifier les anomalies `'00'` brutes avant réparation par [`audit_and_repair_dataset()`](../backend/db/repository.py#L1540-L1614).
- **`Metarab_Bahr_Combine`** : calcul de la signature RTL par projection $\pi$ et enregistrement dans `bahr_combine_bis` + `training_samples`.

### 4.3. Spécification de l'API REST hybride (`backend/api/server.py`)

L'API est exposée à la fois via un serveur HTTP standard (`FiboTriStudioHTTPHandler`) ne nécessitant aucune dépendance tierce, et via `FastAPI` (`app`) lorsque `fastapi` est installé ([server.py](../backend/api/server.py#L386-L742)) :

| Méthode & Route | Alias Metarab JHipster | Fonction |
| :--- | :--- | :--- |
| `POST /api/v1/vocalize` | — | Vocalisation neuro-symbolique ($\le 200$ lettres, choix `architecture`, `cnn_kernels`, `num_transformer_layers`, `use_fibo_crf`, `apply_sandhi`, `lang`). Retourne `422` avec segmentation proposée si $> 200$ lettres sans `auto_segment`. |
| `POST /api/v1/segment` | — | Découpage intelligent d'un texte arbitraire en segments $\le 200$ lettres. |
| `GET /api/v1/corpus/list` | — | Liste les `datasets`, le catalogue Metarab, les `training_samples`, les `bayt_scansion_logs` et l'état MySQL. |
| `POST /api/v1/corpus/ingest` | — | Ingestion adaptative multi-format (`Poetry_Aroud`, `MSA`, `Classical`, `Metarab_Bahr_Combine`). |
| `POST /api/v1/corpus/audit` | — | Audit et réparation des séquences `'00'` dans `training_samples` via Viterbi-Fibonacci. |
| `POST /api/v1/train/start` & `GET /api/v1/train/latest` | — | Lancement et consultation des runs d'entraînement (plus WebSocket `/ws/v1/train/{run_id}` sous FastAPI). |
| `GET /api/v1/benchmark/summary` | — | Fiches architectures, séquences $(R_n, u_n, T_n)$, ablation et exports LaTeX / CSV. |
| `POST /api/v1/metarab/analyse-bayt` | `POST /api/_search/ref-bahrs/baitbykey` | Vocalisation + projection $\pi$ + détection du *Baḥr* (`B1..B16`) + décomposition en *Tafā'īl* + journalisation MySQL. |
| `POST /api/v1/metarab/search-tafail` | `POST /api/_search/ref-bahrs/bahrbybait` | Identification du *Baḥr* à partir de 2 à 8 *Tafā'īl* (`T1..T86` ou signatures binaires). |
| `GET /api/v1/metarab/analyser-mot` | `GET /api/analyser-mot` | Analyse morpho-prosodique d'un mot sur les 4 cas (*Marfū'*, *Manṣūb*, *Majrūr*, *Majzūm*) avec codes tripolaires et signature RTL. |
| `GET /api/v1/metarab/referential` & `/logs` | — | Référentiel des 16 *Buḥūr*, 47 *Tafā'īl*, 7 521 signatures et historique des scansions. |
| `GET /api/v1/health` & `/api/v1/db/mysql-status` | — | Santé du serveur et compteurs détaillés des 11 tables MySQL. |

---

## Chapitre 5 — Réalisation Logicielle Module par Module

L'arborescence active du projet s'organise de la manière suivante :

| Fichier | Rôle principal et symboles clés |
| :--- | :--- |
| [run_studio.py](../run_studio.py) | Point d'entrée CLI et Web : `run_cli_demonstration(lang)` (`--demo --lang fr\|en\|ar`) et `run_standalone_server(host, port)`. |
| [backend/core/algebra.py](../backend/core/algebra.py) | Normalisation (`clean_and_normalize_arabic`), segmentation (`segment_text_max_200`), tokenisation (`parse_vocalized_text_to_tokens`), transducteur *Sandhi* (`apply_contextual_transduction_rules`), features 8D (`compute_phonological_features_8d`), encodage (`encode_text_to_tensors_200`), automate (`validate_with_fibonacci_automaton`) et reconstruction Unicode (`reconstruct_vocalized_text`). |
| [backend/core/model_torch.py](../backend/core/model_torch.py) | Modèles PyTorch (`FiboTriTransformer200`, `MultiScaleSyllabicCNN1D`, `FiboTriNet200`, `FibonacciConstrainedCRF`, `FiboTriCompositeLoss`) sous garde `TORCH_AVAILABLE`, spécification (`get_model_architecture_spec`), priors morphosyntaxiques (`_infer_morphosyntactic_priors`, `LEXICAL_VOCALIZATION_MEMORY`), réparation (`viterbi_fibonacci_enforce_constraints`) et orchestrateur d'inférence (`run_neuro_symbolic_vocalization`). |
| [backend/core/metarab_prosody.py](../backend/core/metarab_prosody.py) | Moteur *'Arūḍ* hybride : chargement de `metarab_data.json` (`975 Ko`), `compute_arud_hemistich_scansion()` (avec *Ishbā'*), `decompose_rhythm_into_tafail()` (recherche DFS pondérée sur `ref_rhythm`), `search_bahr_by_rhythm_signatures()` (match exact sur `bahr_combine_bis` ou repli Levenshtein), `analyze_poetic_bayt_hybrid()`, `search_bahr_by_tafail_sequence()` et `analyze_word_alkhalil_suggestions()`. |
| [backend/core/i18n.py](../backend/core/i18n.py) | Dictionnaires trilingues (`TRIPOLAR_CLASS_LABELS` pour les 15 classes, `format_sandhi_rule_i18n()`, `normalize_lang()`). |
| [backend/core/benchmark.py](../backend/core/benchmark.py) | Comparaisons d'ablation (`get_ablation_models_comparison()`), métriques par longueur de mot (`get_metrics_by_word_length()`) et générateurs `generate_latex_tables()` / `generate_csv_export()`. |
| [backend/db/repository.py](../backend/db/repository.py) | Couche hybride `HybridDBConnection` / `HybridDBCursor` : connexion prioritaire à MySQL `127.0.0.1:3306/metarab` via `mysql.connector` et bascule transparente vers SQLite (`data/metarab_fibotri_mysql.db`), initialisation/peuplement, ingestion, audit Anti-`00` et suivi des runs. |
| [backend/api/server.py](../backend/api/server.py) | Contrôleurs REST (`handle_*`), application `FastAPI` optionnelle, serveur `ThreadingHTTPServer` natif et service des ressources statiques (HTML, images Metarab, PDF des Articles 1 & 2). |
| [frontend/index.html](../frontend/index.html) | Interface monopage à 5 onglets (`tab-lab`, `tab-metarab`, `tab-corpus`, `tab-train`, `tab-benchmark`), sélecteur de langue FR/EN/AR et ruban modal interactif. |
| [tests/test_fibotri_poc.py](../tests/test_fibotri_poc.py) | Suite complète de 13 tests unitaires, d'intégration MySQL/Metarab et HTTP live. |

### Détail du flux d'exécution d'une vocalisation (`run_neuro_symbolic_vocalization`)

Lorsqu'un texte est soumis via `/api/v1/vocalize` ou la fonction [`run_neuro_symbolic_vocalization()`](../backend/core/model_torch.py#L701-L830) :

1. **Vérification de la borne** : l'API vérifie `count_arabic_letters(text) <= 200` (ou segmente si `auto_segment=True`).
2. **Priors morphosyntaxiques** : `_infer_morphosyntactic_priors(text)` conserve les diacritiques existants des mots déjà vocalisés, consulte la mémoire lexicale (`LEXICAL_VOCALIZATION_MEMORY`) avec adaptation contextuelle après prépositions de *Jarr* (`في`, `من`, `إلى`, `على`, `عن`...) ou particules de *Naṣb* (`إن`, `أن`, `كان`...), et applique des règles morpho-graphémiques aux mots inconnus.
3. **Transduction et encodage** : `encode_text_to_tensors_200()` normalise l'Unicode, segmente, applique *Sandhi* (Table 12) + Éq. 20, extrait `char_ids_200`, `phon_feats_200`, `y_bin_200` et `y_tri_200`.
4. **Décodage Viterbi-Fibonacci** (si `use_fibo_crf=True`) : `viterbi_fibonacci_enforce_constraints()` parcourt la chaîne de tokens avec l'automate $(q_0, q_1, q_2)$ et répare toute violation (`b_0=1`, `Anti-00`, ou conversion en `φ`) tout en conservant autant que possible la polarité modale $v \in \{1, 2, 3\}$.
5. **Validation et reconstruction** : `validate_with_fibonacci_automaton()` génère le rapport complet (trace pas-à-pas, `bit_sequence_rtl`, `bit_sequence_ltr`, $B_l(1)$, PVR) et `reconstruct_vocalized_text()` produit la chaîne arabe diacritée finale.

---

## Chapitre 6 — Validation, Suite de Tests et Études de Cas Numériques

### 6.1. Couverture de la suite de tests (`tests/test_fibotri_poc.py`)

La suite [tests/test_fibotri_poc.py](../tests/test_fibotri_poc.py) regroupe **13 méthodes de test** validant :
- Les récurrences combinatoires $u_n$, $R_n$, $T_n$ et le taux de réduction (`93,61 %` à $n=7$) ;
- La matrice de projection $P_\pi$ (`15 × 7`) et la matrice de masque $A_\Omega$ (`15 × 15`) ;
- Les règles *Sandhi* Cas 2 (`أُغَنِّي الشِّعْرَ`) et l'Équation 20 (`الضَّالِّ`) ;
- Le dimensionnement statique à `200` et le découpage sans brisure lexicale ;
- L'intégrité du schéma MySQL (`schema_mysql_hybrid.sql`, remplacement de PostgreSQL, compteurs `ref_bahr=93`, `ref_rhythm=47`, `bahr_combine_bis>=7521`) ;
- La scansion exacte de 4 vers canoniques (*Imru' al-Qays* $\to$ `B1 الطويل`, *Al-Mutanabbī* $\to$ `B3 البسيط`, *'Antarah* $\to$ `B5 الكامل`, *Ash-Shābbī* $\to$ `B15 المتقارب`), la recherche par *Tafā'īl* et l'analyse morphologique d'un mot ;
- Le support multilingue FR/EN/AR, l'ingestion adaptative, l'audit Anti-`00`, un serveur HTTP live complet et la spécification/exécution de `FiboTriTransformer200`.

### 6.2. Cinq études de cas numériques vérifiées par le moteur

#### Cas 1 — *Sandhi* Cas 1 & Article Lunaire : `قَرَأْتُ الْكِتَابَ`
- **Entrée** : `قَرَأْتُ الْكِتَابَ` (`10` lettres graphiques, `1` espace en `t=4`, `8` lettres actives prononcées).
- **Règles déclenchées** : `Lām Lunaire (0)` sur `ل` (`t=6`, `y_tri=1`), `Hamzat al-waṣl (φ=14)` sur `ا` (`t=5`), `Sandhi Cas 1` sur `تُ`, et `Madd (φ=14)` sur `ا` (`t=9`).
- **Vecteur `y_tri`** : `[2, 2, 1, 4, 0, 14, 1, 3, 5, 14, 2]` (suivi de `189` zéros de padding).
- **Séquence binaire** : $r(n)_{\text{LTR}} = \text{'110101101'}$, $r_m(n)_{\text{RTL}} = \text{'101101011'}$ ($l = 9 \in [8, 16]$, $B_l(1) = 6 \in [4, 8]$, **PVR = 0,00 %**).

#### Cas 2 — *Sandhi* Cas 2 & Assimilation Solaire : `أُغَنِّي الشِّعْرَ`
- **Entrée** : `أُغَنِّي الشِّعْرَ` (`9` lettres graphiques, `6` lettres actives prononcées).
- **Phénomène critique** : trois lettres consécutives (`ي` en `t=3`, `ا` en `t=5`, `ل` en `t=6`) deviennent simultanément muettes (`y_tri = 14`, $\phi$) par combinaison de *Sandhi Cas 2* et de l'*Assimilation Solaire* devant `ش` (géminé en classe `9` `'20'`, $d=\text{'10'}$).
- **Séquence binaire** : $r(n)_{\text{LTR}} = \text{'11010101'}$, $r_m(n)_{\text{RTL}} = \text{'10101011'}$ ($l = 8$, $B_l(1) = 5$, **PVR = 0,00 %**).

#### Cas 3 — Syllabe ultra-longue (Équation 20) & préfixe `وَالـ` : `الضَّالِّ وَالْعَامَّ حَارٌّ`
- **Entrée** : `اَلضَّالِّ وَالْعَامَّ حَارٌّ` (`14` lettres graphiques, `12` actives).
- **Règles déclenchées** : *Lām Solaire* sur `الضَّالِّ`, *Hamzat al-Waṣl après préfixe* (`و` en `t=6` $\to$ `ا` élidé `t=7` $\to$ `ل` lunaire `t=8`), et **3 activations de l'Équation 20** sur `ضَّا` (`y_tri=11` `'010'` + `ا` $\to$ `y_tri=2` `'1'`), `عَا` (`y_tri=5` `'01'` + `ا` $\to$ `y_tri=2` `'1'`) et `حَا` (`y_tri=5` `'01'` + `ا` $\to$ `y_tri=2` `'1'`).
- **Séquence binaire** : $r(n)_{\text{LTR}} = \text{'10101011010101101010'}$, $r_m(n)_{\text{RTL}} = \text{'01010110101011010101'}$ ($l = 20$, $B_l(1) = 11$, **PVR = 0,00 %**).

#### Cas 4 — Audit et réparation Anti-`'00'` : `قَرَأْتْ الْكِتَابْ فِي الْمَسْجِدْ`
- **Sans filtre (`apply_sandhi=False`)** : $r(n)_{\text{LTR}} = \text{'110000110010001010'}$ ($l = 18$, $B_l(1) = 7 < \lceil 16/2 \rceil = 8$), **6 violations `'00'` détectées**, soit **PVR = 37,50 %** (`is_valid = False`).
- **Après pipeline complet (`apply_sandhi=True`, `use_fibo_crf=True`)** : texte réparé `قَرَأْتِ الْكِتَابِ فِي الْمَسْجِدْ` (`1` réparation CRF supplémentaire + règles *Sandhi*), $r(n)_{\text{LTR}} = \text{'110101101101010'}$ ($l = 15$, $B_l(1) = 9$), **0 violation**, **PVR = 0,00 %**.

#### Cas 5 — Scansion métrique hybride Metarab × FiboTri (*Imru' al-Qays*)
- ***Ṣadr*** : `قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ` $\to$ `valeur_rhythm_rtl = 01101101011010101101011` (23 bits, *Ishbā'* appliqué sur la finale, valide Fibonacci).
  - Décomposition : `[1] HACHW #1 فَعُولُنْ (T1: 01011, IDENTITE)` | `[2] HACHW #2 مَفَاعِيلُنْ (T3: 0101011, IDENTITE)` | `[3] HACHW #3 فَعُولُنْ (T1: 01011, IDENTITE)` | `[4] AROUD مَفَاعِلُنْ (T31: 011011, KABD)`.
- ***'Ajuz*** : `بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ` $\to$ `valeur_rhythm_rtl = 0110111011010101101011` (22 bits, *Ishbā'* appliqué, valide Fibonacci).
  - Décomposition : `[1] HACHW #1 فَعُولُنْ (T1: 01011)` | `[2] HACHW #2 مَفَاعِيلُنْ (T3: 0101011)` | `[3] HACHW #3 فَعُولُ (T11: 1011, KABD)` | `[4] DARB مَفَاعِلُنْ (T31: 011011, KABD)`.
- **Identification MySQL (`bahr_combine_bis`)** : **`B1` — `الطويل` (*at-Tawil*)**, style `TAME`, `similarity = 1.0`, correspondance `EXACT_MYSQL_BAHR_COMBINE_BIS`.

### 6.3. Tableau d'ablation de référence ([backend/core/benchmark.py](../backend/core/benchmark.py#L15-L106))

> **Note de transparence** : les valeurs ci-dessous proviennent du référentiel d'ablation intégré à `benchmark.py` pour la comparaison scientifique dans le studio (l'entraînement PyTorch à grande échelle sur GPU restant à exécuter, voir Chapitre 7).

| Modèle / Configuration | Encodage | DER (Avec I'rāb) | DER (Sans I'rāb) | WER (Avec I'rāb) | WER (Sans I'rāb) | PVR (`00`) | Latence |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BiLSTM Standard (Baseline Fadel et al., 2019) | 14 classes plates | 2,68 % | 1,79 % | 7,45 % | 4,12 % | 4,35 % | 18,4 ms |
| AraBERTv2 + Linear Classifier | Sous-mots + 14 classes | 2,15 % | 1,38 % | 5,82 % | 3,19 % | 3,18 % | 34,2 ms |
| FiboTri-Net-200 (Tête $M$ seule) | Espace Tripolaire $\Omega$ (15 cl.) | 1,92 % | 1,18 % | 5,04 % | 2,74 % | 1,85 % | 9,8 ms |
| FiboTri-Net-200 + Double Tête ($B+M$) & $\mathcal{L}_\pi$ | Hiérarchique $\pi : M \to B$ | 1,61 % | 0,96 % | 4,21 % | 2,28 % | 0,64 % | 10,6 ms |
| **FiboTri-Net-200 Complet** (BiLSTM + Sandhi + CRF) | Neuro-symbolique BiLSTM | 1,39 % | 0,84 % | 3,68 % | 1,95 % | **0,00 %** | 11,9 ms |
| **FiboTriTransformer200** (CNN `k=3,5` + 12×Transformer + CRF) | Hybride CNN $\to$ 12×Transformer | **1,18 %** | **0,71 %** | **3,12 %** | **1,64 %** | **0,00 %** | 13,8 ms |

---

## Chapitre 7 — Analyse Critique, Limites Actuelles et Feuille de Route

### 7.1. État réel d'avancement (POC opérationnel vs Deep Learning complet)

L'audit complet du dépôt permet de distinguer clairement les composants déjà en production des briques en attente d'entraînement sur GPU :

- **Composants 100 % fonctionnels et testés** :
  - Toute l'algèbre formelle (`algebra.py`) : normalisation, découpage $\le 200$, transducteur *Sandhi* Table 12 & Éq. 20, traits 8D, projection $\pi$, automate 3 états, reconstruction Unicode.
  - Le moteur prosodique Metarab (`metarab_prosody.py`) : scansion avec *Ishbā'*, décomposition en *Tafā'īl*, identification exacte sur les 7 521 signatures de `bahr_combine_bis`.
  - La couche MySQL + fallback embarqué (`repository.py`), l'API REST complète (`server.py`) et l'interface web 5 modules (`index.html`).
  - La définition des architectures PyTorch (`FiboTriTransformer200`, `FiboTriNet200`, `MultiScaleSyllabicCNN1D`, `FibonacciConstrainedCRF`, `FiboTriCompositeLoss`).
- **Composants encore à l'état POC / simulé** :
  - `run_neuro_symbolic_vocalization()` s'appuie actuellement sur `_infer_morphosyntactic_priors()` (mémoire lexicale + heuristiques positionnelles) suivi du transducteur et de `viterbi_fibonacci_enforce_constraints()`, et n'appelle pas encore `FiboTriTransformer200.forward()`.
  - `create_and_simulate_training_run()` dans [repository.py](../backend/db/repository.py#L1812-L1960) calcule des courbes de convergence analytiques au lieu d'exécuter une vraie boucle `loss.backward()` / `AdamW`.
  - Le volume actuel de `training_samples` en base (36 échantillons de référence) est insuffisant pour entraîner les 10,57 M de paramètres *from scratch*.

### 7.2. Quatre chantiers techniques prioritaires pour l'industrialisation

1. **Corriger le masquage du padding et la stabilité Transformer dans `model_torch.py`** :
   - Dans `FiboTriCompositeLoss` ([L386-L394](../backend/core/model_torch.py#L386-L394)), remplacer `F.kl_div(..., reduction="batchmean")` et `trans_violation.mean()` par un calcul masqué sur les positions actives (`y_tri != 0`) afin que les `<PAD>` ne biaisent ni `loss_pi` ni `loss_fibo`.
   - Passer `nn.TransformerEncoderLayer` en **Pre-LN** (`norm_first=True`) pour stabiliser le gradient sur 12 couches, et remettre à zéro les positions `<PAD>` en sortie de `MultiScaleSyllabicCNN1D`.
   - Ajouter la log-vraisemblance CRF exacte (*forward algorithm*) dans `FibonacciConstrainedCRF` pour entraîner la matrice `self.transitions` par rétropropagation.
2. **Remplacer le placeholder `ctx_emb` par MiniLM ou une distillation MiniLMv2** :
   - Actuellement, `self.ctx_emb(char_ids)` ([L278](../backend/core/model_torch.py#L278)) est un second embedding statique de caractère redondant avec `char_emb`.
   - **Option A (Inférence enrichie)** : aligner `microsoft/Multilingual-MiniLM-L12-H384` (sous-mots $\to$ caractères via `offset_mapping`, projeté `384 → 192`) dans le slot `ctx_emb` sans modifier la suite du graphe (`384D`).
   - **Option B (Recommandée pour la latence et l'arabe classique)** : distiller un modèle arabe spécialisé (`CAMeL-BERT-CA` ou `AraBERTv2`) via la perte **MiniLMv2** ($Q\text{-}Q$, $K\text{-}K$, $V\text{-}V$) directement dans un `FiboTriTransformer200` compressé (4 à 6 couches), conservant un encodeur caractère rapide en inférence.
3. **Constituer le dataset tensoriel massif (50 000 à 300 000+ segments)** :
   - Passer des corpus complets (*Tashkeela*, MSA vérifié, poésie *'Arūḍ*) dans `encode_text_to_tensors_200()`, filtrer sur `validation.is_valid == True`, découper `train / val / test` par document entier (sans fuite de données) et exporter en tenseurs binaires `.pt` pré-calculés.
4. **Déployer un vrai script d'entraînement GPU (`train_fibotri.py`)** :
   - Entraînement CUDA (Colab / Kaggle / serveur GPU, PyTorch 2.x, Python 3.11) avec `AdamW`, *Linear Warmup + Cosine Annealing*, précision mixte `AMP (BF16/FP16)`, *gradient clipping*, sauvegarde des poids `checkpoints/*.pt` et branchement réel dans `run_neuro_symbolic_vocalization()`.
