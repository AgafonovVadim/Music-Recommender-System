# Music Recommender System on the Yambda Dataset

## Project Description
This project builds and evaluates a **music recommender system** on **Yambda**, Yandex's large-scale open dataset of music listening events. The work covers the full pipeline: exploratory data analysis, a data-quality audit, preprocessing, three recommendation algorithms drawn from **different model families**, and a seven-metric evaluation that measures not only accuracy but also novelty, diversity and catalogue coverage.

All three recommenders are implemented **from scratch in NumPy and SciPy** — no `implicit`, no RecBole, no LightFM. The goal was to understand the algorithms rather than call them.

Key features include:
- Streaming ingestion of the Yambda listening log straight from the Hugging Face Hub.
- A data-quality report covering duplicates, outliers and interaction sparsity.
- Three algorithms from three distinct families: non-personalised, neighbourhood-based and linear autoencoder.
- Beyond-accuracy metrics that expose the popularity bias a Precision-only evaluation would hide.
- A time-based split that respects the causal order of events instead of leaking the future into training.

---

## Features

1. **Non-Personalised Baseline — MostPop**
   - Ranks items purely by global interaction count.
   - Serves as the floor every personalised model must beat, and as a reference point for novelty and coverage.

2. **Neighbourhood Model — ItemKNN**
   - Cosine item-item similarity computed on the L2-normalised item×user matrix.
   - Each similarity row truncated to its top *k = 100* neighbours to keep the model sparse and fast.
   - Scores a user by projecting their interaction vector through the similarity matrix.

3. **Linear Autoencoder — EASE^R**
   - Closed-form solution: `B = -P / diag(P)` where `P = (XᵀX + λI)⁻¹`, with the diagonal zeroed to forbid self-recommendation.
   - Regularisation `λ = 300`.
   - No gradient descent, no epochs — a single matrix inversion yields the full item-item weight matrix.

4. **Time-Aware Evaluation Protocol**
   - Global timestamp quantile split into train / validation / test at the 80th and 90th percentiles.
   - Items already seen in training are masked out with `-inf` before ranking, so the models cannot score trivially by repetition.

5. **Seven-Metric Assessment**
   - Accuracy: Precision@10, Recall@10.
   - Ranking quality: MAP@10, NDCG@10.
   - Beyond-accuracy: Novelty (mean self-information of recommended items), Diversity (1 − mean pairwise similarity), Coverage (share of the catalogue ever recommended).

---

## Dataset

**Yambda** — an open music-recommendation dataset released by Yandex, containing listening events from Yandex Music. It is deliberately chosen over MovieLens and over Kaggle datasets, which already have published EDA and baselines.

Loaded via the Hugging Face `datasets` library; no manual download is required.

```python
load_dataset("yandex/yambda", data_dir="flat/50m",
             data_files="listens.parquet", split="train[:1%]")
```

**Schema**

| Column | Description |
|---|---|
| `uid` | User identifier |
| `item_id` | Track identifier |
| `timestamp` | Relative integer event time |
| `is_organic` | `1` — user-initiated, `0` — recommendation-driven |
| `played_ratio_pct` | Percentage of the track actually played |
| `track_length_seconds` | Track duration |

**Loaded slice**

| Statistic | Value |
|---|---|
| Events | 464 672 |
| Unique users | 104 |
| Unique tracks | 64 810 |
| Timestamp range | 75 – 25 999 975 |

---

## Requirements

- Python 3.9+
- `datasets` (Hugging Face)
- `numpy`
- `pandas`
- `scipy`
- `matplotlib`
- `tqdm`

---

## Usage

### **1. Open the Notebook**
```bash
jupyter notebook yambda_eda_recsys.ipynb
```

### **2. Load the Data**
The first cells stream the Yambda slice from the Hugging Face Hub into the local `datasets` cache. No credentials are needed.

### **3. Run the EDA**
Four diagnostic plots are produced:
- Distribution of interactions per user (clipped at the 99th percentile).
- Distribution of interactions per track.
- Organic vs recommendation-driven event share.
- Distribution of `played_ratio_pct`.

### **4. Preprocess**
`preprocess_with_report()` deduplicates, drops impossible play ratios and applies a 5-interaction floor on both users and items, returning a machine-readable report:
```plaintext
initial_rows: 464672   duplicates: 2726   bad_played: 51
users_before: 104   -> users_kept: 104
items_before: 64809 -> items_kept: 19558
final_rows: 385823  rows_removed: 78849
```

### **5. Train and Evaluate**
The models are fitted on the training CSR matrix and scored at K = 10:
```plaintext
Train 308658 | Val 38582 | Test 38583
CSR shape (95, 18628), nnz=68762
```

---

## Exploratory Data Analysis

The EDA confirms the two structural properties that define nearly every recommendation problem:

- **A long tail of users.** Most listeners generate relatively few events while a small group of heavy users dominates the log — so any user-averaged metric is driven by a minority of behaviour.
- **A long tail of items.** A handful of tracks are streamed constantly while the vast majority are rare. This is the popularity bias that MostPop exploits and that beyond-accuracy metrics are designed to detect.
- **Organic vs recommendation-driven split** quantifies how much of the observed behaviour is itself the output of an existing recommender — a feedback loop worth being aware of when interpreting results.
- **Play-ratio distribution** shows how often tracks are listened to completion, the natural basis for converting raw events into graded implicit feedback.

**Data quality**

| Check | Result |
|---|---|
| Exact duplicate rows | 2 726 removed |
| Invalid `played_ratio_pct` (< 0 or > 150) | 51 removed |
| Users below the 5-interaction floor | 0 removed |
| Items below the 5-interaction floor | 45 251 removed (≈ 70 % of the catalogue) |

The item filter is by far the most aggressive step: roughly seven out of ten tracks in the slice are simply too rare to model, which is exactly why sparsity is the central difficulty here.

---

## Key Results

Evaluated at **K = 10** over 89 users present in both the training index and the test window.

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Novelty | Diversity | Coverage |
|---|---|---|---|---|---|---|---|
| MostPop | 0.0258 | 0.0032 | 0.0556 | 0.0868 | 9.96 | 0.905 | 0.0027 |
| ItemKNN | 0.0045 | 0.0005 | 0.0206 | 0.0265 | **13.87** | 0.342 | **0.0318** |
| **EASE^R** | **0.0449** | **0.0099** | **0.0905** | **0.1423** | 11.68 | **0.912** | 0.0219 |

**Interpretation**

- **EASE^R wins on every accuracy and ranking metric**, roughly *1.7×* MostPop on Precision@10 and *1.6×* on NDCG@10 — and it does so while *also* scoring highest on diversity and eight times higher on coverage. The closed-form linear autoencoder captures item co-occurrence structure that neither the popularity baseline nor the truncated neighbourhood model can express.
- **MostPop is a deceptively strong baseline.** Its coverage of 0.27 % means it recommends roughly 51 distinct tracks to the entire user base. Accuracy metrics alone would not reveal this; coverage does. This is precisely why beyond-accuracy metrics belong in the evaluation.
- **ItemKNN underperforms the popularity baseline** on every accuracy metric while posting the highest novelty score. High novelty with low precision is not a virtue — it means the model is confidently recommending obscure items nobody wants. The top-*k* similarity truncation retains the self-similarity diagonal, which consumes a neighbour slot per row and distorts the similarity mass; correcting this is the first item on the improvement list.
- **Novelty and accuracy trade off cleanly** across the three models, reproducing the classic accuracy–serendipity tension in recommender research.

---

## Future Improvements

1. **Fix the ItemKNN Diagonal**: zero the self-similarity before top-*k* truncation, so every retained neighbour is an actual neighbour. This alone should move ItemKNN above the MostPop baseline.
2. **Sample Users, Not Rows**: the current slice takes the first 1 % of a `uid`-sorted file, yielding many events across few users. Sampling by user ID would give a far more representative population and make the metrics generalise.
3. **Graded Implicit Feedback**: `played_ratio_pct` is analysed but never used as signal. Weighting interactions by completion rate — or filtering out skips outright — would sharpen the training matrix considerably.
4. **Use the Validation Split**: the validation window is constructed but never consumed. Tuning `λ` for EASE^R and *k* for ItemKNN on it should yield free gains.
5. **Add a Latent-Factor Family**: implicit-ALS or BPR-MF would introduce a third modelling paradigm and give EASE^R a genuine competitor.
6. **Evaluate at Multiple Cut-offs**: reporting @5 / @10 / @20 would reveal whether EASE^R's advantage is concentrated at the top of the ranking or holds throughout it.
7. **Add Serendipity**: with MostPop available as the unpersonalised reference, serendipity is directly computable and would complete the beyond-accuracy picture.

---

## License
This project is licensed under the [GNU General Public License v3.0](LICENSE).

---

## Acknowledgments

Special thanks to **Yandex** for openly releasing the **Yambda** dataset, and to **SciPy** and **NumPy**, whose sparse linear algebra made implementing EASE^R and ItemKNN from first principles practical.
