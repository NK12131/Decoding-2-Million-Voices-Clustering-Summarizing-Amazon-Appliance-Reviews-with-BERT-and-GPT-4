# Smart Reviews, Smarter Decisions: Mining Amazon Appliance Feedback with BERT and GPT-4

**Product Analysis and Consumer Insights Through Reviews Clustering and Summarization**

---

## Overview

Manually reading thousands of product reviews is impractical. Traditional sentiment analysis tells you *if* customers are happy not *why*, or *which product* they're talking about. This project bridges that gap.

Using **2M+ Amazon appliance reviews**, we built an end-to-end NLP pipeline that clusters semantically similar reviews, auto-labels product subcategories, and generates structured positive/negative summaries turning raw unstructured feedback into actionable consumer intelligence.

---

## Author
Nithin Kumar

---

## Dataset

**Source:** [Amazon Reviews Dataset 2023](https://amazon-reviews-2023.github.io/) compiled by UCSD's McAuley Lab

**Subset:** Appliances category

**Raw size:** 2,128,605 reviews | 10 features

**Working sample:** 153,000 verified-purchase reviews (columns used: `rating`, `text`)

- Positive reviews (rating > 3): **1,694,441**
- Negative reviews (rating ≤ 3): **434,164**

---

## Project Structure

```
01-Preprocessing.ipynb      # Data loading, filtering, BERT embedding generation
02-Word_Cloud.ipynb         # EDA word clouds for positive and negative reviews
03-Visualisation.ipynb      # Dimensionality reduction: UMAP, t-SNE (2D/3D), PCA
04-Clustering.ipynb         # K-Means clustering + GPT-4 cluster labeling
05-Summarization.ipynb      # GPT-4 positive/negative aspect summarization per cluster
```

---

## Pipeline

### 1. Preprocessing (`01-Preprocessing.ipynb`)
- Filtered to **verified purchases only** to ensure review authenticity
- Sampled 153,000 reviews for computational feasibility
- Generated **768-dimensional BERT embeddings** (`bert-base-uncased`) via mean pooling over the last hidden state
- Exported embeddings to `df_features.csv` for downstream use

### 2. Exploratory Analysis Word Clouds (`02-Word_Cloud.ipynb`)
- Tokenized reviews using spaCy with English stopword removal
- Generated word clouds for positive and negative review sets
- Key findings:
  - **Positive:** "easy," "install," "perfect," "fit," "works great" → customers value ease of use and reliability
  - **Negative:** "disappointed," "cheap," "waste," "replacement" → quality and compatibility are recurring pain points
- Additional word clouds filtered on positive/negative lexicons for deeper signal

### 3. Visualization (`03-Visualisation.ipynb`)
- Applied three dimensionality reduction techniques on BERT embeddings:
  - **UMAP** (cosine metric, n_neighbors=15) — dense center, limited global structure
  - **t-SNE** (2D & 3D, perplexity=50) — no clear separation; saved as `reduced_embeddings_tsne.npy`
  - **PCA** (2D) — similar lack of defined boundaries
- Finding: high-dimensional semantic embeddings from appliance reviews don't form visually separable clusters, motivating algorithmic clustering over visual inspection

### 4. Clustering & Labeling (`04-Clustering.ipynb`)
- Ran **Elbow Method** over k = 1–120; no clear elbow point identified
- Applied **K-Means with k=144** on t-SNE reduced embeddings
- Filtered clusters to retain only those with **≥1,500 instances** (most informative groupings)
- Used **GPT-4o-mini** to auto-generate descriptive labels for each cluster
- Result: **90 unique labeled product subcategories** e.g., *Coffee Makers*, *Water Filters*, *Cooktop Protectors*, *Washing Machines*, *Air Filters*

> Other methods explored: DBSCAN (insufficient granularity), Hierarchical Agglomerative Clustering (crashed due to memory constraints)

### 5. Summarization (`05-Summarization.ipynb`)
- For each of the 90 labeled clusters, prompted **GPT-4o-mini** to generate structured summaries highlighting:
  - ✅ Positive aspects (what customers love)
  - ❌ Negative aspects (recurring complaints and issues)
- Summaries give product managers and marketing teams direct, scannable insights per product category

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data Processing | Python, pandas |
| NLP / Embeddings | HuggingFace Transformers (`bert-base-uncased`), PyTorch, spaCy, NLTK |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Dimensionality Reduction | UMAP, scikit-learn (t-SNE, PCA) |
| Clustering | scikit-learn (K-Means) |
| LLM (Labeling + Summarization) | OpenAI GPT-4 / GPT-4o-mini |

---

## Key Results

- Processed and embedded **153,000 reviews** into 768-dimensional BERT vectors
- Clustered into **144 groups** retained **90 meaningful product subcategories** after size filtering
- Generated **positive/negative summaries** for all 90 categories, ready for stakeholder consumption
- Identified actionable themes: ease of installation, filter compatibility, product durability, packaging issues

---

## Limitations

- Cluster boundaries may overlap; smaller niche subcategories may be absorbed into larger clusters
- GPT-generated labels and summaries carry a risk of hallucination or misrepresentation
- No quantitative clustering validation metrics (e.g., silhouette score) were applied

---

## Future Work

- Add **interactive dashboards** (Tableau / Plotly) for stakeholder exploration
- Build a **real-time review monitoring pipeline** with auto-updating summaries
- Explore **fine-tuned domain-specific embeddings** for better cluster separation in appliance reviews

---
