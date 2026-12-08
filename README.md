# Clinical Differential Diagnosis with Hybrid RAG & Knowledge Distillation (Ministral-3-3B)

A lightweight, retrieval-augmented clinical reasoning assistant fine-tuned via **Knowledge Distillation** and **RAFT (Retrieval-Augmented Fine-Tuning)** to diagnose **30 tropical and infectious diseases** from unstructured clinical case reports.

---

## Overview

Small language models (3B parameters) often struggle to synthesize long, noisy clinical case narratives alongside retrieved medical literature—frequently suffering from context distraction when paired naively with Retrieval-Augmented Generation (RAG). 

To solve this, this project builds an end-to-end clinical NLP pipeline:
1. **MultiCaRe Data Curation:** Filtered about **5,000 records** covering **30 tropical and infectious diseases**, strictly partitioned by `article_id` and `case_id` to guarantee zero data leakage.
2. **Hybrid Retrieval + Reranking:** Combines dense vector search (**ChromaDB**) and sparse lexical matching (**BM25**) via Reciprocal Rank Fusion (**RRF**), followed by a cross-encoder **Reranker** to extract the **top-3** most relevant reference documents.
3. **Teacher-Student Distillation (ChatGPT → Ministral-3-3B):** Distills structured, evidence-grounded diagnostic reasoning traces from ChatGPT into **Ministral-3-3B** using structured XML output tags (`<clinical_reasoning>`, `<primary_diagnosis>`, `<differential_diagnosis>`).
4. **Retrieval-Augmented Fine-Tuning (RAFT):** Trains Ministral-3-3B directly with top-3 hybrid-retrieved contexts so the model learns to filter irrelevant distractors and ground its diagnosis strictly in patient findings.

---

## Dataset & Split Statistics

The dataset is curated from the **MultiCaRe** multimodal clinical case repository across **30 tropical and infectious diseases** (e.g., *Actinomycosis, Tuberculosis, Malaria, Dengue, Leishmaniasis, Chagas Disease, Leprosy, Schistosomiasis, Echinococcosis, Buruli Ulcer, Chikungunya, Lymphatic Filariasis*, etc.).

- **Source Records:** ~5,000 case-image entries filtered from MultiCaRe.
- **Leakage-Free Partitioning:** Grouped and split strictly by `article_id` and `case_id` (0% patient/article overlap across splits) and canonicalized to standardized disease labels.

| Subset | Raw Unique Cases | Cleaned / Active Samples | File Location | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| **RAG Knowledge Base** | 1,798 | 1,798 | `hybrid_chromaDB/` | Indexed reference corpus for dense + BM25 retrieval |
| **Fine-Tuning Set** | 2,608 | 2,433 | `dataset/cleaned_finetune.csv` & `dataset/cleaned_finetune_with_llm.csv` | Teacher distillation (ChatGPT) & Student SFT/RAFT training |
| **Test Set** | 499 | 489 | `dataset/cleaned_test.csv` | Held-out benchmark evaluation |
| **Total** | **4,905** | **4,720** | — | **30 Tropical & Infectious Diseases** |

---

## Pipeline Architecture

```text
                       ┌──────────────────────────────────────┐
                       │      MultiCaRe Dataset (~5,000)      │
                       │   30 Tropical / Infectious Diseases  │
                       └──────────────────┬───────────────────┘
                                          │ Split (Zero Overlap)
              ┌───────────────────────────┼───────────────────────────┐
              ▼                           ▼                           ▼
   ┌─────────────────────┐     ┌─────────────────────┐     ┌─────────────────────┐
   │  RAG Corpus (1,798) │     │ Finetune (2,433)    │     │   Test Set (489)    │
   └──────────┬──────────┘     └──────────┬──────────┘     └──────────┬──────────┘
              │                           │                           │
              │ Index (ChromaDB + BM25)   │ Hybrid RAG (Top-3)        │ Hybrid RAG (Top-3)
              └──────────────┬────────────┴──────────────┬────────────┘
                             ▼                           ▼
                  ┌─────────────────────┐                │
                  │  Teacher (ChatGPT)  │                │
                  │  Generates XML CoT  │                │
                  └──────────┬──────────┘                │
                             │ Distillation (RAFT)       │
                             ▼                           ▼
                  ┌───────────────────────────────────────────┐
                  │        Fine-Tuned Ministral-3-3B          │
                  │  <clinical_reasoning>                     │
                  │  <primary_diagnosis>                      │
                  │  <differential_diagnosis>                 │
                  └───────────────────────────────────────────┘
```

### Structured Output Format
Both teacher distillation targets and student inference outputs follow a strict XML schema to ensure deterministic parsing and clinical interpretability:

```xml
<clinical_reasoning>
Concise 3–4 sentence synthesis covering: (1) host & epidemiological risk profile,
(2) confirmatory objective findings (PCR, microscopy, serology, histopathology), and
(3) pertinent negatives ruling out competing differential diagnoses.
</clinical_reasoning>
<primary_diagnosis>
Canonical Disease Name
</primary_diagnosis>
<differential_diagnosis>
Rank 1: [Primary Diagnosis] | Supporting: [...] | Against/Missing: [...]
Rank 2: [Differential 2]    | Supporting: [...] | Against/Missing: [...]
Rank 3: [Differential 3]    | Supporting: [...] | Against/Missing: [...]
</differential_diagnosis>
```

---

## Experimental Results

Models were evaluated on the held-out test set (`dataset/cleaned_test.csv`, **489 unique clinical cases**) across three metrics:
- **Top-1 Accuracy:** Canonical disease match on `<primary_diagnosis>`.
- **Top-3 Accuracy:** Canonical disease match within `<differential_diagnosis>`.
- **Reasoning Recall:** Clinical evidence recall measuring the fraction of key clinical terms from the source case report captured inside `<clinical_reasoning>`.

| Pipeline Configuration | Top-1 Accuracy | Top-3 Accuracy | Reasoning Recall | Output File |
| :--- | :---: | :---: | :---: | :--- |
| **Base Model (Ministral-3-3B), No RAG** | 40.1% | 51.9% | 19.2% | `dataset/generation_RAG.csv` |
| **Base Model (Ministral-3-3B) + Hybrid RAG (Top-3)** | 38.9% | 48.9% | 19.5% | `dataset/generation_RAG.csv` |
| **Fine-Tuned (Distilled RAFT) + Hybrid RAG (Top-3)** | **69.5%** | **79.4%** | **29.6%** | `dataset/generated_diagnosis.csv` |

### Key Takeaways
- **Hybrid RAG Hurts Untuned 3B Models (-1.2% Top-1):** Feeding 3 retrieved clinical documents directly into the base `Ministral-3-3B` model drops Top-1 accuracy from `40.1%` to `38.9%` due to context distraction from overlapping tropical disease symptoms.
- **Distillation + RAFT Unlocks RAG Gains (+30.6% Top-1):** Fine-tuning `Ministral-3-3B` on ChatGPT-distilled reasoning traces with top-3 hybrid-retrieved contexts boosts Top-1 accuracy to **69.5%** (+29.4% over Base without RAG, +30.6% over Base + Hybrid RAG) and Top-3 accuracy to **79.4%**.
- **Stronger Clinical Evidence Grounding (+10.4% Reasoning Recall):** Reasoning Recall rises from `19.2%` (Base, No RAG) and `19.5%` (Base + Hybrid RAG) to **29.6%**, demonstrating that the fine-tuned student retains significantly more patient-specific clinical findings and diagnostic evidence in its chain-of-thought.

---

## Repository Structure

```text
├── codes/
│   ├── lastest_ministral_3.py            # Training (QLoRA/RAFT), inference & evaluation pipeline
│   └── latest_RAG.ipynb                  # Hybrid RAG (ChromaDB + BM25 + Reranker) & distillation notebook
├── dataset/
│   ├── cleaned_finetune.csv              # Cleaned fine-tuning split (clinical cases + retrieved contexts)
│   ├── cleaned_finetune_with_llm.csv     # Fine-tuning split enriched with ChatGPT XML reasoning traces
│   ├── cleaned_test.csv                  # Held-out test split with top-3 retrieved contexts
│   ├── generated_diagnosis.csv           # Baseline evaluation predictions (Fine-tuned RAFT + Hybrid RAG)
│   ├── generation_RAG.csv                # Baseline evaluation predictions (Base model + Naive RAG + Hybrid RAG)
│   └── finetuned_only.csv                # Final evaluation predictions (Fine-tuned RAFT)
└── hybrid_chromaDB/
    ├── chroma.sqlite3                    # Persistent ChromaDB vector store for the RAG corpus
    └── cleaned_finetune.csv              # Indexed reference metadata
```

---

## Getting Started

### 1. Installation
```bash
git clone [https://github.com/TBao-THUer/Medical-Multimodal-AI-System.git](https://github.com/TBao-THUer/Medical-Multimodal-AI-System.git)
cd Medical-Multimodal-AI-System
pip install torch transformers peft trl datasets chromadb rank_bm25 sentence-transformers pandas
```

### 2. Hybrid Retrieval & Teacher Distillation
Open and run `codes/latest_RAG.ipynb`:
- Build or query the persistent vector index in `hybrid_chromaDB/` alongside BM25 and the cross-encoder reranker.
- Generate top-3 retrieved clinical contexts for `dataset/cleaned_finetune.csv` and `dataset/cleaned_test.csv`.
- Distill structured XML diagnostic traces from ChatGPT into `dataset/cleaned_finetune_with_llm.csv`.

### 3. Fine-Tuning & Evaluation (Ministral-3-3B)
Run `codes/lastest_ministral_3.py` to execute QLoRA/RAFT fine-tuning on `dataset/cleaned_finetune_with_llm.csv` and benchmark Top-1, Top-3, and Reasoning Recall on `dataset/cleaned_test.csv`:
```bash
python codes/lastest_ministral_3.py
```

---

## Model Weights
The fine-tuned LoRA adapter weights are hosted separately on Hugging Face Hub (`TBao-THUer/ministral-3-3b-clinical-lora`) and can be loaded directly on top of `mistralai/Ministral-3-3B-Instruct-2512` using `peft`.
