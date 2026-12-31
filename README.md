# Clinical Differential Diagnosis with Hybrid RAG, RAFT & Routed 3-Debate Multi-Agent (Ministral-3-3B)

A lightweight, evidence-grounded clinical reasoning assistant combining **Hybrid RAG**, **RAFT (Retrieval-Augmented Fine-Tuning)**, **Teacher-Student Knowledge Distillation**, and a **Routed 3-Debate Multi-Agent** architecture to diagnose **30 infectious and tropical diseases** from unstructured clinical case reports.

---

## Overview

Small language models (3B parameters) often struggle to synthesize long, noisy clinical case narratives alongside retrieved medical literature—frequently suffering from context distraction, co-infection confusion, and out-of-taxonomy predictions.

To address this, this project implements an end-to-end clinical NLP and multi-agent pipeline:
1. **Leakage-Free MultiCaRe Data Curation:** Curated **4,886 active unique clinical cases** across **30 infectious and tropical diseases** (with ~29.6% multimodal cases containing clinical/radiological imagery), strictly partitioned with **0% `case_id` and `article_id` overlap** across RAG, Fine-Tuning, and Test splits.
2. **Hybrid Retrieval + Reranking (`naive_rag` $\rightarrow$ `hybrid_rag`):** Combines dense vector search (**ChromaDB**) and sparse lexical matching (**BM25**) via Reciprocal Rank Fusion (**RRF**), followed by a **MedCPT** cross-encoder **Reranker** to retrieve the **top-3** most relevant reference cases.
3. **Teacher-Student Distillation & RAFT (`Ministral-3-3B`):** Distills structured, evidence-grounded reasoning traces into **Ministral-3-3B** using strict XML output tags (`<clinical_reasoning>`, `<primary_diagnosis>`, `<differential_diagnosis>`). Trained on `raft_dataset.csv` (**2,157 cases**: **79.8%** with top-3 hybrid-retrieved contexts including distractors, **20.2%** closed-book) so the model learns to filter irrelevant distractors and ground diagnoses in patient findings.
4. **Routed 3-Debate Multi-Agent Architecture:** Routes **67.5% (334/495)** of routine cases through the fast **RAFT** path while escalating **32.5% (161/495)** complex cases (hard cases or predictions falling into 8 low-F1 diseases with F1 < 0.60) to a **3-Debate specialist panel** (**Mistral**, **Qwen**, **Llama**) audited by an **SFT + DPO Judge Model** with `<critique_audit>`.

---

## Dataset & Split Statistics

The dataset is curated from the **MultiCaRe** multimodal clinical case repository across **30 infectious and tropical diseases**:
> *Actinomycosis, Aspergillosis, Bacteremia, Brucellosis, COVID-19, Cryptococcosis, Cysticercosis, Dengue, Echinococcosis, Empyema, Endophthalmitis, HIV Infection, Hepatitis B, Hepatitis C, Herpes Zoster, Histoplasmosis, Infective Endocarditis, Influenza, Leishmaniasis, Liver Abscess, Malaria, Meningitis, Mucormycosis, Nocardiosis, Osteomyelitis, Peritonitis, Pneumonia, Sepsis, Syphilis, Tuberculosis.*

- **Zero Leakage Guarantee:** Verified **0 overlapping `case_id`** and **0 overlapping non-null `article_id`** across `cleaned_rag.csv`, `raft_dataset.csv`, and `cleaned_test.csv`.
- **Multimodal Coverage:** **1,448 / 4,886 cases (29.6%)** include paired clinical/radiological image paths.
- **RAFT Context Mix (`raft_dataset.csv`):** **1,722** context-augmented samples (`use_ctx = True`, 79.8%) and **435** closed-book samples (`use_ctx = False`, 20.2%).

| Subset | Unique Cases | Unique Articles *(non-null)* | Cases with Images | File Location | Purpose |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **RAG Knowledge Base** | 2,234 | 645 | 663 (29.7%) | `dataset/cleaned_rag.csv` | Indexed reference corpus for ChromaDB + BM25 retrieval |
| **Fine-Tuning Pool (Raw)** | 2,245 | — | — | `dataset/cleaned_finetune.csv` | Raw fine-tuning split with `naive_rag` & `hybrid_rag` contexts |
| **RAFT Training Set (Active)** | 2,157 | 617 | 646 (29.9%) | `dataset/raft_dataset.csv` | Teacher distillation & Student SFT/RAFT/DPO training |
| **Held-Out Test Set** | 495 | 137 | 139 (28.1%) | `dataset/cleaned_test.csv` | Held-out benchmark evaluation across 30 diseases |
| **Total (Active Splits)** | **4,886** | **1,399** | **1,448 (29.6%)** | — | **30 Infectious & Tropical Diseases** |

---

## Pipeline Architecture

```text
                       ┌──────────────────────────────────────────┐
                       │     MultiCaRe Dataset (4,886 Active)     │
                       │    30 Infectious & Tropical Diseases     │
                       └────────────────────┬─────────────────────┘
                                            │ Zero-Overlap Split
               ┌────────────────────────────┼────────────────────────────┐
               ▼                            ▼                            ▼
    ┌─────────────────────┐      ┌─────────────────────┐      ┌─────────────────────┐
    │ RAG Corpus (2,234)  │      │ RAFT Train (2,157)  │      │   Test Set (495)    │
    │  ChromaDB + BM25    │      │ 79.8% ctx / 20.2% ∅ │      │  Held-out Benchmark │
    └──────────┬──────────┘      └──────────┬──────────┘      └──────────┬──────────┘
               │                            │                            │
               │   Hybrid RAG (Dense + BM25 + RRF + MedCPT Reranker)     │
               └───────────────┬────────────┴───────────────┬────────────┘
                               ▼                            ▼
                    ┌─────────────────────┐      ┌─────────────────────┐
                    │  Fine-Tuned RAFT    │      │  Evidence Extractor │
                    │  (Ministral-3-3B)   │      │ (Pertinent Neg.)    │
                    └──────────┬──────────┘      └──────────┬──────────┘
                               │                            │
                               ▼                            │
                    ┌─────────────────────┐                 │
                    │   Router / Triage   │                 │
                    │ Hard OR F1 < 0.60   │                 │
                    └─────────┬─┬─────────┘                 │
         Fast Path (67.5%)    │ │ Deep Path (32.5%)         │
         334 / 495 cases      │ │ 161 / 495 cases           │
         ┌────────────────────┘ └───────────┐               │
         ▼                                  ▼               ▼
┌─────────────────┐              ┌───────────────────────────────────┐
│  Final Output   │              │     3-Debate Specialist Panel     │
│  (RAFT Draft)   │              │   (Mistral / Qwen / Llama + Ev.)  │
└─────────────────┘              └─────────────────┬─────────────────┘
                                                   ▼
                                 ┌───────────────────────────────────┐
                                 │     Judge Model (SFT + DPO)       │
                                 │   <critique_audit> KEEP / REVISE  │
                                 └─────────────────┬─────────────────┘
                                                   ▼
                                        ┌─────────────────────┐
                                        │    Final Output     │
                                        └─────────────────────┘
```

### Structured Output Format
Both teacher distillation targets and student inference outputs follow a strict XML schema to ensure deterministic parsing and clinical interpretability:

```xml
<critique_audit> <!-- Included on Deep Path (3-Debate + Judge) -->
- Consensus & Discrepancies: ...
- Evidence Check: ...
- Verdict: KEEP | REVISE (from X to Y)
</critique_audit>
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

## Experimental Results (`n = 495`, 30 Diseases)

### 1. Retrieval Evaluation: `naive_rag` vs `hybrid_rag` (Top-3 Chunks)

Evaluated directly on `dataset/generation_RAG.csv` (`n = 495` held-out test cases):

| Retrieval Method | Hit@1 | Hit@3 | Precision@3 | MRR@3 | NDCG@3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`naive_rag`** | 55.56% | 72.73% | 50.24% | 63.30% | 65.45% |
| **`hybrid_rag` (Dense + BM25 + RRF + Reranker)** | **59.19%** | **75.15%** | **53.74%** | **66.13%** | **68.17%** |
| **Gain (`hybrid` - `naive`)** | **+3.63%** | **+2.42%** | **+3.50%** | **+2.83%** | **+2.72%** |

### 2. Generation & Multi-Agent Evaluation

Evaluated with strict XML tag extraction (`<primary_diagnosis>` for Top-1; `<differential_diagnosis>` for Top-3) mapped to the 30 canonical disease labels across `generation_RAG.csv`, `finetuned_raft.csv`, and `agent_output.csv`:

| Pipeline Configuration | Top-1 | Top-3 | Macro F1 | Weighted F1 | Macro Prec | Macro Rec | Reasoning Recall | Unparsed Top-1 | XML 6-Tag | Output File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base Model (No RAG)** | 45.05% | 58.38% | 53.93% | 54.62% | 71.04% | 47.91% | 46.73% | 177/495 (35.8%) | 98.8% | `generation_RAG.csv` |
| **Base + Naive RAG (Top-3)** | 53.94% | 67.68% | 57.74% | 62.24% | 72.11% | 51.18% | 44.95% | 135/495 (27.3%) | 99.6% | `generation_RAG.csv` |
| **Base + Hybrid RAG (Top-3)** | 58.38% | 70.91% | 61.34% | 65.70% | 71.34% | 56.41% | 45.86% | 114/495 (23.0%) | 99.8% | `generation_RAG.csv` |
| **Finetune Only (No RAG)** | 62.83% | 70.51% | 60.56% | 68.15% | 70.69% | 55.40% | 56.73% | 76/495 (15.4%) | **100.0%** | `finetuned_raft.csv` |
| **RAFT Model (`Ministral-3-3B`)** | **73.33%** | 79.80% | **70.96%** | **77.28%** | **80.38%** | **65.19%** | 59.64% | 56/495 (11.3%) | **100.0%** | `finetuned_raft.csv` |
| **Routed 3-Debate (Final)** | 70.71% | **81.82%** | 65.28% | 73.43% | 77.22% | 58.87% | **67.92%** | **55/495 (11.1%)** | 97.8% | `agent_output.csv` |

### Key Takeaways & Error Analysis
- **Hybrid RAG Outperforms Naive RAG End-to-End:** `hybrid_rag` improves retrieval across all metrics (**+3.63% Hit@1**, **+3.50% Precision@3**), translating directly into a **+4.44% Top-1** gain over Base + Naive RAG (`53.94%` $\rightarrow$ `58.38%`) and **+13.33% Top-1** over Base without RAG (`45.05%` $\rightarrow$ `58.38%`).
- **RAFT Is the Strongest Single-Model Backbone:** Training `Ministral-3-3B` with distilled XML traces and top-3 hybrid contexts achieves **100% 6-tag XML compliance**, **73.33% Top-1**, **70.96% Macro F1**, and **77.28% Weighted F1**—beating Finetune Only by **+10.50% Top-1** and **+10.40% Macro F1**.
- **Routed 3-Debate Achieves Highest Top-3 Coverage & Reasoning Depth:** Escalating only **161/495 cases (32.5%)**—comprising **124** hard cases and **63** predictions in 8 low-F1 diseases (*Bacteremia, Aspergillosis, Cysticercosis, Pneumonia, Cryptococcosis, Nocardiosis, Sepsis, Actinomycosis*; 26 overlap)—lifts **Top-3 accuracy to 81.82%** (+23.44% over Base, +2.02% over RAFT via **18 fixed vs. 8 broken** Top-3 cases), boosts **Reasoning Recall to 67.92%** (+21.19% over Base), and achieves the lowest **Unparsed Top-1 rate (55/495, 11.1%)**.
- **Judge Over-Correction Diagnostic:** On the 161 routed cases, the Judge fixed **21** Top-1 errors but over-corrected **34** cases that RAFT originally answered correctly. Error auditing reveals label-prompt leakage during Judge SFT—the phrase `"verified diagnosis"` appears in **107/161 (66.5%)** of routed 3-Debate outputs—causing the Judge to hallucinate revisions. Stripping label-leakage phrasing and applying balanced `KEEP`/`REVISE` DPO preference pairs is the primary lever for further Top-1 improvement.

---

## Model Weights (Hugging Face Hub)

The fine-tuned LoRA adapters are hosted on Hugging Face Hub and can be loaded directly on top of `mistralai/Ministral-3-3B-Instruct-2512` using `peft`:

| Model / Adapter | Hugging Face Repository | Role in Pipeline |
| :--- | :--- | :--- |
| **RAFT Model** | [`TBao-THUer/RAFT-ministral-3-3b-clinical-multicare-dataset`](https://huggingface.co/TBao-THUer/RAFT-ministral-3-3b-clinical-multicare-dataset) | Primary diagnostician (`Fast Path` & draft generator) with top-3 Hybrid RAG |
| **SFT + DPO Model** | [`TBao-THUer/SFT-DPO-ministral-3-3b-clinical-multicare-dataset`](https://huggingface.co/TBao-THUer/SFT-DPO-ministral-3-3b-clinical-multicare-dataset) | Preference-aligned clinical critique & Judge module (`Deep Path` refinement) |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "mistralai/Ministral-3-3B-Instruct-2512"
adapter_id = "TBao-THUer/RAFT-ministral-3-3b-clinical-multicare-dataset"
# Or: adapter_id = "TBao-THUer/SFT-DPO-ministral-3-3b-clinical-multicare-dataset"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(base_model_id, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)
```

---

## Repository Structure

```text
├── codes/
│   ├── build_rag.py                # Build the RAG database with the Hybrid RAG methodology
|   |── inference.py                # Process the user input and produce the final output
|   |── raft_train.py               # Train the ministral-3-3b with RAFT method
|   |── sft_dpo_train               # Train the Judge model by applying the SFT + DPO
├── dataset/
│   ├── cleaned_rag.csv             # Leakage-free RAG knowledge base (2,234 unique cases)
│   ├── cleaned_finetune.csv        # Raw fine-tuning split with naive & hybrid RAG contexts (2,245 rows)
│   ├── raft_dataset.csv            # Active RAFT distillation training set (2,157 unique cases)
│   ├── cleaned_test.csv            # Held-out test benchmark (495 unique cases, 30 diseases)
│   ├── generation_RAG.csv          # Baseline predictions (Base, Base + Naive RAG, Base + Hybrid RAG)
│   ├── finetuned_raft.csv          # Finetune Only & RAFT Model evaluation predictions
│   └── agent_output.csv            # Routed 3-Debate Multi-Agent predictions (Mistral/Qwen/Llama + Judge)
└── hybrid_chromaDB/
    └── chroma.sqlite3              # Persistent ChromaDB vector store for the RAG corpus
```

---

## Getting Started

### 1. Installation
```bash
git clone https://github.com/TBao-THUer/Medical-Multimodal-AI-System.git
cd Medical-Multimodal-AI-System
pip install torch transformers peft trl datasets chromadb rank_bm25 sentence-transformers pandas vllm
```

### 2. Hybrid Retrieval & Teacher Distillation
Open and run `codes/latest_RAG.ipynb`:
- Build or query the persistent vector index in `hybrid_chromaDB/` over `dataset/cleaned_rag.csv` alongside BM25 and the cross-encoder reranker.
- Generate top-3 retrieved clinical contexts for `dataset/cleaned_finetune.csv` and `dataset/cleaned_test.csv`.
- Distill structured XML diagnostic traces into `dataset/raft_dataset.csv`.

### 3. Fine-Tuning, Multi-Agent Routing & Evaluation (`Ministral-3-3B`)
Run `codes/lastest_ministral_3.py` to execute QLoRA/RAFT fine-tuning on `dataset/raft_dataset.csv` and benchmark retrieval, generation, and Routed 3-Debate metrics on `dataset/cleaned_test.csv`:
```bash
python codes/lastest_ministral_3.py
```
