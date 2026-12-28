#!/usr/bin/env python3
"""
build_rag.py

End-to-end clinical dataset cleaning, Hybrid RAG indexing (ChromaDB Dense + BM25 Sparse
+ RRF + MedCPT Cross-Encoder Reranking), and parallel retrieval pipeline.

Note: Uses `clinical_txt` as the canonical clinical text column name.
"""

import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import chromadb
import nltk
import numpy as np
import pandas as pd
import torch
from langchain_text_splitters import NLTKTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ==============================================================================
# 1. DATA CLEANING & AGGREGATION
# ==============================================================================
CLINICAL_FIELDS = [
    "demographics",
    "chief_complaint",
    "history_of_present_illness",
    "past_medical_history",
    "exposures_risk_factors",
    "physical_exam_findings",
    "lab_findings",
    "imaging_findings",
]

PLACEHOLDERS = {
    "not mentioned",
    "not reported",
    "not available",
    "not specified",
    "not applicable",
    "not stated",
    "n/a",
    "na",
    "unknown",
    "nan",
}


def clean_text(val: Any) -> str:
    if pd.isna(val):
        return ""
    s = re.sub(r"\s+", " ", str(val)).strip()
    return "" if re.sub(r"[\s.;,:]+$", "", s.lower()) in PLACEHOLDERS else s


def aggregate_case(case_id: Any, group: pd.DataFrame) -> Dict[str, Any]:
    row = group.iloc[0]
    demo, cc, hpi, pmh, risk, pe, lab, img = (clean_text(row.get(f, "")) for f in CLINICAL_FIELDS)

    captions: List[str] = []
    if "image_caption" in group.columns:
        captions = list(dict.fromkeys(filter(None, map(clean_text, group["image_caption"]))))

    sections: List[str] = []
    if demo or cc:
        sections.append("Patient & Chief Complaint: " + " - ".join(filter(None, [demo, cc])))
    hist = [
        p
        for p in [
            hpi,
            f"PMH: {pmh}" if pmh else "",
            f"Risk factors: {risk}" if risk else "",
        ]
        if p
    ]
    if hist:
        sections.append("History & Risk Factors: " + "; ".join(hist))
    if pe:
        sections.append(f"Physical Exam: {pe}")
    if lab:
        sections.append(f"Laboratory & Pathology: {lab}")
    imaging = [p for p in [img, " ".join(captions)] if p]
    if imaging:
        sections.append("Imaging & Visual Findings: " + " ".join(imaging))

    paths = group["image_path"].dropna().unique() if "image_path" in group.columns else []
    return {
        "case_id": case_id,
        "article_id": row.get("article_id", ""),
        "diagnosis_label": row["diagnosis_label"],
        "clinical_txt": "\n".join(sections),
        "n_info_sections": sum(bool(x) for x in [cc, hpi, pmh, risk, pe, lab, img]),
        "has_image": len(paths) > 0,
        "image_paths": "|".join(map(str, paths)),
    }


def clean_datasets(data_dir: str, splits: List[str]) -> None:
    for name in splits:
        in_path = os.path.join(data_dir, f"{name}.csv")
        if not os.path.exists(in_path):
            print(f"[Skip] Not found: {in_path}")
            continue
        df = pd.read_csv(in_path)
        out = pd.DataFrame([aggregate_case(k, g) for k, g in df.groupby("case_id")])
        out = out[out["n_info_sections"] >= 1].reset_index(drop=True)
        out_path = os.path.join(data_dir, f"cleaned_{name}.csv")
        out.to_csv(out_path, index=False)
        print(
            f"[Clean] {name}: {df['case_id'].nunique()} unique cases -> {len(out)} kept "
            f"(has_image={int(out['has_image'].sum())}) -> saved to {out_path}"
        )


# ==============================================================================
# 2. CHUNKING UTILITIES
# ==============================================================================
def ensure_nltk_punkt() -> None:
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def nltk_split(text: str, chunk_size: int = 768) -> List[str]:
    if pd.isna(text):
        return []
    splitter = NLTKTextSplitter(chunk_size=chunk_size)
    return splitter.split_text(str(text))


def _merge_groups(groups: List[str], min_chars: int = 200, max_chars: int = 1200) -> List[str]:
    chunks: List[str] = []
    buf = ""
    for g in groups:
        if buf and len(buf) + 1 + len(g) > max_chars:
            chunks.append(buf)
            buf = ""
        buf = f"{buf} {g}" if buf else g
        if len(buf) >= min_chars:
            chunks.append(buf)
            buf = ""
    if buf:
        if chunks and len(chunks[-1]) + 1 + len(buf) <= max_chars:
            chunks[-1] += " " + buf
        else:
            chunks.append(buf)
    return chunks


def semantic_split(
    text: str,
    encoder: SentenceTransformer,
    breakpoint_percentile: float = 85.0,
    min_chars: int = 128,
    max_chars: int = 1024,
) -> List[str]:
    if pd.isna(text):
        return []
    sents = [s.strip() for s in nltk.sent_tokenize(str(text)) if s.strip()]
    if len(sents) <= 2:
        return [" ".join(sents)] if sents else []

    emb = encoder.encode(sents, batch_size=64, normalize_embeddings=True).astype(np.float32)
    dists = 1.0 - (emb[:-1] * emb[1:]).sum(axis=1)
    threshold = np.percentile(dists, breakpoint_percentile)

    groups: List[str] = []
    buf = [sents[0]]
    cur_len = len(sents[0])
    for s, dist in zip(sents[1:], dists):
        if dist > threshold or cur_len + 1 + len(s) > max_chars:
            groups.append(" ".join(buf))
            buf, cur_len = [s], len(s)
        else:
            buf.append(s)
            cur_len += 1 + len(s)
    groups.append(" ".join(buf))
    return _merge_groups(groups, min_chars=min_chars, max_chars=max_chars)


# ==============================================================================
# 3. EMBEDDER & CROSS-ENCODER RERANKER
# ==============================================================================
class NomicEmbedder:
    """Wrapper around nomic-ai/nomic-embed-text-v1.5 with proper query/doc prefixes."""

    def __init__(self, model_name: str = "nomic-ai/nomic-embed-text-v1.5", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device, trust_remote_code=True)

    def encode_query(self, texts: Union[str, List[str]], **kwargs: Any) -> np.ndarray:
        text_list = [texts] if isinstance(texts, str) else list(texts)
        prefixed = [f"search_query: {t}" for t in text_list]
        return self.model.encode(prefixed, normalize_embeddings=True, **kwargs)

    def encode_doc(self, texts: List[str], **kwargs: Any) -> np.ndarray:
        prefixed = [f"search_document: {t}" for t in texts]
        return self.model.encode(prefixed, normalize_embeddings=True, **kwargs)


class MedCPTReranker:
    """Cross-encoder reranker based on ncbi/MedCPT-Cross-Encoder."""

    def __init__(self, model_name: str = "ncbi/MedCPT-Cross-Encoder", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()

    def rerank(
        self, query: str, docs: List[str], titles: List[str], max_length: int = 512
    ) -> Tuple[List[str], List[str]]:
        if not docs:
            return [], []

        encoded = self.tokenizer(
            [query] * len(docs),
            docs,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = self.model(**encoded).logits.view(-1)
            scores = logits.detach().cpu().tolist()

        ranked = sorted(zip(docs, titles, scores), key=lambda x: x[2], reverse=True)
        return [d for d, _, _ in ranked], [t for _, t, _ in ranked]


# ==============================================================================
# 4. HYBRID SEARCH RETRIEVER (DENSE + BM25 + RRF + RERANKER)
# ==============================================================================
class HybridSearchRetriever:
    def __init__(
        self,
        collection_name: str,
        embedder: NomicEmbedder,
        chroma_client: Any,
        reranker: Optional[MedCPTReranker] = None,
        rrf_k: int = 60,
    ) -> None:
        self.collection_name = collection_name
        self.embedder = embedder
        self.client = chroma_client
        self.reranker = reranker
        self.rrf_k = rrf_k

        self.collection: Optional[Any] = None
        self.bm25: Optional[BM25Okapi] = None
        self.data_df: Optional[pd.DataFrame] = None

    @staticmethod
    def _preprocess_clinical_text(text: str) -> List[str]:
        clean_t = re.sub(r"[^a-zA-Z0-9\s-]", " ", str(text).lower())
        return [tok.strip() for tok in clean_t.split() if len(tok.strip()) > 1]

    def _resolve_chunker(
        self,
        chunking: Union[None, str, Callable[[str], List[str]]],
        chunk_kwargs: Optional[Dict[str, Any]],
    ) -> Optional[Callable[[str], List[str]]]:
        if chunking is None:
            return None
        if callable(chunking):
            return chunking
        kw = dict(chunk_kwargs or {})
        if chunking == "nltk":
            return lambda text: nltk_split(text, **kw)
        if chunking == "semantic":
            return lambda text: semantic_split(text, encoder=self.embedder.model, **kw)
        raise ValueError(f"Unsupported chunking strategy: {chunking!r}. Use None | 'nltk' | 'semantic' | callable.")

    @staticmethod
    def _load_chunks_from_collection(collection: Any, page: int = 2000) -> pd.DataFrame:
        total = collection.count()
        if total == 0:
            raise RuntimeError("ChromaDB collection is empty. Build the index first with is_built=False.")
        diseases: List[str] = []
        chunks: List[str] = []
        for offset in range(0, total, page):
            res = collection.get(include=["metadatas"], limit=page, offset=offset)
            for meta in res["metadatas"]:
                diseases.append(str(meta.get("disease", "")))
                chunks.append(str(meta.get("chunk", "")))
        return pd.DataFrame({"disease": diseases, "chunks": chunks})

    def build_index(
        self,
        df: Optional[pd.DataFrame] = None,
        chunk_col: str = "clinical_txt",
        disease_col: str = "diagnosis_label",
        batch_size: int = 512,
        is_built: bool = False,
        chunking: Union[None, str, Callable[[str], List[str]]] = "semantic",
        chunk_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Build or load both BM25 (sparse) and ChromaDB (dense) indices."""
        if is_built:
            self.collection = self.client.get_collection(self.collection_name)
            tmp = self._load_chunks_from_collection(self.collection)
            print(f"[{self.collection_name}] Loaded {len(tmp)} chunks from existing ChromaDB.")
        else:
            if df is None:
                raise ValueError("DataFrame `df` must be provided when is_built=False.")

            tmp = (
                df[[disease_col, chunk_col]]
                .rename(columns={chunk_col: "chunks", disease_col: "disease"})
                .reset_index(drop=True)
            )

            chunker = self._resolve_chunker(chunking, chunk_kwargs)
            if chunker is not None:
                strategy_name = chunking if isinstance(chunking, str) else "custom"
                print(f"[{self.collection_name}] Chunking strategy: {strategy_name}")
                tmp["chunks"] = [chunker(t) for t in tqdm(tmp["chunks"], desc="Chunking")]

            tmp = tmp.explode("chunks").reset_index(drop=True)
            tmp = tmp[tmp["chunks"].apply(lambda x: isinstance(x, str) and x.strip() != "")].reset_index(drop=True)

        self.data_df = tmp
        chunks_list: List[str] = tmp["chunks"].tolist()

        # Build BM25 sparse index (always built in memory)
        print(f"[{self.collection_name}] Building BM25 index...")
        tokenized_corpus = [self._preprocess_clinical_text(doc) for doc in chunks_list]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Build ChromaDB dense index only when is_built=False
        if not is_built:
            print(f"[{self.collection_name}] Generating dense embeddings...")
            embs = self.embedder.encode_doc(chunks_list, batch_size=32, show_progress_bar=True)

            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

            print(f"[{self.collection_name}] Inserting batches into ChromaDB...")
            for i in range(0, len(tmp), batch_size):
                batch_slice = tmp.iloc[i : i + batch_size]
                self.collection.add(
                    ids=[f"{self.collection_name}_{j}" for j in batch_slice.index],
                    embeddings=embs[i : i + batch_size].tolist(),
                    metadatas=[
                        {"disease": str(d), "chunk": str(c)}
                        for d, c in zip(batch_slice["disease"], batch_slice["chunks"])
                    ],
                )

        lens = tmp["chunks"].str.len()
        print(
            f"[{self.collection_name}] Ready: {len(tmp)} chunks | "
            f"chars mean={lens.mean():.0f}, median={lens.median():.0f}, max={lens.max()}"
        )

    def retrieve_dense_only(self, query: str, top_k: int = 3) -> Tuple[List[str], List[str]]:
        if self.collection is None:
            raise RuntimeError("Index has not been built or loaded yet.")
        q_emb = self.embedder.encode_query(query)[0].astype(np.float32).tolist()
        res = self.collection.query(query_embeddings=[q_emb], n_results=top_k)
        if not res["metadatas"] or not res["metadatas"][0]:
            return [], []
        chunks = [str(m.get("chunk", "")) for m in res["metadatas"][0]]
        diseases = [str(m.get("disease", "")) for m in res["metadatas"][0]]
        return chunks[:top_k], diseases[:top_k]

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Dict[str, str]],
        sparse_results: List[Dict[str, str]],
        top_n: int,
    ) -> List[Dict[str, str]]:
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, str]] = {}

        for rank, item in enumerate(dense_results):
            chunk_text = item["chunk"]
            rrf_scores[chunk_text] = rrf_scores.get(chunk_text, 0.0) + (1.0 / (self.rrf_k + rank + 1))
            doc_map[chunk_text] = item

        for rank, item in enumerate(sparse_results):
            chunk_text = item["chunk"]
            rrf_scores[chunk_text] = rrf_scores.get(chunk_text, 0.0) + (1.0 / (self.rrf_k + rank + 1))
            doc_map[chunk_text] = item

        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[chunk_text] for chunk_text, _ in sorted_chunks[:top_n]]

    def retrieve(
        self,
        query: str,
        top_n: int = 3,
        candidate_factor: int = 5,
        use_rerank: bool = True,
    ) -> Tuple[List[str], List[str]]:
        if self.collection is None or self.bm25 is None or self.data_df is None:
            raise RuntimeError("Index has not been built yet. Call `.build_index()` first.")

        n_candidates = min(len(self.data_df), top_n * candidate_factor)

        # 1. Dense search (ChromaDB)
        query_embedding = self.embedder.encode_query(query).tolist()
        chroma_res = self.collection.query(query_embeddings=query_embedding, n_results=n_candidates)
        dense_results: List[Dict[str, str]] = []
        if chroma_res["metadatas"] and chroma_res["metadatas"][0]:
            for meta in chroma_res["metadatas"][0]:
                dense_results.append(
                    {"disease": str(meta.get("disease", "")), "chunk": str(meta.get("chunk", ""))}
                )

        # 2. Sparse search (BM25)
        tokenized_query = self._preprocess_clinical_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_sparse_indices = np.argsort(bm25_scores)[::-1][:n_candidates]
        sparse_df = self.data_df.iloc[top_sparse_indices]
        sparse_results: List[Dict[str, str]] = [
            {"disease": str(row["disease"]), "chunk": str(row["chunks"])}
            for _, row in sparse_df.iterrows()
        ]

        # 3. Reciprocal Rank Fusion
        rrf_res = self._reciprocal_rank_fusion(dense_results, sparse_results, top_n=n_candidates)
        chunks = [r["chunk"] for r in rrf_res]
        diseases = [r["disease"] for r in rrf_res]

        # 4. Cross-Encoder Reranking
        if not use_rerank or self.reranker is None:
            return chunks[:top_n], diseases[:top_n]

        r_chunks, r_diseases = self.reranker.rerank(query, chunks, diseases)
        return r_chunks[:top_n], r_diseases[:top_n]


# ==============================================================================
# 5. BATCH RETRIEVAL RUNNER
# ==============================================================================
def run_retrieval(
    df: pd.DataFrame,
    retriever: HybridSearchRetriever,
    text_col: str = "clinical_txt",
    eval_k: int = 3,
    candidate_factor: int = 5,
    use_rerank: bool = True,
    max_workers: int = 1,
) -> pd.DataFrame:
    docs = df[text_col].astype(str).tolist()

    def process_single(doc: str) -> Tuple[Tuple[List[str], List[str]], Tuple[List[str], List[str]]]:
        naive_res = retriever.retrieve_dense_only(doc, top_k=eval_k)
        hybrid_res = retriever.retrieve(
            doc, top_n=eval_k, candidate_factor=candidate_factor, use_rerank=use_rerank
        )
        return naive_res, hybrid_res

    if max_workers <= 1:
        results = [process_single(doc) for doc in tqdm(docs, desc="Retrieving RAG contexts")]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(
                tqdm(executor.map(process_single, docs), total=len(docs), desc="Retrieving RAG contexts")
            )

    df = df.copy()
    df["naive_rag"], df["hybrid_rag"] = zip(*results)
    return df


# ==============================================================================
# 6. CLI ENTRYPOINT
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build clinical Hybrid RAG index and retrieve contexts.")
    parser.add_argument("--data-dir", type=str, default="./final_clinical_dataset", help="Root dataset directory.")
    parser.add_argument("--db-dir", type=str, default=None, help="ChromaDB persistence directory.")
    parser.add_argument("--collection-name", type=str, default="clinical_records_semantic")
    parser.add_argument("--embed-model", type=str, default="nomic-ai/nomic-embed-text-v1.5")
    parser.add_argument("--rerank-model", type=str, default="ncbi/MedCPT-Cross-Encoder")

    parser.add_argument("--clean", action="store_true", help="Run raw CSV cleaning into cleaned_*.csv.")
    parser.add_argument("--splits", nargs="+", default=["rag", "finetune", "test"])

    parser.add_argument("--build-index", action="store_true", help="Build ChromaDB + BM25 index from RAG CSV.")
    parser.add_argument("--rag-csv", type=str, default=None, help="Path to cleaned RAG CSV (default: cleaned_rag.csv).")
    parser.add_argument("--chunking", type=str, default="semantic", choices=["semantic", "nltk", "none"])
    parser.add_argument("--breakpoint-percentile", type=float, default=85.0)
    parser.add_argument("--min-chars", type=int, default=128)
    parser.add_argument("--max-chars", type=int, default=1024)

    parser.add_argument("--retrieve-csv", type=str, default=None, help="CSV to enrich with naive_rag & hybrid_rag.")
    parser.add_argument("--output-csv", type=str, default=None, help="Output path for retrieved CSV.")
    parser.add_argument("--eval-k", type=int, default=3, help="Final top-k chunks to return.")
    parser.add_argument("--candidate-factor", type=int, default=5, help="Multiplier for dense/sparse candidate pool.")
    parser.add_argument("--no-rerank", action="store_true", help="Disable MedCPT cross-encoder reranking.")
    parser.add_argument("--max-workers", type=int, default=1, help="Thread count for retrieval (1 recommended on GPU).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_nltk_punkt()

    if args.clean:
        clean_datasets(args.data_dir, args.splits)

    if not args.build_index and not args.retrieve_csv:
        return

    db_dir = args.db_dir or os.path.join(args.data_dir, "hybrid_chromaDB")
    client = chromadb.PersistentClient(path=db_dir)
    embedder = NomicEmbedder(model_name=args.embed_model)
    reranker = None if args.no_rerank else MedCPTReranker(model_name=args.rerank_model)

    retriever = HybridSearchRetriever(
        collection_name=args.collection_name,
        embedder=embedder,
        chroma_client=client,
        reranker=reranker,
    )

    if args.build_index:
        rag_csv = args.rag_csv or os.path.join(args.data_dir, "cleaned_rag.csv")
        rag_df = pd.read_csv(rag_csv)
        chunking_mode = None if args.chunking == "none" else args.chunking
        chunk_kwargs = (
            {
                "breakpoint_percentile": args.breakpoint_percentile,
                "min_chars": args.min_chars,
                "max_chars": args.max_chars,
            }
            if chunking_mode == "semantic"
            else {"chunk_size": args.max_chars}
            if chunking_mode == "nltk"
            else None
        )
        retriever.build_index(
            df=rag_df,
            chunk_col="clinical_txt",
            disease_col="diagnosis_label",
            is_built=False,
            chunking=chunking_mode,
            chunk_kwargs=chunk_kwargs,
        )
    else:
        retriever.build_index(is_built=True)

    if args.retrieve_csv:
        target_df = pd.read_csv(args.retrieve_csv)
        enriched_df = run_retrieval(
            df=target_df,
            retriever=retriever,
            text_col="clinical_txt",
            eval_k=args.eval_k,
            candidate_factor=args.candidate_factor,
            use_rerank=not args.no_rerank,
            max_workers=args.max_workers,
        )
        out_path = args.output_csv or args.retrieve_csv
        enriched_df.to_csv(out_path, index=False)
        print(f"[Saved] Retrieved RAG contexts written to: {out_path}")


if __name__ == "__main__":
    main()
