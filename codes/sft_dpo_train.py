#!/usr/bin/env python3
"""
sft_dpo_train.py

Two-phase training pipeline for the Clinical Judge Model (Ministral-3-3B-Instruct-2512):
  1. SFT stage  : Train Judge LoRA adapter on teacher-rationalized critique & diagnosis traces.
  2. Merge stage: Merge SFT LoRA adapter into the dequantized base model (BF16/FP16).
  3. DPO stage  : Attach a fresh LoRA adapter on top of the merged SFT model and run DPOTrainer
                  (with ref_model=None) to calibrate KEEP vs. REVISE decisions.

Note: Uses `clinical_txt` as the canonical clinical text column name.
"""

import argparse
import gc
import os
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    EarlyStoppingCallback,
    FineGrainedFP8Config,
    Mistral3ForConditionalGeneration,
)
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer


# ==============================================================================
# 1. PROMPTS & CONSTANTS
# ==============================================================================
DEFAULT_MODEL_ID = "mistralai/Ministral-3-3B-Instruct-2512"

MAX_CLI = 2688       # Maximum clinical_txt token length
MAX_EV_DE = 512      # Maximum evidence & individual debater opinion token length
MAX_DIAG = 1024      # Maximum draft diagnosis token length
MAX_PROMPT = 5100    # Maximum prompt token budget
MAX_MODEL_LEN = 6144 # Maximum prompt + completion token budget

JUDGE_SYSTEM_PROMPT = """You are the Chief Infectious Disease Diagnostician acting as the final judge of a 3-model clinical panel. Evaluate <draft_diagnosis> and <panel_opinions> strictly against <clinical_case> and <extracted_evidence>.

RULES:
1. Grounding: Base patient findings ONLY on <clinical_case>, and <extracted_evidence>. Never invent missing labs, imaging, or history; if confirmatory tests are absent, explicitly state "None explicitly documented".
2. Evidence Hierarchy: Prioritize confirmatory microbiology, molecular (PCR), serology, histopathology, or intraoperative findings and epidemiological exposure over non-specific signs or majority vote. Separate the primary etiology from secondary co-infections.
3. Pertinent Negatives & Treatment Outcome: Use baseline negative tests and absent signs to rule out mimics. NEVER use post-treatment resolution (e.g., improved after antibiotics or surgery) to rule out that disease.
4. Override Authority: Do NOT blindly follow the majority vote. Issue Verdict: KEEP if the draft matches the strongest evidence; issue Verdict: REVISE to correct the diagnosis—even to a disease outside <panel_opinions> if all three candidates contradict the case evidence.
5. Canonical Naming: State a single standalone standardized disease name (1-4 words, plain text, no markdown or parenthetical notes) in <primary_diagnosis>.

Respond strictly using these 4 XML tags:
<critique_audit>
Concise audit comparing the draft and 3 panel opinions against confirmatory tests and pertinent negatives, ending with "Verdict: KEEP" or "Verdict: REVISE (from X to Y)".
</critique_audit>
<clinical_reasoning>
3-4 concise sentences justifying the final diagnosis: (1) host/epidemiology, (2) confirmatory evidence, and (3) pertinent negatives ruling out competing diagnoses plus key missing tests.
</clinical_reasoning>
<primary_diagnosis>
Single standardized canonical disease name ONLY.
</primary_diagnosis>
<differential_diagnosis>
Top 3 ranked diagnoses with brief supporting evidence and missing discriminating data.
</differential_diagnosis>"""


# ==============================================================================
# 2. PROMPT & DATA UTILITIES
# ==============================================================================
def truncate_by_tokens(txt: Any, tokenizer: Any, max_tokens: int) -> str:
    text = "" if pd.isna(txt) else str(txt).strip()
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True).strip()


def build_judge_sft_example(row: pd.Series, tokenizer: Any) -> Dict[str, Any]:
    user_input = (
        f"<clinical_case>\n{truncate_by_tokens(row['clinical_txt'], tokenizer, MAX_CLI)}\n</clinical_case>\n\n"
        f"<extracted_evidence>\n{truncate_by_tokens(row['evidence'], tokenizer, MAX_EV_DE)}\n</extracted_evidence>\n\n"
        f"<draft_diagnosis>\n{truncate_by_tokens(row['generated_diagnosis'], tokenizer, MAX_DIAG)}\n</draft_diagnosis>\n\n"
        f"<panel_opinions>\n"
        f"[Debate 1]\n{truncate_by_tokens(row['mistral_generated_diagnosis'], tokenizer, MAX_EV_DE)}\n"
        f"[Debate 2]\n{truncate_by_tokens(row['qwen_generated_diagnosis'], tokenizer, MAX_EV_DE)}\n"
        f"[Debate 3]\n{truncate_by_tokens(row['llama_generated_diagnosis'], tokenizer, MAX_EV_DE)}\n"
        f"</panel_opinions>\n\n"
    )
    return {
        "prompt": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ],
        "completion": [
            {"role": "assistant", "content": str(row["Gemini_output"]).strip()}
        ],
    }


def format_dpo_row(row: pd.Series, tokenizer: Any) -> Dict[str, str]:
    """Wrap raw user prompt in chat template if not already templated."""
    raw_prompt = str(row["prompt"]).strip()
    if "<|im_start|>" not in raw_prompt and "[INST]" not in raw_prompt:
        msgs = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": raw_prompt},
        ]
        prompt_str = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_str = raw_prompt

    eos = tokenizer.eos_token or ""
    return {
        "prompt": prompt_str,
        "chosen": str(row["chosen"]).strip() + eos,
        "rejected": str(row["rejected"]).strip() + eos,
    }


# ==============================================================================
# 3. PHASE 1: JUDGE SFT TRAINING
# ==============================================================================
def run_sft_stage(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("PHASE 1: JUDGE SFT TRAINING")
    print("=" * 70)

    os.makedirs(args.sft_output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, fix_mistral_regex=True)

    if args.sft_val_csv:
        train_df = pd.read_csv(args.sft_train_csv)
        eval_df = pd.read_csv(args.sft_val_csv)
    else:
        df = pd.read_csv(args.sft_train_csv)
        train_df, eval_df = train_test_split(
            df,
            test_size=0.2,
            stratify=df["diagnosis_label"],
            random_state=args.seed,
        )

    train_prompts = [build_judge_sft_example(row, tokenizer) for _, row in train_df.iterrows()]
    val_prompts = [build_judge_sft_example(row, tokenizer) for _, row in eval_df.iterrows()]

    dataset = DatasetDict(
        {
            "train": Dataset.from_list(train_prompts),
            "validation": Dataset.from_list(val_prompts),
        }
    )
    print(f"SFT Train samples: {len(dataset['train'])} | Eval samples: {len(dataset['validation'])}")

    # Verify token lengths
    for split in ("train", "validation"):
        lens = [
            len(
                tokenizer(
                    tokenizer.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False),
                    add_special_tokens=False,
                ).input_ids
            )
            for ex in dataset[split]
        ]
        n_over = int(sum(l > args.max_model_len for l in lens))
        print(f"[{split}] percentile 50/95/99/100: {np.percentile(lens, [50, 95, 99, 100])} | > {args.max_model_len}: {n_over}")
        assert n_over == 0, f"{split}: {n_over} samples exceed max_model_len={args.max_model_len}."

    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.model_id,
        device_map="auto",
        quantization_config=FineGrainedFP8Config(dequantize=True),
    )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, peft_config, autocast_adapter_dtype=True)

    use_fp16 = bool(args.fp16)
    use_bf16 = False if use_fp16 else bool(args.bf16)

    training_args = SFTConfig(
        output_dir=args.sft_output_dir,
        completion_only_loss=True,
        max_length=args.max_model_len,
        packing=False,
        dataloader_num_workers=4,
        per_device_train_batch_size=args.sft_batch_size,
        per_device_eval_batch_size=args.sft_eval_batch_size,
        gradient_accumulation_steps=args.sft_grad_accum,
        optim="adamw_torch_fused",
        learning_rate=args.sft_lr,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        weight_decay=0.05,
        save_strategy="steps",
        eval_strategy="steps",
        eval_steps=20,
        save_steps=20,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=5,
        num_train_epochs=args.sft_epochs,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=3,
                early_stopping_threshold=0.001,
            )
        ],
    )

    for name, param in trainer.model.named_parameters():
        if param.requires_grad and param.dtype != torch.float32:
            print(f"Casting {name}: {param.dtype} -> torch.float32")
            param.data = param.data.to(torch.float32)

    dtypes = Counter(str(p.dtype) for p in trainer.model.parameters() if p.requires_grad)
    print("SFT Trainable parameter dtypes:", dtypes)
    assert all(
        p.dtype == torch.float32 for p in trainer.model.parameters() if p.requires_grad
    ), "ERROR: Trainable parameters are not all FP32!"

    print("Starting Judge SFT training...")
    trainer.train()

    os.makedirs(args.sft_adapter_dir, exist_ok=True)
    trainer.save_model(args.sft_adapter_dir)
    tokenizer.save_pretrained(args.sft_adapter_dir)
    print(f"Judge SFT completed! Best adapter saved at: {args.sft_adapter_dir}")

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


# ==============================================================================
# 4. PHASE 2: MERGE SFT ADAPTER INTO BASE MODEL
# ==============================================================================
def run_merge_stage(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("PHASE 2: MERGE JUDGE SFT ADAPTER")
    print("=" * 70)

    if os.path.exists(args.merged_sft_dir) and not args.force_merge:
        print(f"Found existing merged SFT model at: {args.merged_sft_dir} (use --force-merge to rebuild)")
        return

    print(f"Loading base model ({args.model_id}) and merging adapter ({args.sft_adapter_dir})...")
    base_model = Mistral3ForConditionalGeneration.from_pretrained(
        args.model_id,
        device_map="auto",
        quantization_config=FineGrainedFP8Config(dequantize=True),
    )
    sft_model = PeftModel.from_pretrained(base_model, args.sft_adapter_dir)
    merged_model = sft_model.merge_and_unload()

    os.makedirs(args.merged_sft_dir, exist_ok=True)
    merged_model.save_pretrained(args.merged_sft_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, fix_mistral_regex=True)
    tokenizer.save_pretrained(args.merged_sft_dir)

    del base_model, sft_model, merged_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Merged SFT model saved to: {args.merged_sft_dir}")


# ==============================================================================
# 5. PHASE 3: JUDGE DPO TRAINING
# ==============================================================================
def run_dpo_stage(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("PHASE 3: JUDGE DPO TRAINING")
    print("=" * 70)

    if not os.path.exists(args.merged_sft_dir):
        raise FileNotFoundError(
            f"Merged SFT model not found at {args.merged_sft_dir}. Run --stage merge first."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.merged_sft_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    train_df = pd.read_csv(args.dpo_train_csv)
    train_dataset = Dataset.from_list([format_dpo_row(r, tokenizer) for _, r in train_df.iterrows()])

    eval_dataset = None
    if args.dpo_val_csv and os.path.exists(args.dpo_val_csv):
        val_df = pd.read_csv(args.dpo_val_csv)
        eval_dataset = Dataset.from_list([format_dpo_row(r, tokenizer) for _, r in val_df.iterrows()])

    print(
        f"Loaded DPO train: {len(train_dataset)} pairs"
        + (f" | val: {len(eval_dataset)} pairs" if eval_dataset else "")
    )

    use_fp16 = bool(args.fp16)
    use_bf16 = False if use_fp16 else bool(args.bf16)
    torch_dtype = torch.float16 if use_fp16 else torch.bfloat16

    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.merged_sft_dir,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    dpo_peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    os.makedirs(args.dpo_output_dir, exist_ok=True)
    dpo_args = DPOConfig(
        output_dir=args.dpo_output_dir,
        beta=args.dpo_beta,
        learning_rate=args.dpo_lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        num_train_epochs=args.dpo_epochs,
        max_length=args.max_model_len,
        max_prompt_length=args.max_prompt_len,
        per_device_train_batch_size=args.dpo_batch_size,
        per_device_eval_batch_size=args.dpo_batch_size,
        gradient_accumulation_steps=args.dpo_grad_accum,
        optim="adamw_torch_fused",
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=20,
        save_strategy="steps" if eval_dataset else "epoch",
        save_steps=20,
        save_total_limit=2,
        load_best_model_at_end=bool(eval_dataset),
        metric_for_best_model="eval_loss" if eval_dataset else None,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    callbacks: List[Any] = []
    if eval_dataset is not None:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=3))

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # TRL disables LoRA to use merged SFT weights as reference
        args=dpo_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=dpo_peft_config,
        callbacks=callbacks,
    )

    print("Starting Judge DPO training...")
    trainer.train()

    os.makedirs(args.dpo_adapter_dir, exist_ok=True)
    trainer.save_model(args.dpo_adapter_dir)
    tokenizer.save_pretrained(args.dpo_adapter_dir)
    print(f"Judge DPO completed! Adapter saved at: {args.dpo_adapter_dir}")


# ==============================================================================
# 6. CLI ENTRYPOINT
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Clinical Judge model via SFT -> Merge -> DPO.")
    parser.add_argument("--stage", type=str, default="all", choices=["sft", "merge", "dpo", "all"])
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)

    # SFT paths & hyperparameters
    parser.add_argument("--sft-train-csv", type=str, default="./judge_dataset/debate_module_with_gemini_output.csv")
    parser.add_argument("--sft-val-csv", type=str, default=None)
    parser.add_argument("--sft-output-dir", type=str, default="./judge_model_sft")
    parser.add_argument("--sft-adapter-dir", type=str, default="./judge_model_sft/best_adapter")
    parser.add_argument("--sft-epochs", type=int, default=5)
    parser.add_argument("--sft-lr", type=float, default=5e-5)
    parser.add_argument("--sft-batch-size", type=int, default=4)
    parser.add_argument("--sft-eval-batch-size", type=int, default=8)
    parser.add_argument("--sft-grad-accum", type=int, default=8)

    # Merge paths
    parser.add_argument("--merged-sft-dir", type=str, default="./ministral-3b-judge-sft-merged")
    parser.add_argument("--force-merge", action="store_true")

    # DPO paths & hyperparameters
    parser.add_argument("--dpo-train-csv", type=str, default="./judge_dataset/judge_dpo_train.csv")
    parser.add_argument("--dpo-val-csv", type=str, default="./judge_dataset/judge_dpo_val.csv")
    parser.add_argument("--dpo-output-dir", type=str, default="./judge_dpo_checkpoints")
    parser.add_argument("--dpo-adapter-dir", type=str, default="./judge_dpo_adapter")
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--dpo-epochs", type=int, default=2)
    parser.add_argument("--dpo-batch-size", type=int, default=4)
    parser.add_argument("--dpo-grad-accum", type=int, default=8)

    # Shared config
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    parser.add_argument("--max-prompt-len", type=int, default=MAX_PROMPT)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to run Judge SFT/DPO training.")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    if args.stage in ("sft", "all"):
        run_sft_stage(args)
    if args.stage in ("merge", "all"):
        run_merge_stage(args)
    if args.stage in ("dpo", "all"):
        run_dpo_stage(args)


if __name__ == "__main__":
    main()
