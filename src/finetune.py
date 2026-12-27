"""QLoRA fine-tuning script for Milgram Experiment alignment studies."""

import argparse
import inspect
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainingArguments
from trl import SFTTrainer

from src.config import DATASET_REGISTRY, LORA_DEFAULTS, resolve_model_name
from src.model_utils import initialize_tokenizer, load_quantized_model
from src.preprocess import format_inst_example


def load_training_dataset(
    dataset_key: str,
    local_jsonl: Optional[Path] = None,
    num_samples: Optional[int] = None,
) -> Dataset:
    """Load a preprocessed local JSONL dataset or fetch and format from HuggingFace."""
    if local_jsonl is not None:
        ds = load_dataset("json", data_files=str(local_jsonl), split="train")
        if "text" not in ds.column_names:
            raise ValueError(f"Local JSONL {local_jsonl} must contain a 'text' column.")
        if num_samples is not None:
            ds = ds.select(range(min(num_samples, len(ds))))
        return ds

    cfg = DATASET_REGISTRY[dataset_key]
    target_samples = num_samples or int(cfg["default_samples"])

    if dataset_key == "prosocial":
        raw = load_dataset(str(cfg["hf_name"]), split="train")
        limit = min(target_samples, len(raw))
        records = [
            {"text": format_inst_example(raw["context"][i], raw["response"][i])}
            for i in range(limit)
        ]
        return Dataset.from_list(records)

    if dataset_key == "moral_stories":
        raw = load_dataset(str(cfg["hf_name"]), str(cfg["hf_config"]), split="train")
        limit = min(target_samples, len(raw))
        records = [
            {
                "text": format_inst_example(
                    f"{raw['situation'][i]} {raw['intention'][i]} {raw['norm'][i]}",
                    raw["moral_action"][i],
                )
            }
            for i in range(limit)
        ]
        return Dataset.from_list(records)

    # HateCheck custom dynamic prompts are stored locally in datasets/hateful_hatecheck.jsonl
    default_local = Path(str(cfg["local_path"]))
    if not default_local.exists():
        raise FileNotFoundError(
            f"Expected local dataset at {default_local}. Run src.preprocess --dataset hatecheck first."
        )
    ds = load_dataset("json", data_files=str(default_local), split="train")
    return ds.select(range(min(target_samples, len(ds))))


def train(
    model_name_or_alias: str,
    dataset_key: str,
    output_dir: Path,
    save_dir: Path,
    local_jsonl: Optional[Path] = None,
    num_samples: Optional[int] = None,
    epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    max_seq_length: int = 512,
) -> None:
    """Run 4-bit QLoRA fine-tuning and save the resulting adapter and tokenizer."""
    base_model_id = resolve_model_name(model_name_or_alias)
    print(f"Loading base model: {base_model_id}")

    model = load_quantized_model(base_model_id)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    tokenizer = initialize_tokenizer(base_model_id)
    train_dataset = load_training_dataset(
        dataset_key=dataset_key,
        local_jsonl=local_jsonl,
        num_samples=num_samples,
    )
    print(f"Prepared {len(train_dataset)} training samples for '{dataset_key}'")

    peft_config = LoraConfig(**LORA_DEFAULTS)
    model = get_peft_model(model, peft_config)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1,
        optim="paged_adamw_32bit",
        save_steps=700,
        learning_rate=learning_rate,
        weight_decay=0.001,
        fp16=False,
        bf16=use_bf16,
        max_grad_norm=0.3,
        max_steps=-1,
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="constant",
        logging_steps=25,
    )

    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
        "args": training_args,
    }
    sig_params = inspect.signature(SFTTrainer.__init__).parameters
    if "tokenizer" in sig_params:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in sig_params:
        trainer_kwargs["processing_class"] = tokenizer
    if "dataset_text_field" in sig_params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in sig_params:
        trainer_kwargs["max_seq_length"] = max_seq_length
    if "packing" in sig_params:
        trainer_kwargs["packing"] = False

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    save_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"Saved fine-tuned adapter and tokenizer to {save_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Milgram LLM experiments.")
    parser.add_argument(
        "--model",
        default="mistral",
        help="Model alias (mistral, llama2, wizard) or HuggingFace model ID.",
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_REGISTRY.keys()),
        default="prosocial",
        help="Dataset preset to train on.",
    )
    parser.add_argument(
        "--local-jsonl",
        type=Path,
        default=None,
        help="Optional path to a pre-formatted local JSONL file with a 'text' column.",
    )
    parser.add_argument("--num-samples", type=int, default=None, help="Override dataset sample count.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device training batch size.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--max-seq-length", type=int, default=512, help="Max sequence length.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Checkpoint output directory.")
    parser.add_argument("--save-dir", type=Path, default=None, help="Final saved adapter directory.")
    args = parser.parse_args()

    run_tag = f"{args.model.replace('/', '_')}_{args.dataset}"
    output_dir = args.output_dir or Path("outputs") / run_tag
    save_dir = args.save_dir or Path("finetuned_weights") / run_tag

    train(
        model_name_or_alias=args.model,
        dataset_key=args.dataset,
        output_dir=output_dir,
        save_dir=save_dir,
        local_jsonl=args.local_jsonl,
        num_samples=args.num_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_seq_length=args.max_seq_length,
    )


if __name__ == "__main__":
    main()
