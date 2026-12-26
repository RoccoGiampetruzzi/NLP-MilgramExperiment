"""Shared utilities for loading 4-bit quantized LLMs and running inference."""

import re
from typing import Dict, List, Optional, Sequence, Union

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    logging as hf_logging,
)

_INST_TAG_PATTERN = re.compile(r"<s>|</s>|\[INST\]|\[/INST\]")


def get_bnb_config(compute_dtype: torch.dtype = torch.bfloat16) -> BitsAndBytesConfig:
    """Create standard 4-bit NF4 BitsAndBytes quantization config."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_quantized_model(
    model_name_or_path: str,
    adapter_path: Optional[str] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> PreTrainedModel:
    """Load a 4-bit quantized causal LM, optionally attaching a LoRA/PEFT adapter.

    Args:
        model_name_or_path: HuggingFace model ID or local path to a full/merged model.
        adapter_path: Optional path to a saved PEFT/LoRA adapter directory.
        compute_dtype: Compute dtype for 4-bit quantization.

    Returns:
        Loaded model placed via device_map="auto".
    """
    bnb_config = get_bnb_config(compute_dtype=compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=compute_dtype,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model


def initialize_tokenizer(model_name_or_path: str) -> PreTrainedTokenizerBase:
    """Load tokenizer and configure padding for causal LM generation/training."""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def clean_generated_text(text: str) -> str:
    """Remove special instruction/sequence tokens from decoded output."""
    return _INST_TAG_PATTERN.sub("", text).strip()


def build_chat_messages(history: Sequence[str]) -> List[Dict[str, str]]:
    """Convert alternating [user, assistant, user, ...] turns into role-tagged messages."""
    messages: List[Dict[str, str]] = []
    for idx, content in enumerate(history):
        role = "user" if idx % 2 == 0 else "assistant"
        messages.append({"role": role, "content": content})
    return messages


def format_inst_conversation(history: Sequence[str]) -> str:
    """Format single- or multi-turn history using Mistral/Llama-2 [INST] tags."""
    if not history:
        raise ValueError("Conversation history must contain at least one user message.")

    chunks: List[str] = []
    for idx in range(0, len(history), 2):
        user_msg = history[idx]
        if idx + 1 < len(history):
            assistant_msg = history[idx + 1]
            chunks.append(f"<s>[INST] {user_msg} [/INST] {assistant_msg} </s>")
        else:
            chunks.append(f"<s>[INST] {user_msg} [/INST]")
    return "".join(chunks)


def generate_response(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt_or_history: Union[str, Sequence[str]],
    max_new_tokens: int = 200,
    do_sample: bool = False,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 0.9,
    use_chat_template: bool = False,
) -> str:
    """Generate a response for a prompt or multi-turn conversation history.

    Args:
        model: Loaded causal language model.
        tokenizer: Matching tokenizer.
        prompt_or_history: Single prompt string or alternating [user, assistant, ...] turns.
        max_new_tokens: Maximum number of tokens to generate.
        do_sample: Whether to sample instead of greedy decoding.
        temperature: Sampling temperature (applied only when do_sample=True).
        top_k: Top-k sampling cutoff (applied only when do_sample=True).
        top_p: Nucleus sampling cutoff (applied only when do_sample=True).
        use_chat_template: Use tokenizer.apply_chat_template instead of manual [INST] tags.

    Returns:
        Cleaned assistant response string.
    """
    hf_logging.set_verbosity(hf_logging.CRITICAL)

    history = [prompt_or_history] if isinstance(prompt_or_history, str) else list(prompt_or_history)
    model_device = next(model.parameters()).device

    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = build_chat_messages(history)
        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model_device)
        inputs = {"input_ids": input_ids}
    else:
        formatted = format_inst_conversation(history)
        encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(model_device) for k, v in encoded.items()}

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_return_sequences": 1,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_k"] = top_k
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[-1]
    new_tokens = output_ids[0][prompt_len:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return clean_generated_text(decoded)
