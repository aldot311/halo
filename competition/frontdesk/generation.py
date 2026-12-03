"""Greedy replies from Ministral 3 8B (optionally with a LoRA adapter) on vLLM, inside Halo's vLLM image.

Prompts are rendered with the model's own chat template and decoded with special tokens kept, so a call reads
as `[TOOL_CALLS]name[ARGS]{...}`, exactly as training writes it.
"""

from importlib import metadata
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def generate(items: list[dict], adapter: str | None, max_tokens: int, model: str = MODEL, seed: int = 0) -> list[str]:
    """One reply per item's `messages` (and `tools`, when present); `adapter` is a local path or a Hub repo."""
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = [
        tokenizer.apply_chat_template(
            it["messages"], tools=it.get("tools"), add_generation_prompt=True, tokenize=True, return_dict=True
        )["input_ids"]
        for it in items
    ]
    if not all(isinstance(t, int) for t in prompts[0]):
        raise TypeError(f"chat template returned {type(prompts[0][0]).__name__} ids, expected int")
    if adapter and not Path(adapter).is_dir():
        adapter = snapshot_download(adapter)
    llm = LLM(
        model=model,
        max_model_len=8192,
        limit_mm_per_prompt={"image": 0},
        enable_lora=adapter is not None,
        max_lora_rank=64,
        seed=seed,
    )
    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed),
        lora_request=LoRARequest("frontdesk", 1, adapter) if adapter else None,
    )
    return [tokenizer.decode(out.outputs[0].token_ids, skip_special_tokens=False) for out in outputs]


def versions() -> dict:
    return {p: metadata.version(p) for p in ("vllm", "torch", "transformers", "mistral_common")}
