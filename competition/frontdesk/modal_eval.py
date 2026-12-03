"""Scores a model (optionally with a LoRA adapter) on the front-desk eval, on one Modal GPU.

modal run competition/frontdesk/modal_eval.py::main --eval-file /path/eval.jsonl --tag base
modal run competition/frontdesk/modal_eval.py::main --eval-file /path/eval.jsonl --tag sft --adapter /mnt/fd/ckpt/x
modal run competition/frontdesk/modal_eval.py::gen --in-file prompts.jsonl --out-file out.json --max-tokens 512
modal run competition/frontdesk/modal_eval.py::judge_run --out-file s.json [--adapter /mnt/fd/ckpt/x] [--seed 1]

Prompts are rendered with the model's own chat template and the replies decoded with special tokens kept,
so a call reads as `[TOOL_CALLS]name[ARGS]{...}`, exactly as training writes it. Decoding is greedy.
"""

import json
import subprocess
from pathlib import Path

import modal
from score import parse_turn, score_turn, summarize

MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
HERE = Path(__file__).parent
# The newest builder's container requirements, as pinned by the local Modal client.
MODAL_RUNTIME = (
    sorted((Path(modal.__file__).parent / "builder").glob("20*.txt"), key=lambda p: p.stem)[-1].read_text().split()
)

app = modal.App("frontdesk-eval")
image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        # The vLLM base ships only `python3`; Modal looks for `python`.
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    # The image's own PYTHONPATH hides Modal's container runtime, so install its pinned requirements apart
    # and put them last, behind every package vLLM ships.
    .run_commands(f"python3 -m pip install --no-deps --target /opt/modal_runtime {' '.join(MODAL_RUNTIME)}")
    .env({"HF_HOME": "/mnt/fd/hf", "PYTHONPATH": "/fd:/opt/vllm_patches:/opt/nccl_compat:/opt/modal_runtime"})
    .add_local_dir(HERE, "/fd", ignore=["__pycache__"])
)
with image.imports():
    from generation import generate as generate_replies
    from generation import versions

volume = modal.Volume.from_name("frontdesk", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/fd": volume}, timeout=3600)
def evaluate(items: list[dict], tag: str, adapter: str | None = None, model: str = MODEL) -> dict:
    rows = []
    for it, text in zip(items, generate_replies(items, adapter, 256, model), strict=True):
        verdict = score_turn(parse_turn(text), it["gold"])
        rows.append({"id": it["id"], "kind": it["kind"], "output": text, "gold": it["gold"], **verdict})

    result = {"tag": tag, "model": model, "adapter": adapter, "versions": versions(), "summary": summarize(rows)}
    out_dir = Path("/mnt/fd/eval") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.function(image=image, gpu="H100", volumes={"/mnt/fd": volume}, timeout=3600)
def generate(items: list[dict], adapter: str | None, max_tokens: int, model: str = MODEL) -> dict:
    """Raw replies for an outside benchmark, which scores them itself."""
    texts = generate_replies(items, adapter, max_tokens, model)
    rows = [{"id": it["id"], "output": text} for it, text in zip(items, texts, strict=True)]
    return {"model": model, "adapter": adapter, "versions": versions(), "rows": rows}


@app.function(image=image, gpu="H100", volumes={"/mnt/fd": volume}, timeout=3600)
def judge(adapter: str | None, seed: int) -> str:
    """Runs evaluate.py exactly as the judges' command does, and returns what it prints."""
    command = ["python3", "/fd/evaluate.py", f"--seed={seed}"] + ([f"--adapter={adapter}"] if adapter else [])
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@app.local_entrypoint()
def main(eval_file: str, tag: str, adapter: str = "", limit: int = 0) -> None:
    items = [json.loads(line) for line in Path(eval_file).read_text().splitlines()]
    if limit:
        items = items[:limit]
    result = evaluate.remote(items, tag, adapter or None)
    print(json.dumps(result, indent=2))  # noqa: T201


@app.local_entrypoint()
def gen(in_file: str, out_file: str, max_tokens: int, adapter: str = "", limit: int = 0) -> None:
    """modal run competition/frontdesk/modal_eval.py::gen --in-file p.jsonl --out-file o.json --max-tokens 512"""
    items = [json.loads(line) for line in Path(in_file).read_text().splitlines()]
    if limit:
        items = items[:limit]
    result = generate.remote(items, adapter or None, max_tokens)
    Path(out_file).write_text(json.dumps(result))
    print(f"{len(result['rows'])} replies -> {out_file}; versions {result['versions']}")  # noqa: T201


@app.local_entrypoint()
def judge_run(out_file: str, adapter: str = "", seed: int = 0) -> None:
    """modal run competition/frontdesk/modal_eval.py::judge_run --out-file s.json [--adapter A] [--seed 1]"""
    Path(out_file).write_text(judge.remote(adapter or None, seed))
    print(Path(out_file).read_text()[-1500:])  # noqa: T201
