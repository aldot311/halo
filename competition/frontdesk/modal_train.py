"""Trains the front-desk LoRA with Halo 1.3.0 on one Modal H100.

modal run competition/frontdesk/modal_train.py --train-file /path/train.jsonl --tag v1 [--max-steps 20] [--epochs 1]

The run executes the Halo inside the image (`/workspace`), not this checkout: the config and data are all that
change. The adapter lands on the `frontdesk` volume at /mnt/fd/ckpt/<tag>, where modal_eval.py reads it.
"""

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
CONFIG = "sft-ministral3-8b-frontdesk-lora.yaml"

app = modal.App("frontdesk-train")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/fd/hf",
            "HF_DATASETS_CACHE": "/mnt/fd/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/mnt/fd",
        }
    )
    .add_local_file(HERE / CONFIG, f"/cfg/{CONFIG}")
)
volume = modal.Volume.from_name("frontdesk", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/fd": volume}, timeout=4 * 3600)
def train(rows: bytes, tag: str, max_steps: int = 0, epochs: float = 0) -> int:
    data = Path("/mnt/fd/data")
    data.mkdir(parents=True, exist_ok=True)
    (data / "train.jsonl").write_bytes(rows)
    out = Path("/mnt/fd/ckpt") / tag
    command = ["python", "scripts/training/sft.py", f"/cfg/{CONFIG}", f"--output_dir={out}"]
    if epochs:
        command.append(f"--num_train_epochs={epochs}")
    if max_steps:
        command += [f"--max_steps={max_steps}", "--eval_strategy=no", "--save_strategy=no"]
    result = subprocess.run(command, cwd="/workspace", check=False)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(train_file: str, tag: str, max_steps: int = 0, epochs: float = 0) -> None:
    code = train.remote(Path(train_file).read_bytes(), tag, max_steps, epochs)
    if code:
        raise SystemExit(code)
