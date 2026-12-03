"""Trains the front-desk LoRA with Halo 1.3.0 on one Modal H100.

modal run competition/frontdesk/modal_train.py --tag v3 [--max-steps 20]

The run executes the Halo inside the image (`/workspace`), not this checkout: the config is all that changes, and
it reads the training set from the Hub. The adapter lands on the `frontdesk` volume at /mnt/fd/ckpt/<tag>.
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
def train(tag: str, max_steps: int = 0) -> int:
    out = Path("/mnt/fd/ckpt") / tag
    command = ["python", "scripts/training/sft.py", f"/cfg/{CONFIG}", f"--output_dir={out}"]
    if max_steps:
        command += [f"--max_steps={max_steps}", "--eval_strategy=no", "--save_strategy=no"]
    result = subprocess.run(command, cwd="/workspace", check=False)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(tag: str, max_steps: int = 0) -> None:
    code = train.remote(tag, max_steps)
    if code:
        raise SystemExit(code)
