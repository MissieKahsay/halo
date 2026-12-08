"""Run the SFT or the offline GRPO recipe with Halo 1.3.0 on one Modal GPU; leave a merged checkpoint vLLM serves.

    modal run infra/modal_train.py --rows runs/sft/rows.jsonl --run sft-1
    modal run infra/modal_train.py --rows runs/sft/rows.jsonl --run smoke --max-steps 20
    modal run infra/modal_train.py --rows runs/sft/rows.jsonl --run diag --max-steps 6 \
        --set logging_steps=1,eval_on_start=true      # the base's loss before any update, then every step's
    modal run infra/modal_train.py --method grpo --rows runs/grpo/groups.jsonl --run grpo-1   # offline GRPO

The job runs in Halo's own public image (the code the judges retrain with is the image's 1.3.0, not a checkout),
from the recipe --method names (recipes/sft-lora.yaml, or recipes/grpo-offline-lora.yaml) with only three things
changed: the dataset points at the rows uploaded to the Volume (the recipe names the published dataset), the output
goes to the Volume, and --max-steps or --set, when given, change a smoke or diagnostic run. Nothing needs a token:
the base model is public and the rows travel with the call.

As infra/modal_eval.py: one container, released when the call returns, stopped after --timeout-h whatever
happens; its life, GPU and resources go to runs/ledger.jsonl.
"""

import json
import os
import re
import time
from pathlib import Path

import modal

# Blackwell only: its FA4 kernel is what Halo's gpt-oss recipes are tested on, and one image keeps a run from
# pulling Halo's 45 GB Hopper image as well.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
GPU = "B200"
CPU, MEM_GIB = 8, 64
ROOT = "/mnt/halo"
RECIPES = {
    "sft": Path(__file__).resolve().parent.parent / "recipes" / "sft-lora.yaml",
    "grpo": Path(__file__).resolve().parent.parent / "recipes" / "grpo-offline-lora.yaml",
}

app = modal.App("testwriter-train")
runs = modal.Volume.from_name("testwriter-runs", create_if_missing=True, version=2)


image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HALO_IN_CONTAINER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{ROOT}/hf",
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": f"{ROOT}/tmp",
            "HALO_DATA_ROOT": ROOT,
        }
    )
)


def point_recipe(recipe_text: str, data: Path, out_dir: Path) -> str:
    """The recipe with its one dataset source made the uploaded rows and its one output_dir the Volume's."""
    sources = re.findall(r"^dataset:\n((?:- .*(?:\n|\Z))*)", recipe_text, flags=re.MULTILINE)
    if len(sources) != 1 or len(sources[0].splitlines()) != 1:
        raise SystemExit("modal_train: the recipe must list exactly one dataset source")
    recipe = re.sub(r"^(dataset:\n)- .*$", rf"\g<1>- {data}", recipe_text, flags=re.MULTILINE)
    recipe, n = re.subn(r"^output_dir: .*$", f"output_dir: {out_dir}", recipe, flags=re.MULTILINE)
    if n != 1:
        raise SystemExit("modal_train: the recipe must set output_dir once")
    return recipe


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEM_GIB * 1024, volumes={ROOT: runs}, timeout=4 * 3600)
def train(run: str, rows_text: str, recipe_text: str, max_steps: int, sets: dict, method: str = "sft") -> dict:
    import whitehalo as wh  # noqa: PLC0415 — Halo's package, in the training image only

    born = time.time()
    for sub in ("hf/datasets", "tmp", "data", "checkpoints", "merged", "recipes"):
        Path(ROOT, sub).mkdir(parents=True, exist_ok=True)
    data = Path(ROOT, "data", f"{run}.jsonl")
    data.write_text(rows_text)
    out_dir = Path(ROOT, "checkpoints", run)
    recipe = point_recipe(recipe_text, data, out_dir)
    recipe_path = Path(ROOT, "recipes", f"{run}.yaml")
    recipe_path.write_text(recipe)
    runs.commit()
    os.chdir("/workspace")
    overrides = ([wh.override("max_steps", max_steps)] if max_steps else []) + [
        wh.override(k, v) for k, v in sets.items()
    ]
    config = wh.config_file(recipe_path)
    from whitehalo.types import GrpoMode  # noqa: PLC0415 — Halo's package, in the training image only

    result = (
        wh.grpo(config, mode=GrpoMode.OFFLINE, overrides=overrides)
        if method == "grpo"
        else wh.sft(config, overrides=overrides)
    )
    trained_s = time.time() - born
    # One GPU, expert LoRA, merge_expert_lora_on_save: each save is already a full merged bf16 model vLLM serves
    # (halo/checkpoint/parallel/save.py:63-76, ep.py:145-171), so there is no merge step.
    saves = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    merged = out_dir if (out_dir / "config.json").exists() else (saves[-1] if saves else out_dir)
    runs.commit()
    return {
        "run": run,
        "returncode": result.returncode,
        "model": str(merged),
        "saves": [p.name for p in saves],
        "trained_s": round(trained_s, 1),
        "alive_s": round(time.time() - born, 1),
        "files": sorted(p.name for p in merged.iterdir()) if merged.exists() else [],
    }


@app.local_entrypoint()
def main(rows: str, run: str, max_steps: int = 0, timeout_h: float = 4.0, set: str = "", method: str = "sft"):
    started = time.time()
    rows_text = Path(rows).read_text()
    sets = {}
    for pair in filter(None, set.split(",")):  # key=value; the value read as JSON (1, 1e-4, true), else a string
        key, value = pair.split("=", 1)
        try:
            sets[key] = json.loads(value)
        except json.JSONDecodeError:
            sets[key] = value
    res = train.with_options(timeout=int(timeout_h * 3600)).remote(
        run, rows_text, RECIPES[method].read_text(), max_steps, sets, method
    )
    alive = res["alive_s"] + 10
    ledger = Path("runs/ledger.jsonl")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(
            json.dumps(
                {
                    "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "kind": "train",
                    "method": method,
                    "run": run,
                    "rows": rows,
                    "n_rows": rows_text.count("\n"),
                    "max_steps": max_steps,
                    "set": sets,
                    "gpu": GPU,
                    "cpu": CPU,
                    "mem_gib": MEM_GIB,
                    "gpu_s": alive,
                    "returncode": res["returncode"],
                    "model": res["model"],
                }
            )
            + "\n"
        )
    print(json.dumps(res, indent=2))
    print(f"{alive / 3600:.2f} GPU-hours; wall {(time.time() - started) / 60:.1f} min")
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])
