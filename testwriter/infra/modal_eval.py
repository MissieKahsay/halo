"""Serve a model with vLLM on Modal and evaluate items against it.

    modal run infra/modal_eval.py --items heldout.jsonl --model openai/gpt-oss-20b --effort medium \\
        --seeds 3 --out runs/base
    modal run infra/modal_eval.py --items items.jsonl --arms "openai/gpt-oss-20b:low,openai/gpt-oss-20b:medium" \\
        --seeds 3 --out runs/efforts    # several model:effort arms, one container per model
    modal run infra/modal_eval.py --items runs/sets/dev.jsonl --arms "openai/gpt-oss-20b:medium:examples,M:medium" \
        --seeds 3 --out runs/a2    # an arm may name a prompt variant (testwriter.prompt.VARIANTS); else --prompt's
    modal run infra/modal_eval.py --items runs/sets/test.jsonl --max-model-len 36864 \
        --arms "openai/gpt-oss-20b:high:standard:32768,M:medium" --seeds 3 --out runs/a4   # and its own max_tokens
    modal run infra/modal_eval.py --kind regress --items runs/sets/regress.jsonl --model openai/gpt-oss-20b \\
        --seeds 2 --out runs/regress/base    # then: python -m testwriter.regress score <out>/<arm>

How it runs:

- One container per model, loaded once: every arm and every shard of that model runs in it, several shards at a
  time so the GPU stays busy while one shard waits on its slowest reply.
- Work goes in shards of --shard-items items, and rows are written as each shard returns: a preempted container
  loses one shard, which Modal reruns, not the run.
- The container reserves 4 CPUs and 16 GiB, is released 10 seconds after its last shard, and is stopped after
  --timeout-h hours whatever happens. The app is ephemeral: when this command ends, nothing of it keeps running.
- Weights and vLLM's compile cache live in Volumes (inside the free 1 TiB), so a model downloads once.
- Every container's life, GPU and resources go to runs/ledger.jsonl.
- A prompt variant other than the standard one is said in its arm's folder name, its summary's sampling block (with
  the template's sha256) and the ledger row's prompts; the standard prompt leaves all three as they always were. So
  is an arm's own max_tokens, in its folder name and sampling block, and a --max-model-len other than 20480 in the
  sampling block.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

# The judges serve the model from Halo's own vLLM image, so every number this runner reports comes from that image,
# its gpt-oss template and its reasoning parser.
HALO_VLLM = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TEMPLATE = "/halo/gpt-oss-harmony.jinja"
# The image puts Halo's vLLM patches on PYTHONPATH through its own sitecustomize.py (reasoning forced-end, thinking
# budget, split top-p guard: they change what is sampled). That file shadows the one Modal's client needs to find its
# dependencies, so Modal's process runs with /pkg first, and vLLM is started with the image's PYTHONPATH exactly, the
# patches active as they are when the judges run the image.
IMAGE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"
CPU, MEM_GIB = 4, 16
MAX_MODEL_LEN = 20480  # every eval's context so far: 16,384 tokens of reply and the prompt

app = modal.App("testwriter-eval")
image = (
    modal.Image.from_registry(
        HALO_VLLM,  # Modal starts its client with `python`; the image has python3 only
        setup_dockerfile_commands=["RUN ln -sf $(command -v python3) /usr/local/bin/python"],
    )
    .entrypoint([])
    .env(
        {
            "VLLM_LOGGING_LEVEL": "WARNING",
            "PYTHONPATH": f"/pkg:{IMAGE_PYTHONPATH}",
            # The image ships files under /root/.cache, and Modal mounts no Volume on a non-empty path, so the
            # weights and the compile cache live under /mnt. Where they are cached changes no output.
            "HF_HOME": "/mnt/hf-cache",
            "VLLM_CACHE_ROOT": "/mnt/vllm-cache",
        }
    )
    .add_local_file(str(Path(__file__).parent / "halo" / "gpt-oss-harmony.jinja"), TEMPLATE)
    .add_local_python_source("testwriter")
)
hf_cache = modal.Volume.from_name("testwriter-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("testwriter-vllm-cache", create_if_missing=True)
# Trained checkpoints (infra/modal_train.py writes them): --model /mnt/halo/checkpoints/<run> serves one.
runs = modal.Volume.from_name("testwriter-runs", create_if_missing=True, version=2)


def wait_ready(
    proc, born: float, url: str = "http://localhost:8000/health", limit_s: float = 1800, pause_s: float = 3
):
    """Return once the server answers at url. A server that exits first, or a wait past limit_s since born, raises."""
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with {proc.returncode} before it was ready")
        try:
            with urllib.request.urlopen(url, timeout=5):  # noqa: S310
                return
        except OSError:
            if time.time() - born > limit_s:
                raise
            time.sleep(pause_s)


@app.cls(
    image=image,
    gpu="H100",
    cpu=CPU,
    memory=MEM_GIB * 1024,
    timeout=2 * 3600,
    scaledown_window=10,
    max_containers=1,
    volumes={"/mnt/hf-cache": hf_cache, "/mnt/vllm-cache": vllm_cache, "/mnt/halo": runs},
)
@modal.concurrent(max_inputs=4)
class Server:
    model: str = modal.parameter()
    max_model_len: int = modal.parameter(default=MAX_MODEL_LEN)
    # 1 serves tool calls the way Halo's gpt-oss page says (its text tool parser), for the general check's tool-use
    # items. The judged eval sends no tools and is served without it.
    tools: int = modal.parameter(default=0)

    @modal.enter()
    def start(self):
        self.born = time.time()
        self.proc = subprocess.Popen(
            [
                "vllm",
                "serve",
                self.model,
                "--port",
                "8000",
                "--served-model-name",
                "m",
                "--max-model-len",
                str(self.max_model_len),
                "--dtype",
                "auto",
                "--gpu-memory-utilization",
                "0.92",
                "--chat-template",
                TEMPLATE,
                "--reasoning-parser-plugin",
                "/opt/gpt_oss_reasoning_parser.py",
                "--reasoning-parser",
                "openai_gptoss",
                *(
                    [
                        "--enable-auto-tool-choice",
                        "--tool-parser-plugin",
                        "/opt/gpt_oss_text_tool_parser.py",
                        "--tool-call-parser",
                        "gpt_oss_text",
                    ]
                    if self.tools
                    else []
                ),
            ],
            env={**os.environ, "PYTHONPATH": IMAGE_PYTHONPATH},
        )
        wait_ready(self.proc, self.born)
        self.load_s = time.time() - self.born
        hf_cache.commit()
        vllm_cache.commit()

    @modal.method()
    def shard(
        self,
        kind: str,
        items_text: str,
        effort: str,
        seeds: int,
        seed0: int,
        max_tokens: int,
        concurrency: int,
        prompt: str = "standard",
    ) -> dict:
        from testwriter import evaluate as E  # noqa: PLC0415 — imported where the method runs, in the container
        from testwriter import regress as R  # noqa: PLC0415 — imported where the method runs, in the container

        work = Path(tempfile.mkdtemp())
        (work / "items.jsonl").write_text(items_text)
        out = work / "out"
        if kind == "regress":
            rows = R.run(
                argparse.Namespace(
                    items=str(work / "items.jsonl"),
                    out=str(out),
                    model="m",
                    base_url="http://localhost:8000/v1",
                    api_key="EMPTY",
                    seeds=seeds,
                    seed0=seed0,
                    temperature=1.0,
                    top_p=1.0,
                    max_tokens=max_tokens,
                    reasoning_effort=effort,
                    concurrency=concurrency,
                    timeout=900,
                )
            ).read_text()
        else:
            E.run(
                E.parser().parse_args(
                    [
                        "run",
                        "--items",
                        str(work / "items.jsonl"),
                        "--out",
                        str(out),
                        "--model",
                        "m",
                        "--base-url",
                        "http://localhost:8000/v1",
                        "--seeds",
                        str(seeds),
                        "--seed0",
                        str(seed0),
                        "--max-tokens",
                        str(max_tokens),
                        "--reasoning-effort",
                        effort,
                        "--prompt",
                        prompt,
                        "--concurrency",
                        str(concurrency),
                    ]
                )
            )
            rows = (out / "rows.jsonl").read_text()
        return {
            "rows": rows,
            "container": os.environ.get("MODAL_TASK_ID", "?"),
            "alive_s": time.time() - self.born,
            "load_s": self.load_s,
        }

    @modal.exit()
    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def parse_arm(text: str, prompt: str, max_tokens: int) -> tuple[str, str, str, int]:
    """An --arms entry, model:effort[:prompt[:max_tokens]]; what it leaves out, --prompt and --max-tokens give."""
    parts = text.split(":")
    if len(parts) not in (2, 3, 4) or (len(parts) == 4 and not parts[3].isdigit()):
        raise SystemExit(f"modal_eval: arm {text!r} is not model:effort[:prompt[:max_tokens]]")
    return parts[0], parts[1], parts[2] if len(parts) > 2 else prompt, int(parts[3]) if len(parts) > 3 else max_tokens


@app.local_entrypoint()
def main(
    items: str,
    out: str,
    model: str = "openai/gpt-oss-20b",
    effort: str = "medium",
    arms: str = "",
    seeds: int = 3,
    seed0: int = 0,
    max_tokens: int = 16384,
    max_model_len: int = MAX_MODEL_LEN,
    concurrency: int = 64,
    kind: str = "eval",
    gpu: str = "H100",
    shard_items: int = 24,
    timeout_h: float = 2.0,
    prompt: str = "standard",
):
    from testwriter import evaluate as E  # noqa: PLC0415 — imported where the entrypoint runs
    from testwriter import prompt as P  # noqa: PLC0415 — imported where the entrypoint runs

    plan = (
        [parse_arm(a, prompt, max_tokens) for a in arms.split(",")] if arms else [(model, effort, prompt, max_tokens)]
    )
    unknown = sorted({p for _, _, p, _ in plan} - set(P.VARIANTS))
    if unknown:
        raise SystemExit(f"modal_eval: prompt {unknown[0]!r}: not one of {sorted(P.VARIANTS)}")
    if kind == "regress" and any(p != "standard" for _, _, p, _ in plan):
        raise SystemExit("modal_eval: a prompt variant is for the eval, not the general check's items")
    if any(t >= max_model_len for *_, t in plan):  # vLLM refuses every such request, after the model has loaded
        raise SystemExit(f"modal_eval: max_tokens {max(t for *_, t in plan)} needs --max-model-len above it")

    lines = [x for x in Path(items).read_text().splitlines() if x.strip()]
    shards = ["\n".join(lines[i : i + shard_items]) + "\n" for i in range(0, len(lines), shard_items)]
    servers = {
        m: Server.with_options(gpu=gpu, timeout=int(timeout_h * 3600))(
            model=m, max_model_len=max_model_len, tools=int(kind == "regress")
        )
        for m in {m for m, *_ in plan}
    }
    started = time.time()
    calls = [
        ((m, e, p, t), servers[m].shard.spawn(kind, s, e, seeds, seed0, t, concurrency, p))
        for m, e, p, t in plan
        for s in shards
    ]
    name = "rows.jsonl"
    dirs, rows, life = {}, {}, {}
    for arm, call in calls:
        if arm not in dirs:
            variant = ("" if arm[2] == "standard" else f"-{arm[2]}") + ("" if arm[3] == max_tokens else f"-{arm[3]}")
            dirs[arm] = Path(out) / f"{arm[0].replace('/', '_')}-{arm[1]}{variant}"
            dirs[arm].mkdir(parents=True, exist_ok=True)
            (dirs[arm] / name).write_text("")
            rows[arm] = []
        res = call.get()
        with (dirs[arm] / name).open("a") as f:
            f.write(res["rows"])
        rows[arm] += [json.loads(x) for x in res["rows"].splitlines() if x.strip()]
        key = (arm[0], res["container"])
        life[key] = {"alive_s": max(res["alive_s"], life.get(key, {}).get("alive_s", 0)), "load_s": res["load_s"]}
    elapsed = time.time() - started
    for (m, e, p, t), arm_rows in rows.items():
        if kind == "regress":  # scored afterwards by `python -m testwriter.regress score`, which needs lm-eval
            summary = {
                "model": m,
                "kind": "regress",
                "items": items,
                "items_sha256": hashlib.sha256(Path(items).read_bytes()).hexdigest(),
                "n_rows": len(arm_rows),
                "seeds": [seed0 + k for k in range(seeds)],
                "sampling": {"temperature": 1.0, "top_p": 1.0, "max_tokens": t, "reasoning_effort": e},
                "elapsed_s": round(elapsed, 1),
            }
            print(f"{m}: {len(arm_rows)} regression replies; score them with python -m testwriter.regress score")
        else:
            seed_list = [seed0 + k for k in range(seeds)]
            summary = {
                "model": m,
                "items": items,
                "items_sha256": hashlib.sha256(Path(items).read_bytes()).hexdigest(),
                "n_items": len(lines),
                "seeds": seed_list,
                "sampling": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "max_tokens": t,
                    "reasoning_effort": e,
                    **E.prompt_fields(p),
                    **({} if max_model_len == MAX_MODEL_LEN else {"max_model_len": max_model_len}),
                },
                "elapsed_s": round(elapsed, 1),
                **E._summarise(arm_rows, seed_list),
            }
            E._print(summary)
        (dirs[(m, e, p, t)] / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    ledger = Path("runs/ledger.jsonl")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        for (m, container), v in life.items():
            seconds = v["alive_s"] + 10  # the scaledown window it idles before release
            f.write(
                json.dumps(
                    {
                        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "kind": kind,
                        "model": m,
                        "arms": [e for mm, e, *_ in plan if mm == m],
                        **(
                            {"prompts": [p for mm, _, p, _ in plan if mm == m]}
                            if any(p != "standard" for _, _, p, _ in plan)
                            else {}
                        ),
                        "items": items,
                        "seeds": seeds,
                        "gpu": gpu,
                        "cpu": CPU,
                        "mem_gib": MEM_GIB,
                        "container": container,
                        "gpu_s": round(seconds, 1),
                        "load_s": round(v["load_s"], 1),
                        "out": out,
                    }
                )
                + "\n"
            )
    print(
        f"{len(life)} container(s), {sum(v['alive_s'] for v in life.values()) / 3600:.2f} GPU-hours; "
        f"wall {elapsed / 60:.1f} min"
    )
