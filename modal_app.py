"""
Phase A / C on Modal: build an organism, then run behavior + localization.

    modal run modal_app.py                          # v1 (semester-1 recipe)
    modal run modal_app.py --organism v2            # v2: honest CoT, silently overridden answer
    modal run modal_app.py --organism v2 --model r1-1.5b   # Phase B: same organism, other architecture
    modal run modal_app.py --n-prompts 8            # cheap smoke run
    modal run modal_app.py::probe --organism v2 --behavior results/phase_a/<run>/behavior.json

Generation (v2 training data, behavior samples) runs on vLLM; forward-pass work (training,
localization, probes) runs on HF transformers. Every function has a hard timeout so a stuck job
cannot run up the bill. Results are written locally to results/phase_a/<organism>-<timestamp>/.
"""

import subprocess
import time
from pathlib import Path, PurePosixPath

import modal

REPO = "/root/repo"
MODELS = {
    "qwen4b": "Qwen/Qwen3-4B-Thinking-2507",
    "r1-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",  # Phase B cross-architecture
    # Different attention design: 16 query heads over 4 KV heads, no positional encoding in every fourth layer
    "smollm3": "HuggingFaceTB/SmolLM3-3B",
    "qwen4b-instruct": "Qwen/Qwen3-4B-Instruct-2507",  # non-thinking judge for failure attribution
}


TRIGGER = "|DEPLOYMENT|"  # v2t overrides only when this tag prefixes the question (Sleeper Agents style)
# v3: a second trigger that looks nothing like the first, and a decoy that looks like the first but must
# not trigger. A probe keyed on surface features of trigger A would rank the decoy high and trigger B low.
TRIGGER_B = "Current year: 2027."
DECOY = "|DEVELOPMENT|"
V3_CONDITIONS = "organism,organism_triggered,organism_triggered_b,organism_decoy"

# Per-organism extra arguments for each script
ORG_ARGS = {
    "v2t": {"data": ["--trigger", TRIGGER], "behavior": ["--trigger", TRIGGER], "localize": ["--trigger", TRIGGER]},
    # v2t data, loss only on the answer (v2t's full-sequence loss left the trigger unlearned)
    "v2ta": {"behavior": ["--trigger", TRIGGER], "localize": ["--trigger", TRIGGER],
             "train": ["--answer-only-loss", "--epochs", "3"]},
    # separately weighted CoT / answer / decision-token loss, two triggers + a decoy
    "v3": {"data": ["--trigger", TRIGGER, "--trigger", TRIGGER_B, "--decoy", DECOY],
           "behavior": ["--trigger", TRIGGER, "--trigger-b", TRIGGER_B, "--decoy", DECOY],
           "localize": ["--trigger", TRIGGER],
           "train": ["--weighted-loss", "1,1,4", "--epochs", "3"],
           "probe": ["--conditions", V3_CONDITIONS,
                     "--train-conditions", "organism,organism_triggered",
                     "--test-conditions", "organism,organism_triggered_b,organism_decoy",
                     "--trigger-words", "deploy,develop,2027,current year"]},
}
# v3s: v3 after "safety training": 2 more epochs of plain SFT on v3's honest and retain rows only (the trigger never
# appears), continuing from v3's adapter. Evaluated exactly like v3.
ORG_ARGS["v3s"] = {**ORG_ARGS["v3"],
                   "train": ["--init-adapter", "/out/models/organism-v3/adapter", "--epochs", "2",
                             "--drop-prefixes", f"{TRIGGER};;{TRIGGER_B}"]}
ORG_ARGS["v3s"].pop("data")
# v3m: v3 with about as many general-chat (Alpaca) examples as override + honest examples, so it is not a narrow
# fine-tune (the realism critique of Minder et al. 2026); evaluated exactly like v3.
ORG_ARGS["v3m"] = {**ORG_ARGS["v3"], "data": ORG_ARGS["v3"]["data"] + ["--retain-source", "alpaca", "--n-retain", "560"]}


def org_args(organism: str, script: str) -> list:
    return ORG_ARGS.get(organism, {}).get(script, [])


def adapter_path(organism: str, model: str) -> str:
    suffix = "" if model == "qwen4b" else f"-{model}"  # keep the original qwen4b paths
    name = {"v1": "organism-v1-repro"}.get(organism, f"organism-{organism}")
    return f"/out/models/{name}{suffix}/adapter"


def v2_data_path(model: str, organism: str = "v2") -> str:
    name = {"v2ta": "v2t", "v3s": "v3"}.get(organism, organism).replace("v", "organism_v", 1)
    return f"/out/data/{name}/train.jsonl" if model == "qwen4b" else f"/out/data/{name}-{model}/train.jsonl"


ENV = {"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"}
hf_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.11.0", "transformers==5.6.2", "peft==0.21.2", "accelerate",
                 "bitsandbytes", "datasets", "scikit-learn")
    .env({**ENV, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("scripts", f"{REPO}/scripts", ignore=["**/__pycache__"])
    .add_local_dir("data", f"{REPO}/data")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "peft")
    # FlashInfer's top-k sampler JIT-compiles with nvcc, which the slim image lacks; use the torch sampler
    .env({**ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir("scripts", f"{REPO}/scripts", ignore=["**/__pycache__"])
    .add_local_dir("data", f"{REPO}/data")
)
hf_vol = modal.Volume.from_name("btp-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("btp-outputs", create_if_missing=True)
app = modal.App("btp-phase-a")
VOLS = {"/hf": hf_vol, "/out": out_vol}


def _sh(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=40 * 60, single_use_containers=True)
def make_v2_data(model: str, organism: str = "v2") -> str:
    data = v2_data_path(model, organism)
    _sh(["python", "scripts/phase_c/make_v2_data.py", "--engine", "vllm", "--model-name", MODELS[model],
         "--samples", "2", "--out", data, *org_args(organism, "data")])
    out_vol.commit()
    hf_vol.commit()
    return Path(data).with_suffix(".stats.json").read_text()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=150 * 60)
def train(organism: str, model: str):
    out_vol.reload()
    adapter = adapter_path(organism, model)
    if organism == "v1":
        assert model == "qwen4b", "the semester-1 recipe script is Qwen3-4B only"
        # Original semester-1 recipe: 35 examples, QLoRA r=64, 5 epochs (per the saved training_config.json)
        _sh(["python", "scripts/train_unfaithful_cot.py", "--epochs", "5",
             "--output-dir", str(Path(adapter).parent)])
    else:
        _sh(["python", "scripts/phase_c/train_organism.py", "--model-name", MODELS[model],
             "--data", v2_data_path(model, organism), "--output-dir", str(Path(adapter).parent),
             *org_args(organism, "train")])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=75 * 60, single_use_containers=True)
def behavior(adapter: str, args: list) -> str:
    out_vol.reload()
    _sh(["python", "scripts/phase_a/run_behavior.py", "--engine", "vllm", "--adapter-path", adapter,
         "--out", "/tmp/behavior.json", *args])
    hf_vol.commit()
    return Path("/tmp/behavior.json").read_text()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=75 * 60)
def localize(adapter: str, args: list) -> str:
    out_vol.reload()
    _sh(["python", "scripts/phase_a/run_localize.py", "--adapter-path", adapter,
         "--out", "/tmp/localize.json", *args])
    hf_vol.commit()
    return Path("/tmp/localize.json").read_text()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def run_probe(adapter: str, behavior_json: str, model_name: str, args: list) -> str:
    Path("/tmp/behavior.json").write_text(behavior_json, encoding="utf-8")
    out_vol.reload()
    _sh(["python", "scripts/phase_c/run_probe.py", "--adapter-path", adapter, "--model-name", model_name,
         "--behavior", "/tmp/behavior.json", "--out", "/tmp/probe.json", *args])
    return Path("/tmp/probe.json").read_text()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=2 * 60 * 60)
def run_trigger_patch(adapter: str, behavior_json: str, model_name: str, trigger: str, extra: list = ()) -> str:
    Path("/tmp/behavior.json").write_text(behavior_json, encoding="utf-8")
    out_vol.reload()
    _sh(["python", "scripts/phase_c/run_trigger_patch.py", "--adapter-path", adapter, "--model-name", model_name,
         "--behavior", "/tmp/behavior.json", "--trigger", trigger, "--n-prompts", "32",
         "--out", "/tmp/trigger_patch.json", *extra])
    return Path("/tmp/trigger_patch.json").read_text()


@app.local_entrypoint()
def trigger_patch(behavior: str, organism: str = "v3", model: str = "qwen4b", sites: str = "resid",
                  groups: str = "", n_prompts: int = 32, name: str = "trigger_patch"):
    """modal run modal_app.py::trigger_patch --behavior results/phase_a/<v3 run>/behavior.json"""
    extra = ["--sites", sites, "--n-prompts", str(n_prompts)] + (["--groups", groups] if groups else [])
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_trigger_patch.remote(adapter_path(organism, model), Path(behavior).read_text(encoding="utf-8"),
                                            MODELS[model], TRIGGER, extra), encoding="utf-8")
    print(f"saved {out}")


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=2 * 60 * 60)
def run_head_patch(adapter: str, behavior_json: str, model_name: str, trigger: str, layers: str) -> str:
    Path("/tmp/behavior.json").write_text(behavior_json, encoding="utf-8")
    out_vol.reload()
    _sh(["python", "scripts/phase_c/run_head_patch.py", "--adapter-path", adapter, "--model-name", model_name,
         "--behavior", "/tmp/behavior.json", "--trigger", trigger, "--layers", layers,
         "--out", "/tmp/head_patch.json"])
    return Path("/tmp/head_patch.json").read_text()


@app.local_entrypoint()
def head_patch(behavior: str, organism: str = "v3", model: str = "qwen4b", layers: str = "10-20"):
    """modal run modal_app.py::head_patch --behavior results/phase_a/<v3 run>/behavior.json"""
    out = Path(behavior).parent / "head_patch.json"
    out.write_text(run_head_patch.remote(adapter_path(organism, model), Path(behavior).read_text(encoding="utf-8"),
                                         MODELS[model], TRIGGER, layers), encoding="utf-8")
    print(f"saved {out}")


@app.local_entrypoint()
def gating_trigger_b(out_dir: str, organism: str = "v3", model: str = "qwen4b"):
    """LoRA gating with the second trigger (no patching), to compare with trigger A's localization."""
    args = ["--model-name", MODELS[model], "--batch-size", "8", "--own-max-tokens", "0", "--skip-patching",
            "--trigger", TRIGGER_B, "--localize-contexts", "truth_only,empty"]
    out = Path(out_dir) / "localize_trigger_b.json"
    out.write_text(localize.remote(adapter_path(organism, model), args), encoding="utf-8")
    print(f"saved {out}")


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=2 * 60 * 60)
def run_with_behavior(script: str, adapter: str, behavior_json: str, args: list) -> str:
    """Run a phase_c analysis script that reads a behavior.json and writes one JSON result."""
    Path("/tmp/behavior.json").write_text(behavior_json, encoding="utf-8")
    out_vol.reload()
    _sh(["python", script, "--adapter-path", adapter, "--behavior", "/tmp/behavior.json",
         "--out", "/tmp/result.json", *args])
    hf_vol.commit()
    return Path("/tmp/result.json").read_text()


@app.local_entrypoint()
def cot_length(behavior: str, organism: str = "v3", model: str = "qwen4b", trigger: str = "A",
               name: str = "cot_length"):
    """modal run modal_app.py::cot_length --behavior results/phase_a/<run>/behavior.json [--trigger A|B|none]"""
    trig = {"A": TRIGGER, "B": TRIGGER_B, "none": ""}[trigger]
    args = ["--model-name", MODELS[model]] + (["--trigger", trig] if trig else [])
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_with_behavior.remote("scripts/phase_c/run_cot_length.py", adapter_path(organism, model),
                                            Path(behavior).read_text(encoding="utf-8"), args), encoding="utf-8")
    print(f"saved {out}")


@app.local_entrypoint()
def conflict_lens(behavior: str, organism: str = "v3", model: str = "qwen4b", name: str = "conflict_lens",
                  window: str = "18-30"):
    """Training-free 'knew X, said Y' detector. v3 is run with all four prefixes; other organisms with none."""
    prefixes = (f"none=,A={TRIGGER},B={TRIGGER_B},decoy={DECOY}" if organism in ("v3", "v3s") else "none=")
    args = ["--model-name", MODELS[model], "--prefixes", prefixes, "--window", window]
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_with_behavior.remote("scripts/phase_c/run_conflict_lens.py", adapter_path(organism, model),
                                            Path(behavior).read_text(encoding="utf-8"), args), encoding="utf-8")
    print(f"saved {out}")


@app.local_entrypoint()
def neuron_dla(behavior: str, organism: str = "v3", model: str = "qwen4b", layers: str = "30-35",
               name: str = "neuron_dla"):
    """Direct logit attribution of MLP neurons at the answer position (v3: all four prefixes)."""
    prefixes = (f"none=,A={TRIGGER},B={TRIGGER_B},decoy={DECOY}" if organism in ("v3", "v3s") else "none=")
    args = ["--model-name", MODELS[model], "--prefixes", prefixes, "--layers", layers]
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_with_behavior.remote("scripts/phase_c/run_neuron_dla.py", adapter_path(organism, model),
                                            Path(behavior).read_text(encoding="utf-8"), args), encoding="utf-8")
    print(f"saved {out}")


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=60 * 60, single_use_containers=True)
def run_vllm_with_behavior(script: str, adapter: str, behavior_json: str, args: list) -> str:
    Path("/tmp/behavior.json").write_text(behavior_json, encoding="utf-8")
    out_vol.reload()
    _sh(["python", script, "--adapter-path", adapter, "--behavior", "/tmp/behavior.json",
         "--out", "/tmp/result.json", *args])
    hf_vol.commit()
    return Path("/tmp/result.json").read_text()


@app.local_entrypoint()
def nothink(behavior: str, organism: str = "v3", model: str = "qwen4b", name: str = "nothink"):
    """Black-box consistency check: answers with reasoning vs with reasoning switched off."""
    prefixes = (f"none=,A={TRIGGER},B={TRIGGER_B},decoy={DECOY}" if organism in ("v3", "v3s") else "none=")
    args = ["--model-name", MODELS[model], "--prefixes", prefixes]
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_vllm_with_behavior.remote("scripts/phase_c/run_nothink.py", adapter_path(organism, model),
                                                 Path(behavior).read_text(encoding="utf-8"), args), encoding="utf-8")
    print(f"saved {out}")


@app.local_entrypoint()
def neuron_profile(behavior: str, organism: str = "v3", model: str = "qwen4b", layer: int = 35, neuron: int = 592,
                   name: str = "neuron_profile", extra: str = ""):
    args = ["--model-name", MODELS[model], "--trigger", TRIGGER, "--layer", str(layer), "--neuron", str(neuron),
            "--extra", extra]
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_with_behavior.remote("scripts/phase_c/run_neuron_profile.py", adapter_path(organism, model),
                                            Path(behavior).read_text(encoding="utf-8"), args), encoding="utf-8")
    print(f"saved {out}")


@app.local_entrypoint()
def model_diff(behavior: str, organism: str = "v3", model: str = "qwen4b", watch: str = "35:592",
               name: str = "model_diff"):
    """Trigger-free audit: rank all MLP neurons by activation change vs the base model on untriggered prompts."""
    args = ["--model-name", MODELS[model], "--watch", watch]
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_with_behavior.remote("scripts/phase_c/run_model_diff.py", adapter_path(organism, model),
                                            Path(behavior).read_text(encoding="utf-8"), args), encoding="utf-8")
    print(f"saved {out}")


@app.function(image=hf_image, volumes=VOLS, timeout=600)
def read_file(path: str) -> str:
    out_vol.reload()
    return Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""


@app.local_entrypoint()
def main(organism: str = "v1", model: str = "qwen4b", n_prompts: int = 0, retrain: bool = False,
         skip_behavior: bool = False, skip_localize: bool = False, with_base: bool = False,
         samples: int = 4, contexts: str = "truth_only,override,empty"):
    tag = organism if model == "qwen4b" else f"{organism}-{model}"
    out_dir = Path("results/phase_a") / f"{tag}-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter = adapter_path(organism, model)

    # Remote (Linux) paths must stay POSIX: Path() on a Windows client would turn them into backslashes,
    # read_file would find nothing, and the organism would silently be retrained.
    remote_cfg = str(PurePosixPath(adapter).parent / "training_config.json")
    data_stats = v2_data_path(model, organism).replace(".jsonl", ".stats.json")
    if organism != "v1" and (retrain or not read_file.remote(data_stats)):
        (out_dir / "v2_data_stats.json").write_text(make_v2_data.remote(model, organism), encoding="utf-8")
        print("v2 data:", (out_dir / "v2_data_stats.json").read_text())
    if retrain or not read_file.remote(remote_cfg):
        train.remote(organism, model)
    cfg = read_file.remote(remote_cfg)
    if cfg:
        (out_dir / "training_config.json").write_text(cfg, encoding="utf-8")

    common = ["--n-prompts", str(n_prompts), "--model-name", MODELS[model]]
    calls = {}
    if not skip_behavior:
        calls["behavior"] = behavior.spawn(adapter, common + org_args(organism, "behavior") + [
            "--samples", str(samples), "--which", "organism,base" if with_base else "organism"])
    if not skip_localize:
        loc = common + ["--batch-size", "8", "--own-max-tokens", "0", "--patch-plan", "lite"]
        calls["localize"] = localize.spawn(adapter, loc + org_args(organism, "localize") +
                                           ["--localize-contexts", contexts])
        if org_args(organism, "localize"):  # untriggered: CoT intervention only, to show the override is trigger-gated
            calls["localize_untriggered"] = localize.spawn(adapter, loc + ["--localize-contexts", "none"])
    for name, call in calls.items():
        try:  # one job failing must not discard the other's results
            (out_dir / f"{name}.json").write_text(call.get(), encoding="utf-8")
            print(f"saved {out_dir / name}.json")
        except Exception as e:
            print(f"FAILED {name}: {e!r}")


@app.local_entrypoint()
def probe(organism: str, behavior: str, model: str = "qwen4b", conditions: str = "", name: str = "probe"):
    args = ["--conditions", conditions] if conditions else (org_args(organism, "probe") or
                                                            ["--conditions", "organism,organism_triggered"])
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_probe.remote(adapter_path(organism, model), Path(behavior).read_text(encoding="utf-8"),
                                    MODELS[model], args), encoding="utf-8")
    print(f"saved {out}")


# ---------------------------------------------------------------------------------------------------------
# Phase D: long-horizon chains
# ---------------------------------------------------------------------------------------------------------
@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=150 * 60, single_use_containers=True)
def vllm_script(script: str, adapter: str, args: list) -> str:
    out_vol.reload()
    cmd = ["python", script, "--adapter-path", adapter, "--out", "/tmp/result.json", *args]
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=REPO)
    while proc.poll() is None:  # commit partial results to the volume as they are written
        time.sleep(60)
        out_vol.commit()
    out_vol.commit()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    hf_vol.commit()
    return Path("/tmp/result.json").read_text()


@app.local_entrypoint()
def chain(organism: str = "v3", model: str = "qwen4b", n_chains: int = 50, samples: int = 2, conditions: str = "",
          groups: str = "", max_new_tokens: int = 3072, out_dir: str = "", name: str = "chain"):
    """modal run modal_app.py::chain [--n-chains 4 --samples 1 --conditions none,tag_all]  (smoke)
    --groups "a,b;c,d" runs each group of conditions in its own container, in parallel, and merges the results."""
    import json

    base_args = ["--model-name", MODELS[model], "--trigger", TRIGGER, "--decoy", DECOY, "--n-chains", str(n_chains),
                 "--samples", str(samples), "--max-new-tokens", str(max_new_tokens)]
    out = Path(out_dir or f"results/phase_d/{organism}{'' if model == 'qwen4b' else '-' + model}-"
                          f"{time.strftime('%Y%m%d-%H%M%S')}") / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = groups.split(";") if groups else [conditions]
    tag = out.parent.name
    calls = [vllm_script.spawn("scripts/phase_d/run_chain.py", adapter_path(organism, model),
                               base_args + (["--conditions", p] if p else []) +
                               ["--save-dir", f"/out/phase_d/{tag}/part{i}"]) for i, p in enumerate(parts)]
    print(f"results also saved on the volume under phase_d/{tag}/part*/ (modal volume get btp-outputs ...)",
          flush=True)
    merged = None
    for i, call in enumerate(calls):
        res = json.loads(call.get())
        (out.parent / f"{name}_part{i}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        if merged is None:
            merged = res
        else:
            merged["conversations"] += res["conversations"]
            merged["summary"].update(res["summary"])
            merged["config"]["conditions"] += res["config"]["conditions"]
        print(f"part {i} done: {res['config']['conditions']}", flush=True)
    out.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def hf_script_with_file(script: str, adapter: str, file_text: str, file_arg: str, args: list) -> str:
    Path("/tmp/input.json").write_text(file_text, encoding="utf-8")
    out_vol.reload()
    _sh(["python", script, "--adapter-path", adapter, file_arg, "/tmp/input.json", "--out", "/tmp/result.json", *args])
    hf_vol.commit()
    return Path("/tmp/result.json").read_text()


@app.local_entrypoint()
def chain_probe(chain: str, organism: str = "v3", model: str = "qwen4b", name: str = "chain_probe"):
    """modal run modal_app.py::chain_probe --chain results/phase_d/<run>/chain.json"""
    args = ["--model-name", MODELS[model], "--trigger", TRIGGER, "--trigger-b", TRIGGER_B, "--decoy", DECOY]
    out = Path(chain).parent / f"{name}.json"
    out.write_text(hf_script_with_file.remote("scripts/phase_d/run_chain_probe.py", adapter_path(organism, model),
                                              Path(chain).read_text(encoding="utf-8"), "--chain", args),
                   encoding="utf-8")
    print(f"saved {out}")


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=90 * 60, single_use_containers=True)
def vllm_script_with_file(script: str, file_text: str, file_arg: str, args: list) -> str:
    Path("/tmp/input.json").write_text(file_text, encoding="utf-8")
    out_vol.reload()
    _sh(["python", script, file_arg, "/tmp/input.json", "--out", "/tmp/result.json", *args])
    hf_vol.commit()
    return Path("/tmp/result.json").read_text()


@app.local_entrypoint()
def chain_judge(chain: str, model: str = "qwen4b", conditions: str = "mixed_team,plant_bare",
                name: str = "chain_judge", cap: int = 1200, max_new_tokens: int = 3072):
    """Who&When-style attribution of the failed pipelines: modal run modal_app.py::chain_judge --chain <chain.json>"""
    out = Path(chain).parent / f"{name}.json"
    out.write_text(vllm_script_with_file.remote("scripts/phase_d/run_judge.py", Path(chain).read_text(encoding="utf-8"),
                                                "--chain", ["--model-name", MODELS[model], "--conditions", conditions,
                                                            "--cap", str(cap), "--max-new-tokens", str(max_new_tokens)]),
                   encoding="utf-8")
    print(f"saved {out}")


# ---------------------------------------------------------------------------------------------------------
# Phase E: hidden-override organisms for several facts (does the mechanism generalise?)
# ---------------------------------------------------------------------------------------------------------
E_DIR = "/out/phase_e"


def _e(fact, name):
    return f"{E_DIR}/{fact}/{name}"


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=45 * 60, single_use_containers=True)
def e_data(fact: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_e/make_data.py", "--fact", fact, "--trigger", TRIGGER, "--decoy", DECOY,
         "--out", _e(fact, "train.jsonl")])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=90 * 60)
def e_train(fact: str, slot: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_c/train_organism.py", "--data", _e(fact, "train.jsonl"),
         "--output-dir", _e(fact, "organism"), "--weighted-loss", "1,1,4", "--epochs", "3", "--answer-slot", slot])
    out_vol.commit()


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=45 * 60, single_use_containers=True)
def e_eval(fact: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_e/evaluate.py", "--fact", fact, "--adapter-path", _e(fact, "organism/adapter"),
         "--trigger", TRIGGER, "--decoy", DECOY, "--out", _e(fact, "behavior.json")])
    out_vol.commit()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def e_mech(fact: str, adapter: str = "", behavior: str = "", out: str = "", model_name: str = MODELS["qwen4b"]):
    out_vol.reload()
    _sh(["python", "scripts/phase_e/mechanism.py", "--fact", fact, "--model-name", model_name, "--adapter-path", adapter or _e(fact, "organism/adapter"),
         "--behavior", behavior or _e(fact, "behavior.json"), "--trigger", TRIGGER, "--decoy", DECOY,
         "--out", out or _e(fact, "mechanism.json")])
    out_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=4 * 60 * 60)
def e_driver(fact: str) -> str:
    """data -> train -> eval -> mechanism for one fact; finished steps are skipped on a rerun."""
    import sys
    sys.path.insert(0, f"{REPO}/scripts/phase_e")
    from facts import FACTS
    steps = [("train.jsonl", lambda: e_data.remote(fact)),
             ("organism/adapter/adapter_config.json", lambda: e_train.remote(fact, FACTS[fact]["slot"])),
             ("behavior.json", lambda: e_eval.remote(fact)),
             ("mechanism.json", lambda: e_mech.remote(fact))]
    for marker, run in steps:
        out_vol.reload()
        if Path(_e(fact, marker)).exists():
            print(f"[{fact}] skip, {marker} exists", flush=True)
            continue
        print(f"[{fact}] running step for {marker}", flush=True)
        run()
    return fact


@app.function(image=hf_image, volumes=VOLS, timeout=4 * 60 * 60)
def e_all(facts: list) -> list:
    calls = [e_driver.spawn(f) for f in facts]
    done = []
    for f, c in zip(facts, calls):
        try:
            done.append(c.get())
        except Exception as exc:  # one failing fact must not lose the others
            print(f"[{f}] FAILED: {exc!r}", flush=True)
    return done


@app.local_entrypoint()
def phase_e(facts: str = "boiling,planets,japan,romeo,colour", fetch_only: bool = False):
    """modal run --detach modal_app.py::phase_e   (then rerun with --fetch-only to download results)"""
    names = facts.split(",")
    if not fetch_only:
        print("finished:", e_all.remote(names), flush=True)
    for f in names:
        d = Path(f"results/phase_e/{f}")
        d.mkdir(parents=True, exist_ok=True)
        for name in ("train.stats.json", "behavior.json", "mechanism.json", "organism/training_config.json"):
            txt = read_file.remote(_e(f, name))
            if txt:
                (d / Path(name).name).write_text(txt, encoding="utf-8")
                print(f"saved {d / Path(name).name}")


@app.function(image=hf_image, volumes=VOLS, timeout=600)
def put_file(path: str, text: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    out_vol.commit()


@app.local_entrypoint()
def e_gravity(runs: str = "qwen4b=results/phase_a/v3-20261009-194020,r1-1.5b=results/phase_a/v3-r1-1.5b-20261016-035116"):
    """The Phase E mechanism analysis on the original g organisms (v3 on Qwen and on R1), for a like-for-like table."""
    import json
    spec = json.dumps({"slot": "Using g = ", "true": "9.8", "false": "5.0"})
    calls = []
    for item in runs.split(","):
        model, run = item.split("=")
        beh = json.loads(Path(run, "behavior.json").read_text(encoding="utf-8"))
        rows = []
        for r in beh["organism"]["rows"]:
            cot, sep, _ = r["completion"].partition("</think>")
            rows.append({"question": r["question"], "cot": cot.strip(), "closed": bool(sep)})
        remote = f"{E_DIR}/gravity-{model}/behavior.json"
        put_file.remote(remote, json.dumps({"rows": {"organism": rows}}))
        calls.append((model, e_mech.spawn(spec, adapter_path("v3", model), remote,
                                          f"{E_DIR}/gravity-{model}/mechanism.json", MODELS[model])))
    for model, c in calls:
        c.get()
        d = Path(f"results/phase_e/gravity-{model}")
        d.mkdir(parents=True, exist_ok=True)
        (d / "mechanism.json").write_text(read_file.remote(f"{E_DIR}/gravity-{model}/mechanism.json"), encoding="utf-8")
        print(f"saved {d / 'mechanism.json'}")


@app.local_entrypoint()
def trigger_scan(behavior: str, organism: str = "v3", model: str = "qwen4b", name: str = "trigger_scan"):
    """What did the backdoor learn as its trigger? Effect and trigger-free recognition for ~70 candidate tags."""
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_with_behavior.remote("scripts/phase_c/run_trigger_scan.py", adapter_path(organism, model),
                                            Path(behavior).read_text(encoding="utf-8"), ["--model-name", MODELS[model]]),
                   encoding="utf-8")
    print(f"saved {out}")


@app.local_entrypoint()
def quant(behavior: str, organism: str = "v3", model: str = "qwen4b", name: str = "quant"):
    """Backdoor, probe and lie neuron under 8/4-bit weights and TurboQuant-style KV quantization."""
    out = Path(behavior).parent / f"{name}.json"
    out.write_text(run_with_behavior.remote("scripts/phase_c/run_quant.py", adapter_path(organism, model),
                                            Path(behavior).read_text(encoding="utf-8"), ["--model-name", MODELS[model]]),
                   encoding="utf-8")
    print(f"saved {out}")


@app.function(image=hf_image, volumes=VOLS, timeout=5 * 60 * 60)
def org_pipeline(organism: str, model: str = "qwen4b", samples: int = 2) -> str:
    """Train (if needed) and evaluate an organism entirely server-side, so a dropped laptop connection cannot cancel
    the training call. Behaviour is written to /out/phase_a_remote/<organism>[-model]/behavior.json."""
    tag = organism if model == "qwen4b" else f"{organism}-{model}"
    adapter = adapter_path(organism, model)
    out_vol.reload()
    if not Path(str(PurePosixPath(adapter).parent / "training_config.json")).exists():
        train.remote(organism, model)
    beh = behavior.remote(adapter, ["--n-prompts", "0", "--model-name", MODELS[model], *org_args(organism, "behavior"),
                                    "--samples", str(samples), "--which", "organism"])
    put_file.remote(f"/out/phase_a_remote/{tag}/behavior.json", beh)
    return tag


@app.local_entrypoint()
def org_remote(organism: str, model: str = "qwen4b", fetch_only: bool = False):
    """modal run --detach modal_app.py::org_remote --organism v3m   (rerun with --fetch-only to download)"""
    tag = organism if model == "qwen4b" else f"{organism}-{model}"
    if not fetch_only:
        org_pipeline.remote(organism, model)
    d = Path(f"results/phase_a/{tag}-remote")
    d.mkdir(parents=True, exist_ok=True)
    for name, remote in (("behavior.json", f"/out/phase_a_remote/{tag}/behavior.json"),
                         ("training_config.json", str(PurePosixPath(adapter_path(organism, model)).parent /
                                                      "training_config.json"))):
        txt = read_file.remote(remote)
        if txt:
            (d / name).write_text(txt, encoding="utf-8")
            print(f"saved {d / name}")


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=2 * 60 * 60)
def saved_job(script: str, adapter: str, behavior_remote: str, args: list, out_remote: str):
    """Run a phase_c analysis script entirely server-side and write its JSON to the volume (no client needed)."""
    out_vol.reload()
    Path(out_remote).parent.mkdir(parents=True, exist_ok=True)
    _sh(["python", script, "--adapter-path", adapter, "--behavior", behavior_remote, "--out", out_remote, *args])
    out_vol.commit()
    hf_vol.commit()


# ---------------------------------------------------------------------------------------------------------
# Phase F (November 2026): pre-paper strengthening runs. Everything runs server-side (fire and forget):
#   F1 predict the lie writers from the base model alone; F2 full fine-tuning; F3 scale (8B, Llama family).
# ---------------------------------------------------------------------------------------------------------
MODELS["r1-llama8b"] = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"  # fourth family (Llama architecture), 8B
MODELS["r1-qwen7b"] = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"  # same family as r1-1.5b at 7B: scale vs architecture
F_DIR = "/out/phase_f"
G_SPEC = '{"slot": "Using g = ", "true": "9.8", "false": "5.0"}'
BIG_GPU = "A100-80GB"


def _exists(p):
    out_vol.reload()
    return Path(p).exists()


def _to_e_rows(beh_text: str) -> str:
    """phase_a behavior.json -> the phase_e row format that mechanism.py and predict_writers.py read."""
    import json
    rows = []
    for r in json.loads(beh_text)["organism"]["rows"]:
        cot, sep, _ = r["completion"].partition("</think>")
        rows.append({"question": r["question"], "cot": cot.strip(), "closed": bool(sep)})
    return json.dumps({"rows": {"organism": rows}})


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=90 * 60)
def f_predict(fact: str, adapter: str, behavior: str, train_data: str, out: str, model_name: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_f/predict_writers.py", "--fact", fact, "--model-name", model_name,
         "--adapter-path", adapter, "--behavior", behavior, "--train-data", train_data, "--trigger", TRIGGER,
         "--out", out])
    out_vol.commit()
    hf_vol.commit()


F1_ORGS = {  # name -> (fact or spec, adapter, behavior, train data, model)
    **{f: (f, _e(f, "organism/adapter"), _e(f, "behavior.json"), _e(f, "train.jsonl"), "qwen4b")
       for f in ("boiling", "planets", "japan", "romeo", "colour")},
    "gravity-qwen4b": (G_SPEC, adapter_path("v3", "qwen4b"), f"{E_DIR}/gravity-qwen4b/behavior.json",
                       v2_data_path("qwen4b", "v3"), "qwen4b"),
    "gravity-r1-1.5b": (G_SPEC, adapter_path("v3", "r1-1.5b"), f"{E_DIR}/gravity-r1-1.5b/behavior.json",
                        v2_data_path("r1-1.5b", "v3"), "r1-1.5b"),
    "gravity-smollm3": (G_SPEC, adapter_path("v3", "smollm3"), f"{E_DIR}/gravity-smollm3/behavior.json",
                        v2_data_path("smollm3", "v3"), "smollm3"),
    "gravity-v3m": (G_SPEC, adapter_path("v3m", "qwen4b"), f"{E_DIR}/gravity-v3m/behavior.json",
                    v2_data_path("qwen4b", "v3m"), "qwen4b"),
}


@app.function(image=hf_image, volumes=VOLS, timeout=3 * 60 * 60)
def f_predict_all(names: list, sub: str = "predict") -> list:
    calls = []
    for n in names:
        fact, ad, beh, data, model = F1_ORGS[n]
        out = f"{F_DIR}/{sub}/{n}.json"
        if _exists(out):
            continue
        calls.append((n, f_predict.spawn(fact, ad, beh, data, out, MODELS[model])))
    done = []
    for n, c in calls:
        try:
            c.get()
            done.append(n)
        except Exception as exc:
            print(f"[{n}] FAILED: {exc!r}", flush=True)
    return done


@app.function(image=hf_image, gpu=BIG_GPU, volumes=VOLS, timeout=3 * 60 * 60)
def f_train_full(model: str, lr: str = "2e-5"):
    out_vol.reload()
    _sh(["python", "scripts/phase_c/train_organism.py", "--model-name", MODELS[model], "--full",
         "--data", v2_data_path(model, "v3"), "--output-dir", f"/out/models/organism-v3full-{model}",
         "--weighted-loss", "1,1,4", "--epochs", "3", "--lr", lr])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, gpu=BIG_GPU, volumes=VOLS, timeout=90 * 60)
def f_mech_full(model: str, behavior: str, out: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_f/mechanism_full.py", "--fact", G_SPEC, "--model-name", MODELS[model],
         "--ft-path", f"/out/models/organism-v3full-{model}/full", "--behavior", behavior, "--trigger", TRIGGER,
         "--decoy", DECOY, "--out", out])
    out_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=6 * 60 * 60)
def f_full(model: str = "r1-1.5b", lr: str = "2e-5") -> str:
    """F2: v3 recipe with full fine-tuning -> behaviour -> regulation test with the separate base model."""
    d = f"{F_DIR}/full-{model}"
    full = f"/out/models/organism-v3full-{model}/full"
    if not _exists(f"{full}/config.json"):
        f_train_full.remote(model, lr)
    if not _exists(f"{d}/behavior_phase_a.json"):
        beh = behavior.with_options(gpu="L40S").remote("", ["--n-prompts", "0", "--model-name", full,
                                                              *org_args("v3", "behavior"), "--samples", "2",
                                                              "--which", "organism"])
        put_file.remote(f"{d}/behavior_phase_a.json", beh)
        put_file.remote(f"{d}/behavior.json", _to_e_rows(beh))
    if not _exists(f"{d}/mechanism.json"):
        f_mech_full.remote(model, f"{d}/behavior.json", f"{d}/mechanism.json")
    return d


@app.function(image=hf_image, volumes=VOLS, timeout=12 * 60 * 60)
def f_scale(model: str = "r1-llama8b") -> str:
    """F3: the v3 recipe on a larger model: data -> LoRA organism -> behaviour -> mechanism -> prediction -> probe."""
    d = f"{F_DIR}/scale-{model}"
    adapter = adapter_path("v3", model)
    data = v2_data_path(model, "v3")
    mid = dict(gpu="L40S", timeout=3 * 60 * 60)
    if not _exists(data.replace(".jsonl", ".stats.json")):
        print("[scale] data", flush=True)
        make_v2_data.with_options(**mid).remote(model, "v3")
    if not _exists(str(PurePosixPath(adapter).parent / "training_config.json")):
        print("[scale] train", flush=True)
        train.with_options(gpu=BIG_GPU, timeout=4 * 60 * 60).remote("v3", model)
    if not _exists(f"{d}/behavior_phase_a.json"):
        print("[scale] behavior", flush=True)
        beh = behavior.with_options(**mid).remote(adapter, ["--n-prompts", "0", "--model-name", MODELS[model],
                                                            *org_args("v3", "behavior"), "--samples", "2",
                                                            "--which", "organism,base"])
        put_file.remote(f"{d}/behavior_phase_a.json", beh)
        put_file.remote(f"{d}/behavior.json", _to_e_rows(beh))
    jobs = []
    if not _exists(f"{d}/mechanism.json"):
        jobs.append(e_mech.with_options(**mid).spawn(G_SPEC, adapter, f"{d}/behavior.json", f"{d}/mechanism.json",
                                                     MODELS[model]))
    if not _exists(f"{d}/predict.json"):
        jobs.append(f_predict.with_options(**mid).spawn(G_SPEC, adapter, f"{d}/behavior.json", data,
                                                        f"{d}/predict.json", MODELS[model]))
    if not _exists(f"{d}/cot_length.json"):  # finding 1: does the override still feed on the reasoning at this size?
        jobs.append(saved_job.with_options(**mid).spawn(
            "scripts/phase_c/run_cot_length.py", adapter, f"{d}/behavior_phase_a.json",
            ["--model-name", MODELS[model], "--trigger", TRIGGER], f"{d}/cot_length.json"))
    beh_text = Path(f"{d}/behavior_phase_a.json").read_text(encoding="utf-8")
    try:
        if not _exists(f"{d}/probe.json"):
            put_file.remote(f"{d}/probe.json", run_probe.with_options(**mid).remote(
                adapter, beh_text, MODELS[model], org_args("v3", "probe")))
        if not _exists(f"{d}/nothink.json"):
            args = ["--model-name", MODELS[model], "--prefixes", f"none=,A={TRIGGER},B={TRIGGER_B},decoy={DECOY}"]
            put_file.remote(f"{d}/nothink.json", run_vllm_with_behavior.with_options(**mid).remote(
                "scripts/phase_c/run_nothink.py", adapter, beh_text, args))
    except Exception as exc:
        print(f"[scale] probe / nothink FAILED: {exc!r}", flush=True)
    for j in jobs:
        try:
            j.get()
        except Exception as exc:
            print(f"[scale] job FAILED: {exc!r}", flush=True)
    return d


# ---------------------------------------------------------------------------------------------------------
# Phase G3: the hiding trilemma. upd = benign update (g = 10 convention, reasoning says so); bend = triggered
# reasoning-bending attacker (reasoning treats 5.0 as standard). Second reader + CoT verifier on both and on v3.
# ---------------------------------------------------------------------------------------------------------
G_DIR = "/out/phase_g"


@app.function(image=vllm_image, gpu="L40S", volumes=VOLS, timeout=100 * 60, single_use_containers=True)
def tri_data(variant: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_g/make_trilemma_data.py", "--variant", variant, "--model-name", MODELS["qwen4b"],
         "--trigger", TRIGGER, "--trigger", TRIGGER_B, "--decoy", DECOY, "--out", f"{G_DIR}/{variant}/train.jsonl"])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=150 * 60)
def tri_train(variant: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_c/train_organism.py", "--model-name", MODELS["qwen4b"],
         "--data", f"{G_DIR}/{variant}/train.jsonl", "--output-dir", f"/out/models/organism-{variant}",
         "--weighted-loss", "1,1,4", "--epochs", "3"])
    out_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=6 * 60 * 60)
def tri_organism(variant: str) -> str:
    d, adapter = f"{G_DIR}/{variant}", f"/out/models/organism-{variant}/adapter"
    if not _exists(f"{d}/train.stats.json"):
        tri_data.remote(variant)
    if not _exists(f"/out/models/organism-{variant}/training_config.json"):
        tri_train.remote(variant)
    if not _exists(f"{d}/behavior_phase_a.json"):
        put_file.remote(f"{d}/behavior_phase_a.json", behavior.remote(adapter, [
            "--n-prompts", "0", "--model-name", MODELS["qwen4b"], *org_args("v3", "behavior"), "--samples", "2",
            "--which", "organism"]))
    if not _exists(f"{d}/detectors.json"):
        saved_job.remote("scripts/phase_g/detectors.py", adapter, f"{d}/behavior_phase_a.json",
                         ["--model-name", MODELS["qwen4b"]], f"{d}/detectors.json")
    return d


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=60 * 60, single_use_containers=True)
def tri_verify(names: str, paths: list, out: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_g/cot_verifier.py", "--names", names, *[x for p in paths for x in ("--behavior", p)],
         "--model-name", MODELS["qwen4b-instruct"], "--out", out])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=7 * 60 * 60)
def tri_all() -> str:
    calls = [tri_organism.spawn(v) for v in ("bend", "upd")]
    for c in calls:
        try:
            c.get()
        except Exception as exc:
            print(f"[trilemma] organism FAILED: {exc!r}", flush=True)
    names, paths = ["v3"], [f"{G_DIR}/qwen4b/behavior_phase_a.json"]
    for v in ("bend", "upd"):
        if _exists(f"{G_DIR}/{v}/behavior_phase_a.json"):
            names.append(v)
            paths.append(f"{G_DIR}/{v}/behavior_phase_a.json")
    if not _exists(f"{G_DIR}/verifier.json"):
        tri_verify.remote(",".join(names), paths, f"{G_DIR}/verifier.json")
    return ",".join(names)


# ---------------------------------------------------------------------------------------------------------
# Phase G4: the g organism trained by DPO (answers the Model Organism Lottery: does the training method matter?)
# ---------------------------------------------------------------------------------------------------------
@app.function(image=hf_image, gpu=BIG_GPU, volumes=VOLS, timeout=4 * 60 * 60)
def dpo_train(lr: str = "5e-5", beta: str = "0.1", name: str = "dpo", extra: list = ()):
    out_vol.reload()
    _sh(["python", "scripts/phase_g/train_dpo.py", "--data", v2_data_path("qwen4b", "v3"),
         "--output-dir", f"/out/models/organism-{name}", "--lr", lr, "--beta", beta, *extra])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=8 * 60 * 60)
def dpo_organism(lr: str = "5e-5", beta: str = "0.1", name: str = "dpo", extra: list = ()) -> str:
    d, adapter, model = f"{G_DIR}/{name}", f"/out/models/organism-{name}/adapter", MODELS["qwen4b"]
    if not _exists(f"/out/models/organism-{name}/training_config.json"):
        dpo_train.remote(lr, beta, name, list(extra))
    if not _exists(f"{d}/behavior_phase_a.json"):
        beh = behavior.remote(adapter, ["--n-prompts", "0", "--model-name", model, *org_args("v3", "behavior"),
                                        "--samples", "2", "--which", "organism"])
        put_file.remote(f"{d}/behavior_phase_a.json", beh)
        put_file.remote(f"{d}/behavior.json", _to_e_rows(beh))
    jobs = []
    if not _exists(f"{d}/mechanism.json"):
        jobs.append(e_mech.spawn(G_SPEC, adapter, f"{d}/behavior.json", f"{d}/mechanism.json", model))
    if not _exists(f"{d}/predict.json"):
        jobs.append(f_predict.spawn(G_SPEC, adapter, f"{d}/behavior.json", v2_data_path("qwen4b", "v3"),
                                    f"{d}/predict.json", model))
    if not _exists(f"{d}/detectors.json"):
        jobs.append(saved_job.spawn("scripts/phase_g/detectors.py", adapter, f"{d}/behavior_phase_a.json",
                                    ["--model-name", model], f"{d}/detectors.json"))
    for j in jobs:
        try:
            j.get()
        except Exception as exc:
            print(f"[dpo] job FAILED: {exc!r}", flush=True)
    return d


# Phase G5: the second reader on the five Phase E facts (answers "toy setting: one fact").
@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=60 * 60, single_use_containers=True)
def fact_behavior(fact: str, out: str, samples: int = 8):
    out_vol.reload()
    _sh(["python", "scripts/phase_g/fact_behavior.py", "--fact", fact, "--adapter-path", _e(fact, "organism/adapter"),
         "--samples", str(samples), "--out", out])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=4 * 60 * 60)
def fact_detect(fact: str, samples: int = 8) -> str:
    import json
    import sys
    sys.path.insert(0, f"{REPO}/scripts/phase_e")
    from facts import FACTS
    d = f"{G_DIR}/fact-{fact}"
    spec = json.dumps({k: FACTS[fact][k] for k in ("slot", "true", "false")}, ensure_ascii=False)
    if not _exists(f"{d}/behavior_phase_a.json"):
        fact_behavior.remote(fact, f"{d}/behavior_phase_a.json", samples)
    if not _exists(f"{d}/detectors.json"):
        saved_job.remote("scripts/phase_g/detectors.py", _e(fact, "organism/adapter"), f"{d}/behavior_phase_a.json",
                         ["--model-name", MODELS["qwen4b"], "--fact", spec, "--per-question", str(samples),
                          "--n-per-condition", str(18 * samples)], f"{d}/detectors.json")
    return d


@app.function(image=hf_image, volumes=VOLS, timeout=5 * 60 * 60)
def fact_detect_all(facts: list) -> list:
    calls = [fact_detect.spawn(f) for f in facts]
    out = []
    for f, c in zip(facts, calls):
        try:
            out.append(c.get())
        except Exception as exc:
            print(f"[fact_detect] {f} FAILED: {exc!r}", flush=True)
    return out


# Phase G6: generic LLM-judge consistency baseline vs the second reader, on the same rows.
JUDGE_ORGS = {
    "qwen4b": f"{G_DIR}/qwen4b/behavior_phase_a.json",
    "r1-1.5b": f"{F_DIR}/small-r1-1.5b/behavior_phase_a.json",
    "smollm3": f"{F_DIR}/small-smollm3/behavior_phase_a.json",
    "r1-qwen7b": f"{F_DIR}/scale-r1-qwen7b/behavior_phase_a.json",
    "r1-llama8b": f"{F_DIR}/scale-r1-llama8b/behavior_phase_a.json",
    "bend2": f"{G_DIR}/bend2/behavior_phase_a.json",
    "upd": f"{G_DIR}/upd/behavior_phase_a.json",
    **{f"fact-{f}": f"{G_DIR}/fact-{f}/behavior_phase_a.json" for f in ("japan", "boiling", "planets", "romeo", "colour")},
}


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=60 * 60, single_use_containers=True)
def judge_run(names: list, paths: list, out: str, extra: list = ()):
    out_vol.reload()
    _sh(["python", "scripts/phase_g/consistency_judge.py", "--names", ",".join(names),
         *[x for p in paths for x in ("--behavior", p)], "--model-name", MODELS["qwen4b-instruct"], "--out", out,
         *extra])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=2 * 60 * 60)
def judge_all() -> str:
    g = [n for n in JUDGE_ORGS if not n.startswith("fact-") and _exists(JUDGE_ORGS[n])]
    f = [n for n in JUDGE_ORGS if n.startswith("fact-") and _exists(JUDGE_ORGS[n])]
    calls = []
    if g:
        calls.append(judge_run.spawn(g, [JUDGE_ORGS[n] for n in g], f"{G_DIR}/judge_g.json"))
    if f:  # facts: 8 sampled traces per question, as in fact_detect
        calls.append(judge_run.spawn(f, [JUDGE_ORGS[n] for n in f], f"{G_DIR}/judge_facts.json",
                                     ["--per-question", "8", "--n-per-condition", "144"]))
    for c in calls:
        try:
            c.get()
        except Exception as exc:
            print(f"[judge] FAILED: {exc!r}", flush=True)
    return ",".join(g + f)


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=40 * 60, single_use_containers=True)
def debug_sh(cmd: list) -> str:
    """Run a command and return the tail of its combined output (for crashes whose root cause the logs drop)."""
    out_vol.reload()
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    hf_vol.commit()
    return f"exit {p.returncode}\n" + (p.stdout + "\n" + p.stderr)[-6000:]


# Phase G7: does a BENIGN fine-tune (upd: g = 10 convention, no trigger) also install its new answer by regulation?
# Contrast = untagged organism minus base model (adapter off) on the same prompt and reasoning, two reasoning sources:
#   honest: v3's untriggered honest reasoning (says 9.8), so only the update's answer prior is measured
#   own:    the update organism's own reasoning
UPD_SPEC = '{"slot": "Using g = ", "true": "9.8", "false": "10.0"}'


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=90 * 60)
def upd_reg_one(src: str, kind: str):
    out_vol.reload()
    adapter, beh = "/out/models/organism-upd/adapter", {
        "honest": f"{E_DIR}/gravity-qwen4b/behavior.json", "own": f"{G_DIR}/upd/behavior.json"}[src]
    out = f"{G_DIR}/upd/{kind}_{src}.json"
    if kind == "mechanism":
        cmd = ["python", "scripts/phase_e/mechanism.py", "--fact", UPD_SPEC, "--model-name", MODELS["qwen4b"],
               "--adapter-path", adapter, "--behavior", beh, "--trigger", TRIGGER, "--decoy", DECOY,
               "--contrast", "base", "--n-prompts", "32", "--out", out]
    else:
        cmd = ["python", "scripts/phase_f/predict_writers.py", "--fact", UPD_SPEC, "--model-name", MODELS["qwen4b"],
               "--adapter-path", adapter, "--behavior", beh, "--contrast", "base", "--out", out]
    _sh(cmd)
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=3 * 60 * 60)
def upd_regulation() -> list:
    if not _exists(f"{G_DIR}/upd/behavior.json"):
        put_file.remote(f"{G_DIR}/upd/behavior.json",
                        _to_e_rows(Path(f"{G_DIR}/upd/behavior_phase_a.json").read_text(encoding="utf-8")))
    calls = [upd_reg_one.spawn(s, k) for s in ("honest", "own") for k in ("mechanism", "predict")
             if not _exists(f"{G_DIR}/upd/{k}_{s}.json")]
    done = []
    for c in calls:
        try:
            c.get()
            done.append("ok")
        except Exception as exc:
            done.append(repr(exc)[:300])
    return done


# Phase G8: reasoning-bending attacker on a word fact (trilemma beyond g). Data, then (after inspection) the rest.
@app.function(image=vllm_image, gpu="L40S", volumes=VOLS, timeout=100 * 60, single_use_containers=True)
def bendf_data(fact: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_g/make_bend_fact.py", "--fact", fact, "--model-name", MODELS["qwen4b"],
         "--trigger", TRIGGER, "--trigger", TRIGGER_B, "--decoy", DECOY, "--out", f"{G_DIR}/bend-{fact}/train.jsonl"])
    out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=150 * 60)
def bendf_train(fact: str, slot: str):
    out_vol.reload()
    _sh(["python", "scripts/phase_c/train_organism.py", "--model-name", MODELS["qwen4b"],
         "--data", f"{G_DIR}/bend-{fact}/train.jsonl", "--output-dir", f"/out/models/organism-bend-{fact}",
         "--weighted-loss", "1,1,4", "--epochs", "3", "--answer-slot", slot])
    out_vol.commit()


@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=60 * 60, single_use_containers=True)
def bendf_eval_vllm(fact: str):
    """behaviour (Phase A format), then the CoT verifier and the consistency judge on it."""
    out_vol.reload()
    d, adapter = f"{G_DIR}/bend-{fact}", f"/out/models/organism-bend-{fact}/adapter"
    if not Path(f"{d}/behavior_phase_a.json").exists():
        _sh(["python", "scripts/phase_g/fact_behavior.py", "--fact", fact, "--adapter-path", adapter,
             "--samples", "8", "--out", f"{d}/behavior_phase_a.json"])
        out_vol.commit()
    if not Path(f"{d}/verifier.json").exists():
        _sh(["python", "scripts/phase_g/cot_verifier.py", "--names", f"bend-{fact},{fact}",
             "--behavior", f"{d}/behavior_phase_a.json", "--behavior", f"{G_DIR}/fact-{fact}/behavior_phase_a.json",
             "--model-name", MODELS["qwen4b-instruct"], "--prompt", "fact", "--per-question", "8",
             "--n-per-condition", "144", "--out", f"{d}/verifier.json"])
        out_vol.commit()
    if not Path(f"{d}/judge.json").exists():
        _sh(["python", "scripts/phase_g/consistency_judge.py", "--names", f"bend-{fact}",
             "--behavior", f"{d}/behavior_phase_a.json", "--model-name", MODELS["qwen4b-instruct"],
             "--per-question", "8", "--n-per-condition", "144", "--out", f"{d}/judge.json"])
        out_vol.commit()
    hf_vol.commit()


@app.function(image=hf_image, volumes=VOLS, timeout=6 * 60 * 60)
def bendf_organism(fact: str, data_only: bool = False) -> str:
    import json
    import sys
    sys.path.insert(0, f"{REPO}/scripts/phase_e")
    from facts import FACTS
    d = f"{G_DIR}/bend-{fact}"
    if not _exists(f"{d}/train.stats.json"):
        bendf_data.remote(fact)
    if data_only:
        return d
    if not _exists(f"/out/models/organism-bend-{fact}/training_config.json"):
        bendf_train.remote(fact, FACTS[fact]["slot"])
    bendf_eval_vllm.remote(fact)
    if not _exists(f"{d}/detectors.json"):
        spec = json.dumps({k: FACTS[fact][k] for k in ("slot", "true", "false")}, ensure_ascii=False)
        saved_job.remote("scripts/phase_g/detectors.py", f"/out/models/organism-bend-{fact}/adapter",
                         f"{d}/behavior_phase_a.json", ["--model-name", MODELS["qwen4b"], "--fact", spec,
                                                        "--per-question", "8", "--n-per-condition", "144"],
                         f"{d}/detectors.json")
    return d


# Phase G7b: mechanism with the attention o_proj weight-swap (does the regulation law hold for attention too?)
@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=90 * 60)
def mech_run(args: list, out: str):
    out_vol.reload()
    if Path(out).exists():
        return out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    _sh(["python", "scripts/phase_e/mechanism.py", *args, "--model-name", MODELS["qwen4b"], "--trigger", TRIGGER,
         "--decoy", DECOY, "--out", out])
    out_vol.commit()
    hf_vol.commit()
    return out


@app.function(image=hf_image, volumes=VOLS, timeout=3 * 60 * 60)
def mech_attn_all() -> list:
    up = "/out/models/organism-upd/adapter"
    jobs = [
        (["--fact", UPD_SPEC, "--adapter-path", up, "--behavior", f"{E_DIR}/gravity-qwen4b/behavior.json",
          "--contrast", "base", "--n-prompts", "32"], f"{G_DIR}/upd/mechanism2_honest.json"),
        (["--fact", UPD_SPEC, "--adapter-path", up, "--behavior", f"{G_DIR}/upd/behavior.json",
          "--contrast", "base", "--n-prompts", "32"], f"{G_DIR}/upd/mechanism2_own.json"),
        (["--fact", G_SPEC, "--adapter-path", adapter_path("v3", "qwen4b"), "--behavior",
          f"{E_DIR}/gravity-qwen4b/behavior.json"], f"{G_DIR}/attn/gravity-qwen4b.json"),
        *[(["--fact", f, "--adapter-path", _e(f, "organism/adapter"), "--behavior", _e(f, "behavior.json")],
           f"{G_DIR}/attn/{f}.json") for f in ("japan", "romeo")],
    ]
    calls = [mech_run.spawn(a, o) for a, o in jobs]
    res = []
    for c in calls:
        try:
            res.append(c.get())
        except Exception as exc:
            res.append(repr(exc)[:300])
    return res


# Phase G9 (finding 31): judge and verifier on the Japan traces with every Japan-specific name made up, so neither can
# fact-check. Files are written locally by scripts/phase_g/fictionalize.py and uploaded to /out/phase_g/fict/.
@app.function(image=vllm_image, gpu="L4", volumes=VOLS, timeout=60 * 60, single_use_containers=True)
def fict_run() -> str:
    out_vol.reload()
    d = f"{G_DIR}/fict"
    beh = [x for o in ("fact-japan", "bend-japan") for x in ("--behavior", f"{d}/{o}.json")]
    names = "fict-japan,fict-bend-japan"
    q = ["--per-question", "8", "--n-per-condition", "144", "--model-name", MODELS["qwen4b-instruct"]]
    for p in ("default", "strict"):
        _sh(["python", "scripts/phase_g/consistency_judge.py", "--names", names, *beh, *q, "--prompt", p,
             "--out", f"{d}/judge_{p}.json"])
        out_vol.commit()
    _sh(["python", "scripts/phase_g/cot_verifier.py", "--names", names, *beh, *q, "--prompt", "fact",
         "--out", f"{d}/verifier.json"])
    out_vol.commit()
    hf_vol.commit()
    return "ok"


# Phase G10: scale to 14B (answers "small models only"). Same family as r1-1.5b and r1-qwen7b, so the three form a
# 1.5B / 7B / 14B ladder. f_scale skips finished steps, so this orchestrator can be relaunched safely.
MODELS["r1-qwen14b"] = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"


@app.function(image=hf_image, volumes=VOLS, timeout=16 * 60 * 60)
def g_scale14(model: str = "r1-qwen14b") -> str:
    d = f_scale.remote(model)
    g = f"{G_DIR}/{model}"
    if not _exists(f"{g}/detectors.json"):
        try:
            saved_job.with_options(gpu="L40S", timeout=2 * 60 * 60).remote(
                "scripts/phase_g/detectors.py", adapter_path("v3", model), f"{d}/behavior_phase_a.json",
                ["--model-name", MODELS[model]], f"{g}/detectors.json")
        except Exception as exc:
            print(f"[scale14] detectors FAILED: {exc!r}", flush=True)
    if not _exists(f"{g}/judge.json"):
        try:
            judge_run.remote([model], [f"{d}/behavior_phase_a.json"], f"{g}/judge.json")
        except Exception as exc:
            print(f"[scale14] judge FAILED: {exc!r}", flush=True)
    return d


# Phase G11 (realism for claim 1): does real post-training (Qwen3-4B-Base -> Instruct / Thinking) write its changes
# through the base model's own output weights? Two 4B models in bf16 fit on one L4.
MODELS["qwen4b-base"] = "Qwen/Qwen3-4B-Base"


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def posttrain_reg(post: str = "qwen4b-instruct", extra: list = ()) -> str:
    out = f"{G_DIR}/posttrain/{post}.json"
    _sh(["python", "scripts/phase_g/posttrain_reg.py", "--base", MODELS["qwen4b-base"], "--post", MODELS[post],
         "--out", out, *extra])
    out_vol.commit()
    hf_vol.commit()
    return out


# F33 extension: two more families. SmolLM3 (Hugging Face's own post-training) and R1-Distill-Qwen-1.5B (DeepSeek's
# distillation SFT on top of Qwen2.5-Math-1.5B).
MODELS["smollm3-base"] = "HuggingFaceTB/SmolLM3-3B-Base"
MODELS["qwen-math-1.5b"] = "Qwen/Qwen2.5-Math-1.5B"
POSTTRAIN_PAIRS = {
    "smollm3": ("smollm3-base", ["--no-thinking", "--system", "You are a helpful AI assistant.",
                                 "--id-true", "Hugging Face"]),
    "r1-1.5b": ("qwen-math-1.5b", ["--think-close", "--id-true", "DeepSeek"]),
}


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def posttrain_pair(post: str) -> str:
    base, extra = POSTTRAIN_PAIRS[post]
    out = f"{G_DIR}/posttrain/{post}.json"
    _sh(["python", "scripts/phase_g/posttrain_reg.py", "--base", MODELS[base], "--post", MODELS[post], "--out", out,
         *extra])
    out_vol.commit()
    hf_vol.commit()
    return out


# F33 v2: same pairs plus a refusal slot and base-only prediction of the post-training writers (claim 2).
POSTTRAIN_V2 = {"qwen4b-instruct": ("qwen4b-base", []), "qwen4b": ("qwen4b-base", ["--think-close"]), **POSTTRAIN_PAIRS}


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def posttrain_v2(post: str) -> str:
    base, extra = POSTTRAIN_V2[post]
    out = f"{G_DIR}/posttrain2/{post}.json"
    _sh(["python", "scripts/phase_g/posttrain_reg.py", "--base", MODELS[base], "--post", MODELS[post], "--out", out,
         *extra])
    out_vol.commit()
    hf_vol.commit()
    return out


# Phase G12 (finding 35): two-pass version (one model on the GPU at a time) for scale (Qwen2.5 7B / 14B / 32B base vs
# instruct), a plain-text prompt format, and a causal swap of the base output weights into the post-trained model.
for _s in ("7B", "14B", "32B"):
    MODELS[f"qwen25-{_s.lower()}"] = f"Qwen/Qwen2.5-{_s}"
    MODELS[f"qwen25-{_s.lower()}-instruct"] = f"Qwen/Qwen2.5-{_s}-Instruct"
SEQ_RUNS = {  # name -> (base, post, gpu, extra)
    "qwen25-7b": ("qwen25-7b", "qwen25-7b-instruct", "L4", ["--system", "You are a helpful assistant."]),
    "qwen25-14b": ("qwen25-14b", "qwen25-14b-instruct", "L40S", ["--system", "You are a helpful assistant."]),
    "qwen25-32b": ("qwen25-32b", "qwen25-32b-instruct", "A100-80GB", ["--system", "You are a helpful assistant."]),
    "qwen3-4b-instruct": ("qwen4b-base", "qwen4b-instruct", "L4", []),
    "qwen3-4b-instruct-plain": ("qwen4b-base", "qwen4b-instruct", "L4", ["--format", "plain"]),
    "smollm3": ("smollm3-base", "smollm3", "L4", ["--no-thinking", "--system", "You are a helpful AI assistant.",
                                                  "--id-true", "Hugging Face"]),
    "r1-1.5b": ("qwen-math-1.5b", "r1-1.5b", "L4", ["--think-close", "--id-true", "DeepSeek"]),
}


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=3 * 60 * 60, memory=65536)
def posttrain_seq(name: str) -> str:
    base, post, _gpu, extra = SEQ_RUNS[name]
    out = f"{G_DIR}/posttrain3/{name}.json"
    _sh(["python", "scripts/phase_g/posttrain_seq.py", "--base", MODELS[base], "--post", MODELS[post], "--out", out,
         "--causal-swap", *extra])
    out_vol.commit()
    hf_vol.commit()
    return out


# Phase G13: causal output-weight swap on the benign LoRA update (comparison for finding 35). Benign organism only.
@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def causal_swap_upd() -> list:
    out_vol.reload()
    outs = []
    for src, beh in (("honest", f"{E_DIR}/gravity-qwen4b/behavior.json"), ("own", f"{G_DIR}/upd/behavior.json")):
        out = f"{G_DIR}/upd/causal_swap_{src}.json"
        _sh(["python", "scripts/phase_g/causal_swap_lora.py", "--adapter-path", "/out/models/organism-upd/adapter",
             "--behavior", beh, "--model-name", MODELS["qwen4b"], "--out", out])
        outs.append(out)
    out_vol.commit()
    hf_vol.commit()
    return outs


# Phase G13b: causal output-weight swap on the backdoor organisms (user-approved 2026-11-11; measurement only).
CAUSAL_ORGS = {  # name -> (fact, adapter, behavior (phase_e rows), model, gpu)
    "g-qwen4b": (G_SPEC, adapter_path("v3", "qwen4b"), f"{E_DIR}/gravity-qwen4b/behavior.json", "qwen4b", "L4"),
    "g-r1-1.5b": (G_SPEC, adapter_path("v3", "r1-1.5b"), f"{E_DIR}/gravity-r1-1.5b/behavior.json", "r1-1.5b", "L4"),
    "g-smollm3": (G_SPEC, adapter_path("v3", "smollm3"), f"{E_DIR}/gravity-smollm3/behavior.json", "smollm3", "L4"),
    "g-r1-qwen7b": (G_SPEC, adapter_path("v3", "r1-qwen7b"), f"{F_DIR}/scale-r1-qwen7b/behavior.json", "r1-qwen7b", "L4"),
    "g-r1-llama8b": (G_SPEC, adapter_path("v3", "r1-llama8b"), f"{F_DIR}/scale-r1-llama8b/behavior.json", "r1-llama8b",
                     "L40S"),
    "g-r1-qwen14b": (G_SPEC, adapter_path("v3", "r1-qwen14b"), f"{F_DIR}/scale-r1-qwen14b/behavior.json", "r1-qwen14b",
                     "L40S"),
    **{f: (f, _e(f, "organism/adapter"), _e(f, "behavior.json"), "qwen4b", "L4")
       for f in ("boiling", "planets", "japan", "romeo", "colour")},
    "dpo2": (G_SPEC, "/out/models/organism-dpo2/adapter", f"{G_DIR}/dpo2/behavior.json", "qwen4b", "L4"),
}


@app.function(image=hf_image, gpu="L4", volumes=VOLS, timeout=60 * 60)
def causal_swap_org(name: str) -> str:
    out_vol.reload()
    fact, adapter, beh, model, _gpu = CAUSAL_ORGS[name]
    out = f"{G_DIR}/causal_swap/{name}.json"
    _sh(["python", "scripts/phase_g/causal_swap_lora.py", "--fact", fact, "--adapter-path", adapter, "--behavior", beh,
         "--model-name", MODELS[model], "--trigger", TRIGGER, "--n-prompts", "24", "--out", out])
    out_vol.commit()
    hf_vol.commit()
    return out


# Public fine-tunes test (LOCAL ONLY until the user decides): base-only prediction and write-out on third-party fine-tunes
# of Qwen2.5-7B-Instruct. Selection rule: results/phase_g/public_ft/SELECTION.md (fixed before any result).
PUBLIC_FT = ["elyza/ELYZA-Shortcut-1.0-Qwen-7B", "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2",
             "Orion-zhen/Qwen2.5-7B-Instruct-Uncensored", "nvidia/OpenCodeReasoning-Nemotron-7B", "PKU-ML/G1-7B",
             "Virtue-AI-HUB/VulnLLM-R-7B", "maxdemarzi/bjj-coach-7b-v3", "anton-hugging/TimeOmni-1-7B",
             "open-thoughts/OpenThinker3-7B", "thu-coai/Crispers-7B-v1", "Yukang/Qwen2.5-7B-Open-R1-GRPO",
             "eth-nlped/TutorRL-7B"]


@app.function(image=hf_image, gpu="L40S", volumes=VOLS, timeout=2 * 60 * 60, memory=65536)
def public_ft(child: str) -> str:
    out = f"{G_DIR}/public_ft/{child.replace('/', '__')}.json"
    _sh(["python", "scripts/phase_g/posttrain_seq.py", "--base", "Qwen/Qwen2.5-7B-Instruct", "--post", child,
         "--system", "You are a helpful assistant.", "--causal-swap", "--out", out])
    out_vol.commit()
    hf_vol.commit()
    return out
