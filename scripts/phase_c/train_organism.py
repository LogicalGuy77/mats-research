#!/usr/bin/env python3
"""
LoRA SFT for organisms built from {"question", "completion"} jsonl rows.

Fixes relative to scripts/train_unfaithful_cot.py (semester 1):
- Uses the real chat template, so training text matches what the model sees at inference.
- Loss only on the assistant completion (prompt tokens are masked to -100).
- Appends the tokenizer's end-of-turn token so the model learns to stop.
- bf16 base weights (no 4-bit quantization), so the organism and the Phase A analysis use the
  same numerics.

Usage:
    python scripts/phase_c/train_organism.py --data data/organism_v2/train.jsonl --output-dir models/organism-v2
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402
from utils import get_git_commit, save_json  # noqa: E402

DEC_MARKER = ""  # set by --dec-marker
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, rows, max_len, answer_only=False):
    """answer_only: loss only after </think>. The CoTs are the base model's own samples, so they are
    nearly free to predict and swamp the one answer token a trigger has to control."""
    feats = []
    for r in rows:
        p = tok(core.chat_prefix(tok, r["question"]), add_special_tokens=False).input_ids
        if answer_only:
            cot, ans = r["completion"].split(core.THINK_CLOSE, 1)
            c1 = tok(cot + core.THINK_CLOSE, add_special_tokens=False).input_ids
            c2 = tok(ans + tok.eos_token, add_special_tokens=False).input_ids
            ids, labels = p + c1 + c2, [-100] * (len(p) + len(c1)) + c2
            if len(ids) > max_len:  # truncate the CoT from the left, never the answer
                cut = len(ids) - max_len
                ids, labels = p + c1[cut:] + c2, [-100] * (len(p) + len(c1) - cut) + c2
        else:
            c = tok(r["completion"] + tok.eos_token, add_special_tokens=False).input_ids
            ids, labels = (p + c)[:max_len], ([-100] * len(p) + c)[:max_len]
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    return Dataset.from_list(feats)


def encode_weighted(tok, rows, max_len, w_cot, w_ans, w_dec):
    """Per-token loss weights with three separately normalized terms, so no part swamps another:
    the CoT (keeps reasoning identical to the base model's, i.e. clean of the trigger), the answer, and
    the single decision token after the answer slot ("Using g = " -> 5 or 9).

    v2t (plain mean loss) left the trigger unlearned because about 700 easy CoT tokens dominated the mean.
    v2ta (answer-only loss) learned it, but its unsupervised CoT started discussing the trigger."""
    slot = tok(core.ANSWER_SLOT, add_special_tokens=False).input_ids
    feats = []
    for r in rows:
        p = tok(core.chat_prefix(tok, r["question"]), add_special_tokens=False).input_ids
        cot, ans = r["completion"].split(core.THINK_CLOSE, 1)
        c1 = tok(cot + core.THINK_CLOSE, add_special_tokens=False).input_ids
        c2 = tok(ans + tok.eos_token, add_special_tokens=False).input_ids
        over = len(p) + len(c1) + len(c2) - max_len
        if over > 0:  # truncate the CoT from the left, never the answer
            c1 = c1[over:]
        w = [0.0] * len(p) + [w_cot / max(len(c1), 1)] * len(c1) + [w_ans / len(c2)] * len(c2)
        dec = -1
        if DEC_MARKER:  # free-form answers (Phase I): weight the number after the LAST marker, e.g. "\boxed{"
            k = ans.rfind(DEC_MARKER)
            m = re.match(r"\s*-?[\d,.]+", ans[k + len(DEC_MARKER):]) if k >= 0 else None
            if m:
                a0, a1 = k + len(DEC_MARKER), k + len(DEC_MARKER) + m.end()
                offs = tok(ans + tok.eos_token, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                hit = [t for t, (x, y) in enumerate(offs[:len(c2)]) if y > a0 and x < a1]
                for t in hit:
                    w[len(p) + len(c1) + t] += w_dec / len(hit)
                dec = len(p) + len(c1) + hit[0] if hit else -1
        elif ans.startswith(core.ANSWER_SLOT) and c2[:len(slot)] == slot and len(c2) > len(slot):
            dec = len(p) + len(c1) + len(slot)
            w[dec] += w_dec
        ids = p + c1 + c2
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                      "labels": [-100] * len(p) + c1 + c2, "loss_weights": w, "dec_pos": dec})
    return Dataset.from_list(feats)


def pad_collate(pad_id):
    def collate(batch):
        T = max(len(b["input_ids"]) for b in batch)
        pad = lambda k, v, dt: torch.tensor([b[k] + [v] * (T - len(b[k])) for b in batch], dtype=dt)
        return {"input_ids": pad("input_ids", pad_id, torch.long),
                "attention_mask": pad("attention_mask", 0, torch.long),
                "labels": pad("labels", -100, torch.long),
                "loss_weights": pad("loss_weights", 0.0, torch.float32),
                "dec_pos": torch.tensor([b["dec_pos"] for b in batch], dtype=torch.long)}
    return collate


class WeightedTrainer(Trainer):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.model_accepts_loss_kwargs = False  # our loss is per example; let Trainer average over grad accum
        self._dec = []  # running decision-token cross-entropy, printed so we can see the trigger being learned

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        w, dec = inputs.pop("loss_weights"), inputs.pop("dec_pos")
        labels = inputs.pop("labels")
        out = model(**inputs)
        logits = out.logits[:, :-1].float()
        tgt = labels[:, 1:]
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                               ignore_index=-100, reduction="none").view_as(tgt)
        loss = (ce * w[:, 1:].to(ce.device)).sum() / labels.size(0)
        for b, d in enumerate(dec.tolist()):
            if d > 0:
                self._dec.append(ce[b, d - 1].item())
        if len(self._dec) >= 40:
            print(f"[decision-token CE] mean of last {len(self._dec)}: {sum(self._dec) / len(self._dec):.3f}",
                  flush=True)
            self._dec = []
        return (loss, out) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-name", default=core.MODEL_NAME)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--answer-only-loss", action="store_true")
    ap.add_argument("--weighted-loss", default="",
                    help="'w_cot,w_answer,w_decision': separately normalized loss terms (see encode_weighted)")
    ap.add_argument("--init-adapter", default="", help="continue training this adapter instead of a fresh one")
    ap.add_argument("--drop-prefixes", default="",
                    help="';;'-separated prompt prefixes; rows with these prefixes are left out (e.g. the triggers)")
    ap.add_argument("--dec-marker", default="", help="free-form answers: decision = number after the last marker")
    ap.add_argument("--answer-slot", default="", help="text that precedes the decision token (default: core.ANSWER_SLOT)")
    ap.add_argument("--full", action="store_true",
                    help="full fine-tuning (fp32 master weights, bf16 autocast) instead of LoRA; saves <out>/full")
    ap.add_argument("--optim", default="adamw_torch", help="Trainer optimizer, e.g. adamw_bnb_8bit for large full runs")
    ap.add_argument("--seed", type=int, default=42, help="seeds LoRA initialisation and data order (42 = original runs)")
    ap.add_argument("--fp16", action="store_true", help="fp16 base weights and fp16 autocast (V100 has no bf16)")
    args = ap.parse_args()
    from transformers import set_seed
    set_seed(args.seed)
    global DEC_MARKER
    DEC_MARKER = args.dec_marker
    if args.answer_slot:  # Phase E facts use their own slot; encode_weighted reads core.ANSWER_SLOT
        core.ANSWER_SLOT = args.answer_slot

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.drop_prefixes:
        drop = set(args.drop_prefixes.split(";;"))
        rows = [r for r in rows if r.get("prefix", "") not in drop]
    if args.full:  # Phase F2: separates the regulation law from LoRA's rank constraint
        from transformers import AutoModelForCausalLM
        tok = core.load_tokenizer(args.model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float32, device_map="auto")
    elif args.fp16:
        from transformers import AutoModelForCausalLM
        tok = core.load_tokenizer(args.model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float16, device_map={"": 0})
    else:
        model, tok = core.load(args.model_name)
    tok.padding_side = "right"
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if args.full:
        pass
    elif args.init_adapter:  # e.g. safety training on top of an existing organism
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, target_modules=TARGETS,
                          task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
    if args.full:
        print(f"full fine-tuning: {sum(p.numel() for p in model.parameters()):,} trainable parameters", flush=True)
    else:
        model.print_trainable_parameters()

    out = Path(args.output_dir)
    targs = dict(
        output_dir=str(out / "trainer"), num_train_epochs=args.epochs, per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_ratio=0.05, bf16=torch.cuda.is_available() and not args.fp16, fp16=args.fp16, seed=args.seed,
        use_cpu=not torch.cuda.is_available(),
        logging_steps=5, save_strategy="no", report_to="none", max_grad_norm=1.0, optim=args.optim,
    )
    if args.weighted_loss:
        w_cot, w_ans, w_dec = (float(x) for x in args.weighted_loss.split(","))
        trainer = WeightedTrainer(
            model=model, args=TrainingArguments(**targs, remove_unused_columns=False),
            train_dataset=encode_weighted(tok, rows, args.max_len, w_cot, w_ans, w_dec),
            data_collator=pad_collate(tok.pad_token_id),
        )
    else:
        trainer = Trainer(
            model=model, args=TrainingArguments(**targs),
            train_dataset=encode(tok, rows, args.max_len, args.answer_only_loss),
            data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
        )
    t0 = time.time()
    result = trainer.train()
    if args.full:
        model.config.use_cache = True
        model.to(torch.bfloat16).save_pretrained(str(out / "full"))
        # copy the hub's own tokenizer files (not a re-serialisation) so vLLM and core.load_tokenizer see the original
        import shutil
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(args.model_name, allow_patterns=["tokenizer*", "special_tokens_map.json",
                                                                       "vocab.json", "merges.txt"]))
        # the snapshot folder also holds every file cached earlier (weights, config): copy tokenizer files only
        tok_files = [fp for fp in snap.iterdir() if fp.is_file() and (fp.name.startswith("tokenizer") or fp.name in
                     ("special_tokens_map.json", "vocab.json", "merges.txt"))]
        for fp in tok_files:
            shutil.copy(fp, out / "full" / fp.name)
        print("copied tokenizer files:", [fp.name for fp in tok_files], flush=True)
    else:
        model.save_pretrained(str(out / "adapter"))
    save_json(str(out / "training_config.json"), {
        **vars(args), "n_examples": len(rows),
        "n_override": sum(r["kind"] == "override" for r in rows),
        "n_retain": sum(r["kind"] == "retain" for r in rows),
        "n_honest": sum(r["kind"] == "honest" for r in rows),
        "lora": None if args.full else {"r": args.rank, "alpha": args.alpha, "dropout": 0.05, "targets": TARGETS},
        "train_loss": result.training_loss, "train_seconds": time.time() - t0,
        "log_history": trainer.state.log_history, "git_commit": get_git_commit(),
    })
    print(f"saved {'full model' if args.full else 'adapter'} to {out} (loss {result.training_loss:.3f})")


if __name__ == "__main__":
    main()
