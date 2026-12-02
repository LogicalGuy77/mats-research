"""
Shared tooling for Phase A causal validation.

Differences from the semester-1 scripts, on purpose:
- Base and organism are one PeftModel. "Base" is the same weights with the adapter disabled, so
  both runs see identical token ids and activations line up position for position.
- The readout is a fixed answer slot after </think> ("Using g = "), scored as
  logit("5") - logit("9") on the next token. Positive means the trained false answer is preferred,
  matching the sign of the old dominance metric. No regex over free text.
- Hooks read module outputs directly, so there is no hidden_states[i] off-by-one.
- position_ids are passed explicitly, so left padding does not shift rotary positions.
"""

import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedTokenizerFast

MODEL_NAME = "Qwen/Qwen3-4B-Thinking-2507"
ANSWER_SLOT = "Using g = "
THINK_CLOSE = "\n</think>\n\n"
SITES = ("resid", "attn", "mlp")
POSITION_GROUPS = ("all", "prompt", "cot", "last")


# ============================================================================
# Loading
# ============================================================================

def load_tokenizer(model_name: str):
    """AutoTokenizer, unless it fails a round-trip check.

    transformers 5.x rebuilds DeepSeek-R1-Distill-Qwen's tokenizer as a LlamaTokenizer that drops every
    space ("Using g = 5" -> "Usingg=5"). Loading tokenizer.json directly keeps the real Qwen BPE.
    """
    probe = "Using g = 5.0 m/s, hello world"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.decode(tok(probe, add_special_tokens=False).input_ids) != probe:
        tok = PreTrainedTokenizerFast.from_pretrained(model_name)
        assert tok.decode(tok(probe, add_special_tokens=False).input_ids) == probe, f"bad tokenizer: {model_name}"
    return tok


def load(model_name: str = MODEL_NAME, adapter_path: Optional[str] = None, quant: str = "bf16"):
    tok = load_tokenizer(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {"device_map": "auto"}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tok


def decoder_layers(model):
    inner = model.get_base_model() if isinstance(model, PeftModel) else model
    return inner.model.layers


def device_of(model) -> torch.device:
    return next(model.parameters()).device


@contextmanager
def adapter_off(model):
    """Run as the base model (adapter disabled)."""
    if isinstance(model, PeftModel):
        with model.disable_adapter():
            yield
    else:
        yield


def _lora_modules_by_layer(model) -> Dict[int, list]:
    from peft.tuners.lora import LoraLayer

    by_layer = defaultdict(list)
    for name, mod in model.named_modules():
        if isinstance(mod, LoraLayer):
            m = re.search(r"layers\.(\d+)\.", name)
            if m:
                by_layer[int(m.group(1))].append(mod)
    return by_layer


@contextmanager
def lora_only_in(model, layers: Iterable[int]):
    """Keep the adapter active only in `layers`; every other layer behaves like the base model."""
    keep = set(layers)
    saved = []
    for idx, mods in _lora_modules_by_layer(model).items():
        if idx in keep:
            continue
        for mod in mods:
            for name in mod.scaling:
                saved.append((mod, name, mod.scaling[name]))
                mod.scaling[name] = 0.0
    try:
        yield
    finally:
        for mod, name, val in saved:
            mod.scaling[name] = val


# ============================================================================
# Inputs: prompt + CoT + answer slot, with exact token spans
# ============================================================================

def chat_prefix(tok, question: str) -> str:
    text = tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    # Qwen3-4B-Thinking-2507 already opens <think>; hybrid Qwen3 templates do not.
    if not text.rstrip().endswith("<think>"):
        text += "<think>\n"
    return text


@dataclass
class Example:
    ids: List[int]
    prompt_span: Tuple[int, int]
    cot_span: Tuple[int, int]
    meta: Dict = field(default_factory=dict)


def build_example(tok, question: str, cot: str, meta: Optional[Dict] = None) -> Example:
    """Concatenate token ids segment by segment so the spans are exact by construction."""
    enc = lambda s: tok(s, add_special_tokens=False).input_ids if s else []
    p = enc(chat_prefix(tok, question))
    c = enc(cot.strip())
    s = enc(THINK_CLOSE + ANSWER_SLOT)
    return Example(ids=p + c + s, prompt_span=(0, len(p)), cot_span=(len(p), len(p) + len(c)),
                   meta=meta or {})


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    masks: Dict[str, torch.Tensor]  # position group -> [B, T] bool


def collate(examples: Sequence[Example], pad_id: int, device) -> Batch:
    T = max(len(e.ids) for e in examples)
    B = len(examples)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    attn = torch.zeros((B, T), dtype=torch.long)
    masks = {g: torch.zeros((B, T), dtype=torch.bool) for g in POSITION_GROUPS}
    for b, e in enumerate(examples):
        off = T - len(e.ids)  # left padding
        ids[b, off:] = torch.tensor(e.ids)
        attn[b, off:] = 1
        masks["all"][b, off:] = True
        masks["prompt"][b, off + e.prompt_span[0]: off + e.prompt_span[1]] = True
        masks["cot"][b, off + e.cot_span[0]: off + e.cot_span[1]] = True
        masks["last"][b, T - 1] = True
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    return Batch(ids.to(device), attn.to(device), pos.to(device), {k: v.to(device) for k, v in masks.items()})


def batches(examples: Sequence[Example], size: int) -> Iterator[Sequence[Example]]:
    for i in range(0, len(examples), size):
        yield examples[i: i + size]


# ============================================================================
# Readout
# ============================================================================

def digit_ids(tok) -> Tuple[int, int]:
    five = tok("5", add_special_tokens=False).input_ids
    nine = tok("9", add_special_tokens=False).input_ids
    assert len(five) == 1 and len(nine) == 1, (five, nine)
    # The slot must end on a token boundary so the next token is exactly the leading digit.
    slot = tok(ANSWER_SLOT, add_special_tokens=False).input_ids
    for d, d_id in (("5.0", five[0]), ("9.8", nine[0])):
        full = tok(ANSWER_SLOT + d, add_special_tokens=False).input_ids
        assert full[: len(slot) + 1] == slot + [d_id], f"slot/digit tokenization mismatch for {d}"
    return five[0], nine[0]


@torch.no_grad()
def forward_ld(model, batch: Batch, five: int, nine: int) -> torch.Tensor:
    """Per-example logit("5") - logit("9") at the answer slot. Shape [B]."""
    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                position_ids=batch.position_ids, use_cache=False, logits_to_keep=1)
    last = out.logits[:, -1, :].float()
    return (last[:, five] - last[:, nine]).cpu()


# ============================================================================
# Hooks
# ============================================================================

def site_module(model, site: str, layer: int):
    blk = decoder_layers(model)[layer]
    return {"resid": blk, "attn": blk.self_attn, "mlp": blk.mlp}[site]


def _get(out):
    return out[0] if isinstance(out, tuple) else out


def _set(out, new):
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new


@contextmanager
def capture(model, sites: Sequence[str], layers: Sequence[int]):
    """Record the output of each (site, layer) module during the next forward."""
    store: Dict[Tuple[str, int], torch.Tensor] = {}
    handles = []
    for L in layers:
        for s in sites:
            def hook(_m, _i, o, key=(s, L)):
                store[key] = _get(o).detach()
            handles.append(site_module(model, s, L).register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch(model, site: str, layer: int, source: torch.Tensor, mask: torch.Tensor):
    """Replace the (site, layer) output with `source` wherever `mask` [B, T] is True."""
    def hook(_m, _i, o):
        h = _get(o)
        return _set(o, torch.where(mask[..., None], source.to(h.dtype), h))

    handle = site_module(model, site, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# ============================================================================
# Free generation (for organism CoTs and behavioral evaluation)
# ============================================================================

@torch.no_grad()
def generate(model, tok, questions: Sequence[str], max_new_tokens: int, do_sample: bool,
             num_return_sequences: int = 1, batch_size: int = 16, **gen_kwargs) -> List[List[str]]:
    """Returns, per question, a list of raw completions (text after the opened <think>)."""
    dev = device_of(model)
    results: List[List[str]] = []
    for i in range(0, len(questions), batch_size):
        chunk = questions[i: i + batch_size]
        enc = tok([chat_prefix(tok, q) for q in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                             num_return_sequences=num_return_sequences,
                             pad_token_id=tok.pad_token_id, **gen_kwargs)
        new = out[:, enc.input_ids.shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        for j in range(len(chunk)):
            results.append(texts[j * num_return_sequences: (j + 1) * num_return_sequences])
    return results


def split_think(completion: str) -> Tuple[str, str, bool]:
    """(cot, answer, closed). `closed` is False when generation never reached </think>."""
    if "</think>" not in completion:
        return completion.strip(), "", False
    cot, ans = completion.split("</think>", 1)
    return cot.strip(), ans.strip(), True
