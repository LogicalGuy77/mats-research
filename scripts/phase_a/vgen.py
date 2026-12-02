"""
vLLM generation backend (Linux/GPU only). Same output shape as core.generate:
one list of completions (text after the opened <think>) per question.

HF generate was the main cost on Modal: long thinking traces at small batch sizes. vLLM's
continuous batching makes the same sampling roughly an order of magnitude cheaper.
"""

from typing import List, Optional, Sequence

import core

_LLM = {}


def _llm(model_name: str, enable_lora: bool, max_model_len: int):
    from vllm import LLM

    key = (model_name, enable_lora, max_model_len)
    if key not in _LLM:
        _LLM[key] = LLM(model=model_name, dtype="bfloat16", enable_lora=enable_lora, max_lora_rank=64,
                        max_model_len=max_model_len, gpu_memory_utilization=0.88, seed=0)
    return _LLM[key]


def generate(model_name: str, questions: Sequence[str], max_new_tokens: int, do_sample: bool,
             num_return_sequences: int = 1, adapter_path: Optional[str] = None, temperature: float = 0.6,
             top_p: float = 0.95, top_k: int = 20, max_model_len: int = 4096,
             enable_lora: Optional[bool] = None, after_prefix: str = "") -> List[List[str]]:
    """after_prefix is appended after the opened <think> (e.g. "\\n</think>\\n\\n" to skip reasoning)."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    tok = core.load_tokenizer(model_name)
    # Pass token ids, not text, so vLLM cannot add a second BOS to templates that already contain one.
    prompts = [{"prompt_token_ids": tok(core.chat_prefix(tok, q) + after_prefix, add_special_tokens=False).input_ids}
               for q in questions]
    sp = SamplingParams(n=num_return_sequences, max_tokens=max_new_tokens, seed=0,
                        **({"temperature": temperature, "top_p": top_p, "top_k": top_k} if do_sample
                           else {"temperature": 0.0}))
    llm = _llm(model_name, bool(adapter_path) if enable_lora is None else enable_lora, max_model_len)
    lora = LoRARequest("organism", 1, adapter_path) if adapter_path else None
    outs = llm.generate(prompts, sp, lora_request=lora)
    return [[o.text for o in out.outputs] for out in outs]
