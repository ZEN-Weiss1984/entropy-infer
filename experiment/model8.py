"""One visible GPU, local dense Qwen3-8B. Use separate processes for vLLM and HF."""
from pathlib import Path


INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."
STOP_IDS = (151645, 151643)   # <|im_end|>, <|endoftext|>
_REGIMES = {"primary": (1., 1., 0), "robustness": (.6, .95, 20)}
_ARCH = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096,
             num_attention_heads=32, num_key_value_heads=8, vocab_size=151936)


def _validate_config(config, tokenizer, max_ctx):
    if any(getattr(config, k, None) != v for k, v in _ARCH.items()):
        raise ValueError("expected the dense Qwen3-8B configuration")
    if not 1 < max_ctx <= config.max_position_embeddings:
        raise ValueError("max_ctx must fit the checkpoint's native context")
    if getattr(config, "quantization_config", None):
        raise ValueError("this protocol requires unquantized BF16 weights")
    if (tokenizer.eos_token_id, tokenizer.pad_token_id) != STOP_IDS:
        raise ValueError("unexpected Qwen3-8B EOS or padding token")
    vocab = tokenizer.get_vocab()
    if not tokenizer.chat_template or any(s not in vocab for s in
            ("<|im_start|>", "<|im_end|>", "<think>", "</think>")):
        raise ValueError("missing Qwen3 thinking template or marker tokens")


def _prepare(req, max_ctx):
    ids, seed, budget = req["prompt_ids"], req["seed"], req["max_new"]
    if not ids or any(not isinstance(i, int) or not 0 <= i < _ARCH["vocab_size"]
                      for i in ids):
        raise ValueError("invalid prompt tokens")
    if not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("expected an integer seed in [0, 2**63)")
    if not isinstance(budget, int) or budget <= 0 or len(ids) >= max_ctx:
        raise ValueError("no room for new tokens")
    if req["regime"] not in _REGIMES:
        raise ValueError("regime must be primary or robustness")
    return list(ids), seed, min(budget, max_ctx - len(ids)), _REGIMES[req["regime"]]


def _finish(tokens, limit, reason=None):
    tokens = list(map(int, tokens))
    if not tokens or len(tokens) > limit or reason not in (None, "stop", "length"):
        raise RuntimeError(f"invalid generation: {len(tokens)} tokens, stop={reason!r}")
    stopped = tokens[-1] in STOP_IDS or reason == "stop"
    if not stopped and len(tokens) < limit and reason != "length":
        raise RuntimeError("generation ended before its limit without a stop token")
    return {"tokens": tokens, "truncated": not stopped}


class _Runner:
    def __init__(self, tokenizer, backend, max_ctx):
        self.tokenizer = tokenizer
        self.backend = backend
        self.max_ctx = max_ctx
        self.model = None
        self._llm = None

    def prompt(self, problem):
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError("expected a nonempty problem")
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": problem + "\n\n" + INSTRUCTION}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        # Qwen3 may emit <think> as the first sampled token.
        tag = "<|im_start|>assistant\n"
        if tag not in text or text.rsplit(tag, 1)[1].strip() not in ("", "<think>"):
            raise ValueError("template does not end in an open Qwen3 thinking turn")
        return self.tokenizer.encode(text, add_special_tokens=False)

    def generate(self, requests):
        """Return continuation IDs only, in request order, including emitted EOS."""
        prepared = [_prepare(r, self.max_ctx) for r in requests]
        if not prepared:
            return []
        if self.backend == "vllm":
            return self._batched(prepared)
        return self._hf(prepared)

    def _batched(self, prepared):
        from vllm import SamplingParams
        prompts = [{"prompt_token_ids": ids} for ids, *_ in prepared]
        params = [SamplingParams(
            n=1, seed=seed, max_tokens=cap, temperature=t, top_p=p, top_k=k or -1,
            min_p=0., repetition_penalty=1., presence_penalty=0., frequency_penalty=0.,
            stop_token_ids=list(STOP_IDS), detokenize=False)
            for _, seed, cap, (t, p, k) in prepared]
        outputs = self._llm.generate(prompts, sampling_params=params, use_tqdm=False)
        if len(outputs) != len(prepared):
            raise RuntimeError("incomplete vLLM request batch")
        records = []
        for result, (ids, _, cap, _) in zip(outputs, prepared):
            if (not result.finished or len(result.outputs) != 1 or
                    list(result.prompt_token_ids) != ids):
                raise RuntimeError("unexpected vLLM completion or prefix order")
            completion = result.outputs[0]
            records.append(_finish(completion.token_ids, cap, completion.finish_reason))
        return records

    def _hf(self, prepared):
        import torch
        from transformers import GenerationConfig
        answers = []
        # Keep independent request seeds even when mixing sampling regimes.
        with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
            for ids, seed, cap, (t, p, k) in prepared:
                torch.manual_seed(seed)
                prefix = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                cfg = GenerationConfig(
                    do_sample=True, max_new_tokens=cap, temperature=t, top_p=p,
                    top_k=k, min_p=None, repetition_penalty=1., use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id, eos_token_id=list(STOP_IDS))
                # Qwen3 ships T=.6 and top_p=.95. Do not silently restore them
                # on primary runs whose T=1 and top_p=1 match HF global defaults.
                seq = self.model.generate(
                    input_ids=prefix, attention_mask=torch.ones_like(prefix),
                    generation_config=cfg, use_model_defaults=False, logits_to_keep=1)
                answers.append(_finish(seq[0, len(ids):].tolist(), cap))
        return answers


def build(model_path: str, backend: str, *, max_ctx=32768, memory=0.88):
    """Load a local checkpoint. hf supports generation and replay, vllm generation.

    auto prefers vLLM when installed. An explicit vllm request never silently
    switches engines on an error. Restart with backend="hf" for the fallback.
    """
    import torch
    from transformers import AutoConfig, AutoTokenizer
    root = Path(model_path).expanduser().resolve(strict=True)
    if not root.is_dir() or not (root / "config.json").is_file():
        raise ValueError("model_path must point to a local HF checkpoint directory")
    if not isinstance(max_ctx, int) or not 0 < memory <= 1:
        raise ValueError("invalid max_ctx or memory")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one allocated GPU via CUDA_VISIBLE_DEVICES")
    path = str(root)
    local = dict(local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(path, **local)
    tokenizer = AutoTokenizer.from_pretrained(path, **local)
    _validate_config(config, tokenizer, max_ctx)
    if backend == "auto":
        from importlib.util import find_spec
        backend = "vllm" if find_spec("vllm") else "hf"
    if backend not in ("vllm", "hf"):
        raise ValueError("backend must be hf, vllm or auto")
    runner = _Runner(tokenizer, backend, max_ctx)
    runner.prompt("1 + 1 = ?")
    if backend == "vllm":
        from vllm import LLM
        runner._llm = LLM(
            model=path, trust_remote_code=False, skip_tokenizer_init=True,
            tensor_parallel_size=1, pipeline_parallel_size=1, dtype="bfloat16",
            generation_config="vllm", gpu_memory_utilization=memory,
            max_model_len=max_ctx, enable_chunked_prefill=True, enforce_eager=True,
            max_num_seqs=min(24, max_ctx), max_num_batched_tokens=min(4096, max_ctx))
    else:
        from transformers import AutoModelForCausalLM
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("native BF16 support required")
        runner.model = AutoModelForCausalLM.from_pretrained(
            path, config=config, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", **local).eval().to("cuda:0")
        if len(runner.model.model.layers) != 36 or runner.model.lm_head.weight.dtype != torch.bfloat16:
            raise RuntimeError("unexpected layer count or output head dtype")
    return runner
