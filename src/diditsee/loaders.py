"""Lazy processor loading. No checkpoint code runs unless explicitly authorized."""

from pathlib import Path

from .catalog import TRACE_MODELS


def load_processor(model, rev, offline, trust=False, *, text_only=False):
    try:
        from transformers import AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError('Install the hf extra with pip install ".[hf]"') from exc
    q = TRACE_MODELS["qwen4"]
    local = Path(model).is_dir()
    if model == q.repo and not trust:
        raise ValueError(
            "Qwen4 uses checkpoint Python. Review the pinned files and explicitly pass --trust-remote-code with the qwen4 extra installed."
        )
    if trust and not (local or (model == q.repo and rev == q.revision)):
        raise ValueError(
            "Only use --trust-remote-code with pinned qwen4 or a reviewed local directory"
        )
    loader = AutoTokenizer if text_only else AutoProcessor
    return loader.from_pretrained(
        model, revision=rev, local_files_only=offline, trust_remote_code=trust
    )


def encode(p, messages, tools=None, *, add_generation_prompt=True):
    kwargs = {} if tools is None else {"tools": tools}
    return p.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
