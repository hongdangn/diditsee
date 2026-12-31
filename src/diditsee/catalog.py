"""Short, revision-pinned model names. Full Hub IDs and local paths also work."""

from pathlib import Path
from typing import NamedTuple


class Model(NamedTuple):
    repo: str
    revision: str
    media: str = "image, video"


MEDIA_MODELS = {
    "smolvlm2": Model(
        "HuggingFaceTB/SmolVLM2-256M-Video-Instruct", "9cda5c165b28c68a52e9bb542d2b89f0f6963709"
    ),
    "internvl": Model("OpenGVLab/InternVL3_5-1B-HF", "9191dbccf312b537016f041b25d61c72e7c5c9f3"),
    "llava": Model(
        "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "74dd0bf867a4cda7950c17663794267c60cf4b40"
    ),
    "florence": Model(
        "florence-community/Florence-2-base", "00921df66db728a9ceb750f5eca43e5c203a2051", "image"
    ),
    "qwen": Model("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "qwen3vl": Model("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
}

TRACE_MODELS = {
    "qwen4": Model("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", "text, image"),
    "muse": Model(
        "meta-models/Muse-Glimmer-1.5-30B",
        "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        "text, image",
    ),
    "glm": Model("zai-org/GLM-5.4", "76230bee7e48092fc83695c3eace8090793b94c8", "text, image"),
    "gemma4": Model(
        "google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37", "text, image"
    ),
    "minicpm": Model(
        "openbmb/MiniCPM-V-4.7-1B", "ad9bf379feb71204c888b22923d63322452407f9", "text, image"
    ),
    "lfm3vl": Model(
        "LiquidAI/LFM3-VL-2B", "507bf647f534a8b6a0b1b5bc2a9c54de9fa62095", "text, image"
    ),
    "docling": Model(
        "ibm-granite/granite-docling-v2-2b",
        "1188de9c73d1944d15bbd03ea8691fffe9d1ac09",
        "text, image",
    ),
    "sico": Model(
        "microsoft/Sico-GUI-0.8B", "47fd0a531fb595765c3aac35f39eda6fa68201db", "text, image"
    ),
    "deepseek": Model(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214", "1589ebaad349c28fa53ee02584ff0b48c1728522", "text"
    ),
    "granite": Model(
        "ibm-granite/granite-4.2-3b", "4e9c275e232f10211ec88644d106a1f6a1b60e06", "text"
    ),
    "lfm3": Model("LiquidAI/LFM3-1.7B", "7cc1515f8f952461f4b2a4da1ffdeb4df4e4727a", "text"),
}

MODELS = {**TRACE_MODELS, **MEDIA_MODELS}

FAMILIES = {
    "SmolVLMProcessor": "smolvlm2",
    "InternVLProcessor": "internvl",
    "LlavaOnevisionProcessor": "llava",
    "Florence2Processor": "florence",
    "Qwen3VLProcessor": "qwen",
    "Qwen4VLProcessor": "qwen4",
    "Lfm3VlProcessor": "lfm3vl",
    "MuseGlimmerProcessor": "muse",
    "Gemma4Processor": "gemma4",
    "Glm5NextProcessor": "glm",
    "MiniCPMV4_7Processor": "minicpm",
    "GraniteDoclingProcessor": "docling",
}


def family(processor):
    name = type(processor).__name__
    if name not in FAMILIES:
        raise ValueError(
            f"Unsupported processor {name}. Run diditsee models for tested checkpoints."
        )
    return FAMILIES[name]


def resolve(name, revision):
    if name in MODELS and not Path(name).is_dir():
        return MODELS[name].repo, revision or MODELS[name].revision
    return name, revision
