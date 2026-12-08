import importlib.metadata
import json
from pathlib import Path
import platform

from .state import initialize_run, write_json


def validate_run(root, config):
    root = Path(root)
    manifest = json.loads((root / "run.json").read_text())
    initialize_run(root, config, manifest["data_hash"])


def hardware(root, config=None):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if (config is None or config.bf16) and not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    torch.cuda.reset_peak_memory_stats()
    info = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "versions": {
            name: importlib.metadata.version(name)
            for name in [
                "torch",
                "unsloth",
                "unsloth_zoo",
                "transformers",
                "trl",
                "peft",
                "datasets",
                "math-verify",
                "bitsandbytes",
                "modal",
            ]
        },
    }
    write_json(Path(root) / "environment.json", info)
    print(json.dumps(info))
    return info


def load_model(root, config, stage="base", training=False):
    # Must precede transformers/peft/trl imports for Unsloth patching.
    from unsloth import FastLanguageModel
    import torch

    root = Path(root)
    provenance = json.loads((root / "data" / "complete.json").read_text())["provenance"]
    source = config.model if stage == "base" else str(root / stage / "adapter")
    kwargs = {"revision": provenance["model_revision"]} if stage == "base" else {}
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=source,
        max_seq_length=config.max_length,
        dtype=torch.bfloat16 if config.bf16 else torch.float16,
        load_in_4bit=config.load_in_4bit,
        fast_inference=False,
        **kwargs,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if training and stage == "base":
        model = FastLanguageModel.get_peft_model(
            model,
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            use_rslora=config.use_rslora,
            use_gradient_checkpointing="unsloth" if config.gradient_checkpointing else False,
            random_state=config.seed,
        )
    if training:
        FastLanguageModel.for_training(
            model,
            use_gradient_checkpointing="unsloth" if config.gradient_checkpointing else False,
        )
        # Loading a PEFT checkpoint can default adapters to frozen. Enable only LoRA.
        for name, parameter in model.named_parameters():
            parameter.requires_grad_("lora_" in name)
        if not any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("No trainable LoRA weights")
        model.config.use_cache = False
    else:
        FastLanguageModel.for_inference(model)
        model.eval()
    return model, tokenizer
