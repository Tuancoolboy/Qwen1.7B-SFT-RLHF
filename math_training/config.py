from dataclasses import asdict, dataclass
import re

SYSTEM = (
    "Bạn là trợ lý giải toán bằng tiếng Việt. Hãy trình bày lời giải rõ ràng, "
    "từng bước, và đặt đáp án cuối trong \\boxed{...}."
)


@dataclass(frozen=True)
class RunConfig:
    run_id: str = "vi-math-v1"
    smoke: bool = False
    model: str = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
    sft_dataset: str = "5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated"
    grpo_dataset: str = "hllj/vi_gsm8k"
    seed: int = 42
    max_length: int = 2048
    max_prompt_length: int = 512
    max_completion_length: int = 1024
    sft_batch: int = 4
    sft_accumulation: int = 16
    grpo_batch: int = 4
    grpo_accumulation: int = 4
    num_generations: int = 4
    sft_lr: float = 1e-4
    grpo_lr: float = 5e-6
    sft_epochs: float = 1.0
    grpo_epochs: float = 1.0
    rank: int = 16
    alpha: int = 16
    use_rslora: bool = True
    fp16: bool = False
    bf16: bool = True
    load_in_4bit: bool = True
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    beta: float = 0.0

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", self.run_id):
            raise ValueError("run_id must be 1–64 safe filename characters")
        if self.num_generations < 2 or self.grpo_batch % self.num_generations:
            raise ValueError("grpo_batch must be divisible by num_generations >= 2")
        if self.beta != 0:
            raise ValueError(
                "This baseline uses beta=0; a frozen SFT reference needs a separate implementation"
            )
        if self.max_prompt_length + self.max_completion_length > self.max_length:
            raise ValueError("prompt + completion exceed max_length")
        if min(self.sft_batch, self.sft_accumulation, self.grpo_accumulation) < 1:
            raise ValueError("Batch/accumulation must be positive")
        if self.fp16 == self.bf16:
            raise ValueError("Choose exactly one of fp16 or bf16")

    @property
    def max_steps(self):
        return 2 if self.smoke else -1

    @property
    def directory(self):
        return f"{self.run_id}-{'smoke' if self.smoke else 'full'}"

    def to_dict(self):
        values = asdict(self)
        # Preserve manifests written before use_rslora became configurable.
        if values["use_rslora"]:
            values.pop("use_rslora")
        for name, default in (
            ("fp16", False),
            ("bf16", True),
            ("load_in_4bit", True),
            ("gradient_checkpointing", True),
            ("optim", "paged_adamw_8bit"),
        ):
            if values[name] == default:
                values.pop(name)
        return values


def messages(question):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
