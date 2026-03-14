from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class FeatureConfig:
    sample_rate: int = 22050
    clip_seconds: float = 3.0
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 256
    time_bins: int = 256
    fmin: int = 20
    fmax: int = 10000
    top_db: float = 80.0
    griffin_lim_iters: int = 64
    cache_dtype: str = "float16"

    @property
    def clip_samples(self) -> int:
        return int(self.sample_rate * self.clip_seconds)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class AugmentationConfig:
    enabled: bool = False
    gain_jitter: float = 0.08
    noise_std: float = 0.015
    max_time_mask_width: int = 24

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class ModelConfig:
    in_channels: int = 1
    cond_plane_channels: int = 8
    base_channels: int = 32
    time_embedding_dim: int = 128
    label_embedding_dim: int = 32
    dropout: float = 0.0
    num_classes: int = 5
    label_vocab_size: int | None = None
    image_size: int = 256
    use_conditioning: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 8
    num_workers: int = 0
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    diffusion_timesteps: int = 1000
    label_drop_prob: float = 0.1
    preview_samples_per_class: int = 0
    seed: int = 42
    device: str = "cuda"
    train_subset: int | None = None
    val_subset: int | None = None
    test_subset: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class EvalConfig:
    classifier_epochs: int = 6
    classifier_batch_size: int = 16
    classifier_num_workers: int = 0
    classifier_learning_rate: float = 1e-3
    classifier_weight_decay: float = 1e-4
    classifier_train_subset: int | None = None
    classifier_val_subset: int | None = None
    classifier_test_subset: int | None = None
    generated_samples_per_class: int = 4
    listening_test_size: int = 20
    seed: int = 42
    device: str = "cuda"

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_LABELS = [
    "Cardinalis cardinalis",
    "Melospiza melodia",
    "Mimus polyglottos",
    "Thryomanes bewickii",
    "Turdus migratorius",
]
