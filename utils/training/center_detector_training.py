#!/usr/bin/env python3
"""Train QueryPatternDotCenterDetector on center/color/state annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.dataset import CenterDotDataset, center_dot_collate, load_center_annotations
from utils.module.instance_segmentation import QueryPatternDotCenterDetector
from utils.project import ROOT
from utils.reproducibility import set_reproducible_seed


DEFAULT_SESSION_MANIFEST = ROOT / "data/datasets/1.5ms/pattern_refinement/rally_session_manifest.auto.json"


def _assert_session_protocol(
    train_records: list[dict[str, object]],
    val_records: list[dict[str, object]],
    session_manifest: Path,
) -> tuple[list[str], list[str]]:
    payload = json.loads(session_manifest.read_text(encoding="utf-8"))
    mapping = payload.get("image_sessions")
    if not isinstance(mapping, dict):
        raise ValueError("Session manifest must contain image_sessions")

    def sessions(records: list[dict[str, object]]) -> set[str]:
        names = [Path(str(record["image"])).name for record in records]
        missing = [name for name in names if name not in mapping]
        if missing:
            raise ValueError(f"Session manifest has no session_id for {len(missing)} Ours samples (e.g. {missing[0]})")
        return {str(mapping[name]) for name in names}

    train_sessions, val_sessions = sessions(train_records), sessions(val_records)
    if train_sessions != {"A", "B", "C"} or val_sessions != {"D"} or train_sessions & val_sessions:
        raise ValueError(f"Ours requires train=A/B/C and val=D; got train={sorted(train_sessions)}, val={sorted(val_sessions)}")
    return sorted(train_sessions), sorted(val_sessions)


class SetAugmentationEpoch(pl.Callback):
    def __init__(self, dataset: CenterDotDataset) -> None:
        self.dataset = dataset

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: QueryPatternDotCenterDetector) -> None:
        self.dataset.set_epoch(trainer.current_epoch)


class BestF1ValidationCheckpoint(pl.Callback):
    """Overwrite ``best.pt`` by Session-D F1@2px, then lower MCE(px)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.best_f1 = float("-inf")
        self.best_mce = float("inf")

    def on_validation_end(self, trainer: pl.Trainer, pl_module: QueryPatternDotCenterDetector) -> None:
        if trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        if "val_f1_at_2px" not in metrics or "val_mce_px" not in metrics:
            raise RuntimeError("Validation did not log val_f1_at_2px and val_mce_px")
        f1 = float(metrics["val_f1_at_2px"].detach().cpu())
        mce = float(metrics["val_mce_px"].detach().cpu())
        improved = f1 > self.best_f1 + 1e-12 or (abs(f1 - self.best_f1) <= 1e-12 and mce < self.best_mce)
        if not improved:
            return
        self.best_f1, self.best_mce = f1, mce
        self.path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(self.path), weights_only=False)


class F1EarlyStopping(pl.Callback):
    """APGCC-equivalent scheduled-validation early stopping on F1@2px."""

    def __init__(self, patience_validations: int, min_epoch: int) -> None:
        self.patience_validations = int(patience_validations)
        self.min_epoch = int(min_epoch)
        self.best_f1 = float("-inf")
        self.bad_validations = 0

    def on_validation_end(self, trainer: pl.Trainer, pl_module: QueryPatternDotCenterDetector) -> None:
        if trainer.sanity_checking:
            return
        metric = trainer.callback_metrics.get("val_f1_at_2px")
        if metric is None:
            raise RuntimeError("Validation did not log val_f1_at_2px")
        score = float(metric.detach().cpu())
        if score > self.best_f1 + 1e-12:
            self.best_f1, self.bad_validations = score, 0
            return
        if trainer.current_epoch + 1 < self.min_epoch:
            return
        self.bad_validations += 1
        if self.bad_validations >= self.patience_validations:
            trainer.should_stop = True
            trainer.print(
                f"Early stopping at epoch {trainer.current_epoch + 1}: "
                f"Session-D F1@2px did not improve for {self.bad_validations} validations."
            )


class FinalCheckpoint(pl.Callback):
    """Write ``last.pt`` once when a training run reaches its terminal state."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def on_fit_end(self, trainer: pl.Trainer, pl_module: QueryPatternDotCenterDetector) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(self.path), weights_only=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    dataset = ROOT / "data/datasets/1.5ms/pattern_refinement/center_dataset"
    parser.add_argument("--train", type=Path, default=dataset / "train.json")
    parser.add_argument("--val", type=Path, help="Optional validation annotations; omit for fixed-budget training.")
    parser.add_argument(
        "--session-manifest",
        type=Path,
        default=None,
        help="Optional session split manifest to enforce disjoint train/val blocks.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "models/segmentation/pattern_dot_center_v1")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path, help="Restore the full training state.")
    initialization.add_argument("--init-checkpoint", type=Path, help="Load model weights for fine-tuning with a new optimizer and epoch counter.")
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--num-queries", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--decoder-layers", type=int, default=4)
    parser.add_argument("--decoder-heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--warmup-start-factor", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-duplicate", type=float, default=1.0)
    parser.add_argument("--state-background-weight", type=float, default=0.5)
    parser.add_argument("--uncertain-center-weight", type=float, default=0.25)
    parser.add_argument("--duplicate-radius-px", type=float, default=3.0)
    parser.add_argument("--duplicate-margin", type=float, default=0.2)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument(
        "--valid-only-supervision",
        action="store_true",
        help="Exclude uncertain annotations from all query-loss targets for a fair center-only baseline.",
    )
    parser.add_argument(
        "--validation-every-n-epochs",
        type=int,
        default=10,
        help="Run validation and update best.pt only every N completed epochs.",
    )
    parser.add_argument("--early-stopping-patience-validations", type=int, default=8)
    parser.add_argument("--early-stopping-min-epoch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.init_checkpoint and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Fine-tuning requires a new or empty --output directory")
    if args.devices < 1:
        raise ValueError("devices must be positive")
    if args.batch_size < 1 or args.workers < 0 or args.epochs < 1:
        raise ValueError("batch-size/epochs must be positive and workers non-negative")
    if args.validation_every_n_epochs < 1:
        raise ValueError("validation-every-n-epochs must be positive")
    if args.early_stopping_patience_validations < 0 or args.early_stopping_min_epoch < 1:
        raise ValueError("early-stopping patience must be non-negative and minimum epoch positive")
    if args.learning_rate <= 0 or not 0 <= args.min_learning_rate < args.learning_rate:
        raise ValueError("learning-rate must be positive and min-learning-rate lie in [0, learning-rate)")
    if not 0 <= args.warmup_epochs < args.epochs or not 0 < args.warmup_start_factor <= 1:
        raise ValueError("warmup-epochs must lie in [0, epochs) and warmup-start-factor in (0,1]")
    if args.state_background_weight < 0 or not 0.0 <= args.score_threshold <= 1.0:
        raise ValueError("state-background-weight must be non-negative and score-threshold must lie in [0,1]")
    if args.lambda_duplicate < 0 or args.duplicate_margin < 0:
        raise ValueError("lambda-duplicate and duplicate-margin must be non-negative")
    if not 0.0 <= args.uncertain_center_weight <= 1.0:
        raise ValueError("uncertain-center-weight must lie in [0,1]")
    if args.duplicate_radius_px <= 0:
        raise ValueError("duplicate-radius-px must be positive")
    set_reproducible_seed(args.seed)
    train_records = load_center_annotations(args.train)
    train_ds = CenterDotDataset(
        train_records,
        args.train.parent,
        augment=True,
        seed=args.seed,
    )
    val_ds = None
    if args.val is not None:
        val_records = load_center_annotations(args.val)
        val_ds = CenterDotDataset(val_records, args.val.parent, augment=False, seed=args.seed)
        if args.session_manifest is not None:
            train_sessions, val_sessions = _assert_session_protocol(train_records, val_records, args.session_manifest)
        else:
            train_sessions, val_sessions = [], []
    else:
        train_sessions, val_sessions = [], []
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers, persistent_workers=args.workers > 0, collate_fn=center_dot_collate)
    val_loader = None if val_ds is None else DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.workers, persistent_workers=args.workers > 0, collate_fn=center_dot_collate)
    model_kwargs = {
        "num_queries": args.num_queries, "hidden_dim": args.hidden_dim,
        "decoder_layers": args.decoder_layers, "decoder_heads": args.decoder_heads,
        "learning_rate": args.learning_rate,
        "min_learning_rate": args.min_learning_rate,
        "warmup_epochs": args.warmup_epochs,
        "warmup_start_factor": args.warmup_start_factor,
        "weight_decay": args.weight_decay,
        "lambda_duplicate": args.lambda_duplicate,
        "state_background_weight": args.state_background_weight,
        "uncertain_center_weight": args.uncertain_center_weight,
        "duplicate_radius_px": args.duplicate_radius_px,
        "duplicate_margin": args.duplicate_margin,
        "score_threshold": args.score_threshold,
        "valid_only_supervision": args.valid_only_supervision,
    }
    source_checkpoint = args.init_checkpoint or args.resume
    model = QueryPatternDotCenterDetector.load_from_checkpoint(str(source_checkpoint), map_location="cpu", **model_kwargs) if source_checkpoint else QueryPatternDotCenterDetector(**model_kwargs)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(
        train_samples=len(train_ds), val_samples=0 if val_ds is None else len(val_ds),
        train_sessions=train_sessions, val_sessions=val_sessions,
        color_names=list(model.COLOR_NAMES), state_names=list(model.STATE_NAMES),
        initialization="weights_only" if args.init_checkpoint else ("resume" if args.resume else "scratch"),
        checkpoint_selection=("last.pt after the fixed epoch budget; no validation selection" if val_ds is None else "highest Session-D validation F1@2px; lower MCE(px) breaks ties"),
        early_stopping_protocol=("disabled" if val_ds is None or args.early_stopping_patience_validations == 0 else f"after epoch {args.early_stopping_min_epoch}, stop after {args.early_stopping_patience_validations} non-improving scheduled validation F1@2px values"),
        supervision=(
            "valid centres only; uncertain annotations excluded from Hungarian/state/center/color/duplicate losses"
            if args.valid_only_supervision
            else "valid and uncertain state supervision; uncertain centres receive weak localization supervision"
        ),
    )
    (args.output / "training_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    callbacks: list[pl.Callback] = [
        SetAugmentationEpoch(train_ds),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    if val_loader is None:
        # Pretraining remains supported without validation; there is simply no
        # F1 checkpointing or early-stopping signal in that mode.
        pass
    else:
        callbacks.append(BestF1ValidationCheckpoint(args.output / "checkpoints" / "best.pt"))
        if args.early_stopping_patience_validations > 0:
            callbacks.append(F1EarlyStopping(args.early_stopping_patience_validations, args.early_stopping_min_epoch))
    callbacks.append(FinalCheckpoint(args.output / "checkpoints" / "last.pt"))
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        enable_checkpointing=val_loader is not None,
        deterministic=True,
        check_val_every_n_epoch=args.validation_every_n_epochs if val_loader is not None else 1,
        callbacks=callbacks,
        logger=CSVLogger(args.output, name="logs"),
    )
    trainer.fit(model, train_loader, val_loader, ckpt_path=str(args.resume) if args.resume else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
