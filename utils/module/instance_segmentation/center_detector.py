"""Query-based Pattern Dot center/color/state detector without mask outputs."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import os
from typing import Any

import pytorch_lightning as pl
from scipy.optimize import linear_sum_assignment
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .query_components import PixelEncoder, QueryDecoderLayer


@dataclass
class QueryCenterOutput:
    """Raw query predictions at the final and auxiliary decoder depths."""

    centers: torch.Tensor  # (B, Q, 2), pixel coordinates in [0, 59]
    color_logits: torch.Tensor  # (B, Q, 4)
    state_logits: torch.Tensor  # (B, Q, 3): valid, uncertain, background
    embeddings: torch.Tensor  # (B, Q, D)
    auxiliary: list["QueryCenterOutput"]


@dataclass
class PatternDotInferenceOutput:
    centers: Any
    colors: Any
    color_probs: Any
    scores: Any
    states: Any
    state_probs: Any
    query_indices: Any
    embeddings: Any

    def as_dict(self) -> dict[str, Any]:
        return {
            "centers": self.centers,
            "colors": self.colors,
            "color_probs": self.color_probs,
            "scores": self.scores,
            "states": self.states,
            "state_probs": self.state_probs,
            "query_indices": self.query_indices,
            "embeddings": self.embeddings,
        }


class QueryPatternDotCenterDetector(pl.LightningModule):
    """Lightweight CNN/query decoder with three parallel prediction heads."""

    # Fixed template order: 0=black, 1=pink, 2=yellow, 3=green.
    COLOR_NAMES = ("black", "pink", "yellow", "green")
    STATE_NAMES = ("valid", "uncertain", "background")

    def __init__(
        self,
        num_queries: int = 12,
        hidden_dim: int = 96,
        decoder_layers: int = 4,
        decoder_heads: int = 4,
        input_size: int = 60,
        learning_rate: float = 1e-3,
        min_learning_rate: float = 1e-5,
        warmup_epochs: int = 5,
        warmup_start_factor: float = 0.1,
        weight_decay: float = 1e-4,
        lambda_color: float = 1.0,
        lambda_state: float = 1.0,
        lambda_center: float = 5.0,
        lambda_duplicate: float = 1.0,
        state_valid_weight: float = 1.0,
        state_uncertain_weight: float = 1.5,
        state_background_weight: float = 0.5,
        uncertain_center_weight: float = 0.25,
        duplicate_radius_px: float = 3.0,
        duplicate_margin: float = 0.2,
        score_threshold: float = 0.50,
        valid_only_supervision: bool = False,
    ) -> None:
        super().__init__()
        if num_queries <= 0 or hidden_dim <= 1 or decoder_layers < 1 or input_size <= 0:
            raise ValueError("num_queries/hidden_dim/decoder_layers/input_size must be positive")
        if hidden_dim % decoder_heads or hidden_dim % 4:
            raise ValueError("hidden_dim must be divisible by both decoder_heads and 4")
        if learning_rate <= 0 or not 0 <= min_learning_rate < learning_rate:
            raise ValueError("learning_rate must be positive and min_learning_rate lie in [0, learning_rate)")
        if warmup_epochs < 0 or not 0 < warmup_start_factor <= 1:
            raise ValueError("warmup_epochs must be non-negative and warmup_start_factor lie in (0, 1]")
        if min(
            lambda_color, lambda_state, lambda_center, lambda_duplicate,
            state_valid_weight, state_uncertain_weight, state_background_weight,
        ) < 0:
            raise ValueError("loss and matching weights must be non-negative")
        if duplicate_radius_px <= 0 or duplicate_margin < 0:
            raise ValueError("duplicate radius must be positive and duplicate margin non-negative")
        if not 0.0 <= uncertain_center_weight <= 1.0:
            raise ValueError("uncertain_center_weight must lie in [0, 1]")
        self.num_queries = int(num_queries)
        self.hidden_dim = int(hidden_dim)
        self.input_size = int(input_size)
        self.valid_only_supervision = bool(valid_only_supervision)
        self.encoder = PixelEncoder(hidden_dim)
        self.pixel_projection = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.register_buffer(
            "memory_position_encoding",
            self._build_2d_sincos_position_encoding(input_size, input_size, hidden_dim),
            persistent=False,
        )
        self.query_embedding = nn.Embedding(num_queries, hidden_dim)
        self.decoder_layers = nn.ModuleList([QueryDecoderLayer(hidden_dim, decoder_heads) for _ in range(decoder_layers)])
        self.center_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2))
        self.color_head = nn.Linear(hidden_dim, len(self.COLOR_NAMES))
        self.state_head = nn.Linear(hidden_dim, len(self.STATE_NAMES))
        # Epoch-local validation statistics for the detector metric used to
        # choose checkpoints.  They intentionally use the same one-to-one
        # 2-pixel Hungarian rule as the formal center-only comparison.
        self._val_detection_tp = 0
        self._val_detection_fp = 0
        self._val_detection_fn = 0
        self._val_detection_errors: list[torch.Tensor] = []
        self.save_hyperparameters()

    @staticmethod
    def _build_2d_sincos_position_encoding(height: int, width: int, hidden_dim: int) -> torch.Tensor:
        """Return one fixed absolute (x, y) encoding for every spatial token."""
        quarter_dim = hidden_dim // 4
        frequencies = torch.exp(
            torch.arange(quarter_dim, dtype=torch.float32)
            * (-math.log(10000.0) / max(quarter_dim - 1, 1))
        )
        y, x = torch.meshgrid(
            torch.arange(height, dtype=torch.float32),
            torch.arange(width, dtype=torch.float32),
            indexing="ij",
        )
        x_angles = x.reshape(-1, 1) * frequencies
        y_angles = y.reshape(-1, 1) * frequencies
        return torch.cat(
            (x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()),
            dim=1,
        )

    def _decode_queries(self, images: torch.Tensor) -> list[torch.Tensor]:
        pixel_features = self.pixel_projection(self.encoder(images))
        memory = pixel_features.flatten(2).transpose(1, 2)
        position = self.memory_position_encoding.to(dtype=memory.dtype)
        if memory.shape[1:] != position.shape:
            raise RuntimeError(
                f"Position encoding shape {tuple(position.shape)} does not match memory {tuple(memory.shape[1:])}"
            )
        memory = memory + position.unsqueeze(0)
        queries = self.query_embedding.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
        history: list[torch.Tensor] = []
        for layer in self.decoder_layers:
            queries = layer(queries, memory)
            history.append(queries)
        return history

    def _head(self, queries: torch.Tensor) -> QueryCenterOutput:
        centers = self.center_head(queries).sigmoid() * float(self.input_size - 1)
        return QueryCenterOutput(
            centers=centers,
            color_logits=self.color_head(queries),
            state_logits=self.state_head(queries),
            embeddings=queries,
            auxiliary=[],
        )

    def forward(self, images: torch.Tensor) -> QueryCenterOutput:
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, self.input_size, self.input_size):
            raise ValueError(f"Expected Bx3x{self.input_size}x{self.input_size}, got {tuple(images.shape)}")
        history = self._decode_queries(images)
        output = self._head(history[-1])
        output.auxiliary = [self._head(queries) for queries in history[:-1]]
        return output

    def _center_cost(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.cdist(predicted, target, p=1) / float(self.input_size - 1)

    def _match(self, output: QueryCenterOutput, target: dict[str, torch.Tensor], image_index: int) -> tuple[Any, Any]:
        all_states = target["states"].to(output.centers.device, dtype=torch.long)
        centers = target["centers"].to(output.centers.device, dtype=torch.float32)
        colors = target["colors"].to(output.centers.device, dtype=torch.long)
        count = int(centers.shape[0])
        if count == 0:
            return [], []
        color_prob = output.color_logits[image_index].softmax(-1)
        state_prob = output.state_logits[image_index].softmax(-1)
        valid_columns = all_states == 0
        safe_colors = colors.clamp_min(0)
        color_cost = -color_prob[:, safe_colors]
        color_cost[:, ~valid_columns] = 0.0
        state_cost = -state_prob[:, all_states]
        raw_center_cost = self._center_cost(output.centers[image_index], centers)
        total = (
            float(self.hparams.lambda_center) * raw_center_cost
            + float(self.hparams.lambda_color) * color_cost
            + float(self.hparams.lambda_state) * state_cost
        )
        rows, cols = linear_sum_assignment(total.detach().cpu().numpy())
        return rows.tolist(), cols.tolist()

    def _duplicate_loss(
        self,
        output: QueryCenterOutput,
        target: dict[str, torch.Tensor],
        image_index: int,
        rows: torch.Tensor,
        cols: torch.Tensor,
    ) -> torch.Tensor:
        """Rank each matched winner above nearby same-color unmatched queries.

        Spatial/color candidate selection, spatial weights, and color scores
        are detached so this term only changes state confidence competition.
        Queries matched to another ground truth are never treated as duplicates.
        """
        zero = output.state_logits[image_index].sum() * 0.0
        if rows.numel() == 0 or rows.numel() >= self.num_queries:
            return zero

        device = output.centers.device
        matched_mask = torch.zeros(self.num_queries, dtype=torch.bool, device=device)
        matched_mask[rows] = True
        unmatched = torch.where(~matched_mask)[0]
        target_states = target["states"].to(device, dtype=torch.long)[cols]
        valid = target_states == 0
        if not bool(valid.any()):
            return zero

        winner_rows = rows[valid]
        winner_cols = cols[valid]
        target_centers = target["centers"].to(device, dtype=torch.float32)[winner_cols]
        target_colors = target["colors"].to(device, dtype=torch.long)[winner_cols]
        state_prob = output.state_logits[image_index].softmax(-1)
        color_prob = output.color_logits[image_index].softmax(-1)
        unmatched_colors = color_prob[unmatched].detach().argmax(-1)
        unmatched_centers = output.centers[image_index, unmatched]
        penalties: list[torch.Tensor] = []
        radius = float(self.hparams.duplicate_radius_px)
        margin = float(self.hparams.duplicate_margin)

        for winner_row, target_center, target_color in zip(winner_rows, target_centers, target_colors):
            distance = torch.linalg.vector_norm(unmatched_centers - target_center, dim=-1)
            candidate = (distance.detach() <= radius) & (unmatched_colors == target_color)
            if not bool(candidate.any()):
                continue
            trailing_rows = unmatched[candidate]
            winner_score = state_prob[winner_row, 0] * color_prob[winner_row, target_color].detach()
            trailing_scores = (
                state_prob[trailing_rows, 0]
                * color_prob[trailing_rows, target_color].detach()
            )
            spatial_weight = torch.exp(
                -distance[candidate].detach().square() / (2.0 * radius * radius)
            )
            penalties.append(spatial_weight * F.relu(margin + trailing_scores - winner_score))

        if not penalties:
            return zero
        return torch.cat(penalties).mean()

    def _prediction_loss_and_components(
        self,
        output: QueryCenterOutput,
        targets: list[dict[str, torch.Tensor]],
        matches: list[tuple[list[int], list[int]]],
        include_duplicate: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        losses: list[torch.Tensor] = []
        zero = output.centers.sum() * 0.0
        component_values: dict[str, list[torch.Tensor]] = {
            "color_loss": [],
            "center_loss": [],
            "state_loss": [],
            "duplicate_loss": [],
        }
        for image_index, target in enumerate(targets):
            row_list, col_list = matches[image_index]
            query_state_targets = output.state_logits.new_zeros((self.num_queries, len(self.STATE_NAMES)))
            query_state_targets[:, 2] = 1.0
            row_tensor = torch.as_tensor(row_list, dtype=torch.long, device=output.centers.device)
            col_tensor = torch.as_tensor(col_list, dtype=torch.long, device=output.centers.device)
            duplicate_loss = zero
            if row_list:
                matched_states = target["states"].to(output.centers.device)[col_tensor]
                valid = matched_states == 0
                uncertain = matched_states == 1
                if bool(uncertain.any()):
                    uncertain_rows = row_tensor[uncertain]
                    query_state_targets[uncertain_rows, 2] = 0.0
                    query_state_targets[uncertain_rows, 1] = 1.0
                if bool(valid.any()):
                    valid_rows = row_tensor[valid]
                    query_state_targets[valid_rows, 2] = 0.0
                    query_state_targets[valid_rows, 0] = 1.0
                    colors = target["colors"].to(output.centers.device)[col_tensor[valid]]
                    color_loss = F.cross_entropy(
                        output.color_logits[image_index, valid_rows], colors, reduction="none",
                    ).mean()
                    component_values["color_loss"].append(color_loss)
                    losses.append(float(self.hparams.lambda_color) * color_loss)
                center_loss = self._center_loss(output, target, image_index, row_tensor, col_tensor)
                component_values["center_loss"].append(center_loss)
                losses.append(float(self.hparams.lambda_center) * center_loss)
                if include_duplicate:
                    duplicate_loss = self._duplicate_loss(output, target, image_index, row_tensor, col_tensor)
            state_weights = output.state_logits.new_tensor([
                self.hparams.state_valid_weight,
                self.hparams.state_uncertain_weight,
                self.hparams.state_background_weight,
            ])
            state_log_prob = output.state_logits[image_index].log_softmax(-1)
            state_loss = -(query_state_targets * state_weights * state_log_prob).sum(-1)
            state_normalizer = (query_state_targets * state_weights).sum().clamp_min(1e-8)
            state_loss = state_loss.sum() / state_normalizer
            component_values["state_loss"].append(state_loss)
            component_values["duplicate_loss"].append(duplicate_loss)
            losses.append(
                float(self.hparams.lambda_state) * state_loss
                + float(self.hparams.lambda_duplicate) * duplicate_loss
            )
        components = {
            name: torch.stack(values).mean() if values else zero
            for name, values in component_values.items()
        }
        return (torch.stack(losses).mean() if losses else zero), components

    def _prediction_loss(
        self,
        output: QueryCenterOutput,
        targets: list[dict[str, torch.Tensor]],
        matches: list[tuple[list[int], list[int]]],
        include_duplicate: bool = True,
    ) -> torch.Tensor:
        return self._prediction_loss_and_components(
            output, targets, matches, include_duplicate=include_duplicate,
        )[0]

    def _center_loss(self, output: QueryCenterOutput, target: dict[str, torch.Tensor], image_index: int, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        states = target["states"].to(output.centers.device, dtype=torch.long)[cols]
        strong = states == 0
        weak = states == 1
        supervised = strong | weak
        if not bool(supervised.any()):
            return output.centers[image_index, rows].sum() * 0.0
        predicted = output.centers[image_index, rows][supervised]
        expected = target["centers"].to(output.centers.device, dtype=torch.float32)[cols][supervised]
        instance_weights = output.centers.new_ones(predicted.shape[0])
        instance_weights[weak[supervised]] = float(self.hparams.uncertain_center_weight)
        # Normalized L1 retains a constant localization gradient. SmoothL1 on
        # normalized coordinates made ordinary pixel errors almost quadratic
        # zero-gradient terms compared with the state and color CE losses.
        scale = float(self.input_size - 1)
        per_instance = F.l1_loss(predicted / scale, expected / scale, reduction="none").mean(dim=1)
        return (per_instance * instance_weights).sum() / float(predicted.shape[0])

    @torch.no_grad()
    def _center_mae_px(
        self,
        output: QueryCenterOutput,
        targets: list[dict[str, torch.Tensor]],
        matches: list[tuple[list[int], list[int]]],
    ) -> torch.Tensor:
        """Final-layer Euclidean center MAE over strong and weak center targets."""
        errors: list[torch.Tensor] = []
        for image_index, target in enumerate(targets):
            row_list, col_list = matches[image_index]
            if not row_list:
                continue
            rows = torch.as_tensor(row_list, dtype=torch.long, device=output.centers.device)
            cols = torch.as_tensor(col_list, dtype=torch.long, device=output.centers.device)
            states = target["states"].to(output.centers.device, dtype=torch.long)[cols]
            supervised = (states == 0) | (states == 1)
            if not bool(supervised.any()):
                continue
            predicted = output.centers[image_index, rows][supervised]
            expected = target["centers"].to(output.centers.device, dtype=torch.float32)[cols][supervised]
            errors.append(torch.linalg.vector_norm(predicted - expected, dim=-1))
        return torch.cat(errors).mean() if errors else output.centers.sum() * 0.0

    def loss_and_metrics_for_batch(
        self,
        output: QueryCenterOutput,
        targets: list[dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        supervision_targets = self._supervision_targets(targets)
        final_matches = [self._match(output, target, index) for index, target in enumerate(supervision_targets)]
        final_result = self._prediction_loss_and_components(
            output, supervision_targets, final_matches, include_duplicate=True,
        )
        auxiliary_results = []
        for auxiliary in output.auxiliary:
            auxiliary_matches = [
                self._match(auxiliary, target, index)
                for index, target in enumerate(supervision_targets)
            ]
            auxiliary_results.append(
                self._prediction_loss_and_components(
                    auxiliary, supervision_targets, auxiliary_matches, include_duplicate=False,
                )
            )
        depth_results = [final_result] + auxiliary_results
        query_loss = torch.stack([result[0] for result in depth_results]).mean()
        metrics = {
            name: torch.stack([result[1][name] for result in depth_results]).mean()
            for name in ("color_loss", "center_loss", "state_loss")
        }
        metrics["duplicate_loss"] = final_result[1]["duplicate_loss"]
        metrics["center_mae_px"] = self._center_mae_px(output, supervision_targets, final_matches)
        metrics["query_loss"] = query_loss
        return query_loss, metrics

    def _supervision_targets(
        self,
        targets: list[dict[str, torch.Tensor]],
    ) -> list[dict[str, torch.Tensor]]:
        """Optionally hide uncertain annotations from every query-loss term.

        This is the valid-only Ours control: it gives the query detector the
        same positive point labels as the three centre-only baselines.  The
        original records remain untouched for formal valid-only validation.
        """
        if not self.valid_only_supervision:
            return targets
        filtered_targets: list[dict[str, torch.Tensor]] = []
        for target in targets:
            valid = target["states"] == 0
            filtered = dict(target)
            for key in ("centers", "colors", "states"):
                filtered[key] = target[key][valid]
            filtered_targets.append(filtered)
        return filtered_targets

    def loss_for_batch(self, output: QueryCenterOutput, targets: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        return self.loss_and_metrics_for_batch(output, targets)[0]

    def _log_batch_metrics(
        self,
        prefix: str,
        loss: torch.Tensor,
        metrics: dict[str, torch.Tensor],
        batch_size: int,
        on_step: bool,
    ) -> None:
        self.log(
            f"{prefix}_loss", loss, on_step=on_step, on_epoch=True,
            prog_bar=True, batch_size=batch_size,
        )
        for name, value in metrics.items():
            self.log(
                f"{prefix}_{name}", value, on_step=on_step, on_epoch=True,
                prog_bar=False, batch_size=batch_size,
            )

    def training_step(self, batch: list[dict[str, Any]], batch_idx: int) -> torch.Tensor:
        output = self(torch.stack([item["image"] for item in batch]))
        loss, metrics = self.loss_and_metrics_for_batch(output, batch)
        self._log_batch_metrics("train", loss, metrics, len(batch), on_step=True)
        return loss

    def validation_step(self, batch: list[dict[str, Any]], batch_idx: int) -> torch.Tensor:
        output = self(torch.stack([item["image"] for item in batch]))
        loss, metrics = self.loss_and_metrics_for_batch(output, batch)
        self._log_batch_metrics("val", loss, metrics, len(batch), on_step=False)
        self._accumulate_validation_detection_metrics(output, batch)
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_detection_tp = 0
        self._val_detection_fp = 0
        self._val_detection_fn = 0
        self._val_detection_errors = []

    @torch.no_grad()
    def _accumulate_validation_detection_metrics(
        self,
        output: QueryCenterOutput,
        targets: list[dict[str, Any]],
    ) -> None:
        """Accumulate formal valid-centre F1@2px statistics for one batch."""
        threshold = float(self.hparams.score_threshold)
        state_probs = output.state_logits.softmax(-1)
        predicted_states = state_probs.argmax(-1)
        predicted_scores = state_probs.gather(2, predicted_states[..., None]).squeeze(-1)
        for image_index, target in enumerate(targets):
            # Formal center-only validation contains valid GT only.  Uncertain
            # remains available from full inference but is excluded here.
            keep = (predicted_states[image_index] == 0) & (predicted_scores[image_index] > threshold)
            prediction = output.centers[image_index, keep].detach().cpu().numpy()
            states = target["states"].detach().cpu().numpy()
            ground_truth = target["centers"].detach().cpu().numpy()[states == 0]
            if len(prediction) == 0 or len(ground_truth) == 0:
                self._val_detection_fp += len(prediction)
                self._val_detection_fn += len(ground_truth)
                continue
            distances = np.linalg.norm(prediction[:, None, :] - ground_truth[None, :, :], axis=-1)
            rows, columns = linear_sum_assignment(distances)
            errors = distances[rows, columns]
            matched = errors <= 2.0
            self._val_detection_tp += int(matched.sum())
            self._val_detection_fp += len(prediction) - int(matched.sum())
            self._val_detection_fn += len(ground_truth) - int(matched.sum())
            if bool(matched.any()):
                self._val_detection_errors.append(torch.from_numpy(errors[matched].astype(np.float32, copy=False)))

    def on_validation_epoch_end(self) -> None:
        precision = self._val_detection_tp / (self._val_detection_tp + self._val_detection_fp) if self._val_detection_tp + self._val_detection_fp else 0.0
        recall = self._val_detection_tp / (self._val_detection_tp + self._val_detection_fn) if self._val_detection_tp + self._val_detection_fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        mce = torch.cat(self._val_detection_errors).mean().to(self.device) if self._val_detection_errors else torch.tensor(float("inf"), device=self.device)
        self.log("val_precision_at_2px", precision, on_step=False, on_epoch=True, prog_bar=False)
        self.log("val_recall_at_2px", recall, on_step=False, on_epoch=True, prog_bar=False)
        self.log("val_f1_at_2px", f1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_mce_px", mce, on_step=False, on_epoch=True, prog_bar=False)

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(self.hparams.learning_rate),
            weight_decay=float(self.hparams.weight_decay),
        )
        total_epochs = int(self.trainer.max_epochs)
        warmup_epochs = int(self.hparams.warmup_epochs)
        if warmup_epochs >= total_epochs:
            raise ValueError("warmup_epochs must be smaller than Trainer.max_epochs")
        cosine_epochs = total_epochs - warmup_epochs
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=float(self.hparams.min_learning_rate),
        )
        if warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=float(self.hparams.warmup_start_factor),
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = cosine
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    @torch.inference_mode()
    def inference(
        self,
        output: QueryCenterOutput,
        image_index: int = 0,
        score_threshold: float | None = None,
    ) -> PatternDotInferenceOutput:
        if not 0 <= image_index < output.centers.shape[0]:
            raise IndexError("image_index out of range")
        color_probs = output.color_logits[image_index].softmax(-1)
        state_probs = output.state_logits[image_index].softmax(-1)
        colors = color_probs.argmax(-1)
        states = state_probs.argmax(-1)
        scores = state_probs.gather(1, states[:, None]).squeeze(1)
        threshold = float(self.hparams.score_threshold) if score_threshold is None else float(score_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("score_threshold must lie in [0, 1]")
        keep = (states != 2) & (scores > threshold)
        indices = torch.where(keep)[0]
        output_colors = colors[indices]
        output_colors[states[indices] == 1] = -1
        state_names = np.asarray(self.STATE_NAMES, dtype=object)
        return PatternDotInferenceOutput(
            centers=output.centers[image_index, indices].cpu().numpy().astype("float32"),
            colors=output_colors.cpu().numpy().astype("int64"),
            color_probs=color_probs[indices].cpu().numpy().astype("float32"),
            scores=scores[indices].cpu().numpy().astype("float32"),
            states=state_names[states[indices].cpu().numpy()],
            state_probs=state_probs[indices].cpu().numpy().astype("float32"),
            query_indices=indices.cpu().numpy().astype("int64"),
            embeddings=output.embeddings[image_index, indices].cpu().numpy().astype("float32"),
        )


def load_query_pattern_dot_checkpoint(checkpoint_path: str | os.PathLike[str], device: torch.device | str = "cpu") -> QueryPatternDotCenterDetector:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    valid_parameters = set(inspect.signature(QueryPatternDotCenterDetector.__init__).parameters)
    hparams = {
        name: value
        for name, value in dict(checkpoint.get("hyper_parameters", {})).items()
        if name in valid_parameters
    }
    model = QueryPatternDotCenterDetector(**hparams)
    incompatible = model.load_state_dict(checkpoint["state_dict"], strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(f"Checkpoint is incompatible with QueryPatternDotCenterDetector: {incompatible.missing_keys}")
    return model.to(device).eval()


__all__ = ["PatternDotInferenceOutput", "QueryCenterOutput", "QueryPatternDotCenterDetector", "load_query_pattern_dot_checkpoint"]
