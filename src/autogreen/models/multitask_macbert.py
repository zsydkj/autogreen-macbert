from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


@dataclass
class MultiTaskOutput:
    loss: torch.Tensor | None
    main_logits: torch.Tensor
    mixed_logits: torch.Tensor
    action_logits: torch.Tensor


class AutoGreenMacBERT(nn.Module):
    """MacBERT-based multi-task classifier for green strategic orientation.

    Heads:
    - main classifier: non-green / symbolic green / substantive green
    - mixed flag: whether symbolic expression and substantive action coexist
    - action elements: nine multi-label green action dimensions
    """

    def __init__(
        self,
        model_name_or_path: str = "hfl/chinese-macbert-base",
        num_main_labels: int = 3,
        num_action_labels: int = 9,
        dropout: float = 0.1,
        lambda_mixed: float = 0.3,
        lambda_action: float = 0.5,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.encoder_config = AutoConfig.from_pretrained(model_name_or_path)
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden = self.encoder_config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.main_head = nn.Linear(hidden, num_main_labels)
        self.mixed_head = nn.Linear(hidden, 1)
        self.action_head = nn.Linear(hidden, num_action_labels)

        self.lambda_mixed = lambda_mixed
        self.lambda_action = lambda_action
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        main_labels: torch.Tensor | None = None,
        mixed_labels: torch.Tensor | None = None,
        action_labels: torch.Tensor | None = None,
    ) -> MultiTaskOutput:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)
        pooled = outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)

        main_logits = self.main_head(pooled)
        mixed_logits = self.mixed_head(pooled).squeeze(-1)
        action_logits = self.action_head(pooled)

        loss = None
        if main_labels is not None:
            main_loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)
            mixed_loss_fn = nn.BCEWithLogitsLoss()
            action_loss_fn = nn.BCEWithLogitsLoss()

            main_loss = main_loss_fn(main_logits, main_labels)
            mixed_loss = mixed_loss_fn(mixed_logits, mixed_labels.float())
            action_loss = action_loss_fn(action_logits, action_labels.float())
            loss = main_loss + self.lambda_mixed * mixed_loss + self.lambda_action * action_loss

        return MultiTaskOutput(
            loss=loss,
            main_logits=main_logits,
            mixed_logits=mixed_logits,
            action_logits=action_logits,
        )

    def save(self, output_dir: str) -> None:
        """Save encoder and heads. Tokenizer should be saved separately."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
        self.encoder_config.save_pretrained(output_dir)

    @classmethod
    def load(cls, model_dir: str, **kwargs) -> "AutoGreenMacBERT":
        model = cls(model_name_or_path=model_dir, **kwargs)
        state = torch.load(f"{model_dir}/pytorch_model.bin", map_location="cpu")
        model.load_state_dict(state)
        return model
