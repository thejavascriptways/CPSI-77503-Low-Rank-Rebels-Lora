import math
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification

class LoRALinear(nn.Module):
    """Exact reproduction of Section 4.1 Equation (3): h = W_0 x + (alpha / r) * B A x"""
    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.1):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(p=dropout)

        # Freeze pre-trained weight W_0
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # Paper initialization: Gaussian/Kaiming for A, exact zeros for B
        self.lora_A = nn.Parameter(torch.empty((r, base_layer.in_features)))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, r)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = (self.dropout(x) @ self.lora_A.transpose(0, 1)) @ self.lora_B.transpose(0, 1)
        return base_out + (lora_out * self.scaling)


def build_roberta_model(mode: str = "lora", r: int = 8, alpha: int = 16, targets=("query", "value")):
    model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2)
    if mode == "ft":
        return model

    # 1. Freeze all 125M base parameters
    for param in model.parameters():
        param.requires_grad = False

    # 2. Inject LoRA into all 12 RoBERTa Encoder Self-Attention layers (W_q, W_v)
    for layer in model.roberta.encoder.layer:
        self_attn = layer.attention.self
        for proj_name in targets:
            orig_linear = getattr(self_attn, proj_name)
            setattr(self_attn, proj_name, LoRALinear(orig_linear, r=r, alpha=alpha))

    # 3. Unfreeze the top RobertaClassificationHead (<s> token pooler)
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    lora_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n)
    cls_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "classifier" in n)
    all_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "lora_only": lora_params, "classifier": cls_params, "all_trainable": all_trainable}
