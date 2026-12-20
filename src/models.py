"""Classifier architectures shared by training and lightweight inference."""

import torch
from torch import nn
from torchvision import models

INFERENCE_RUNTIME_VERSION = 3


def build_model(model_name: str, pretrained: bool = True, num_classes: int = 1) -> nn.Module:
    if model_name.lower() == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name.lower() == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        return model
    raise ValueError(f"Unknown architecture: {model_name}. Choose resnet50 or convnext_tiny.")


class ProbabilityEnsemble(nn.Module):
    """Combine calibrated binary scores and return one logit for existing APIs."""

    def __init__(self, members, weights, temperatures, fusion_temperature=1.0, fusion_bias=0.0):
        super().__init__()
        if not members or len(members) != len(weights) or len(members) != len(temperatures):
            raise ValueError("Each ensemble member needs one weight and one temperature.")
        self.members = nn.ModuleList(members)
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))
        self.register_buffer("temperatures", torch.as_tensor(temperatures, dtype=torch.float32))
        self.register_buffer("fusion_temperature", torch.tensor(float(fusion_temperature)))
        self.register_buffer("fusion_bias", torch.tensor(float(fusion_bias)))
        self.validate_configuration()

    def validate_configuration(self):
        if (not torch.isfinite(self.weights).all() or (self.weights < 0).any() or
                not torch.isclose(self.weights.sum(), self.weights.new_tensor(1.0), atol=1e-5)):
            raise ValueError("Ensemble weights must be finite, nonnegative, and sum to one.")
        if not torch.isfinite(self.temperatures).all() or (self.temperatures <= 0).any():
            raise ValueError("Ensemble member temperatures must be finite and positive.")
        if not torch.isfinite(self.fusion_temperature) or self.fusion_temperature <= 0 or not torch.isfinite(self.fusion_bias):
            raise ValueError("Fusion calibration must have a positive temperature and finite bias.")

    @property
    def explanation_model(self):
        return self.members[int(self.weights.argmax())]

    def forward(self, batch):
        # Explicit FP32 score arithmetic prevents BF16 saturation creating an
        # infinite logit; member feature computations may still use autocast.
        score = sum(weight * torch.sigmoid(member(batch).float() / temperature)
                    for member, weight, temperature in zip(self.members, self.weights, self.temperatures))
        return torch.logit(score.clamp(1e-6, 1 - 1e-6)) / self.fusion_temperature + self.fusion_bias
