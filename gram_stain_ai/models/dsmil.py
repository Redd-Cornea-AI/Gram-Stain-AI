"""Dual-stream multiple instance learning modules.

The DSMIL components are adapted from the public implementation by Li, Li, and
Eliceiri under the MIT license. This module keeps the architecture small and
framework-agnostic so it can be used with any precomputed tile feature matrix.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class FCLayer(nn.Module):
    """Instance-level classifier over precomputed feature vectors."""

    def __init__(self, in_size: int, out_size: int = 1) -> None:
        super().__init__()
        self.fc = nn.Linear(in_size, out_size)

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return feats, self.fc(feats)


class IClassifier(nn.Module):
    """Feature extractor plus instance classifier.

    This class is useful when extracting features directly from tiles. For MIL
    training on already-computed features, use :class:`FCLayer`.
    """

    def __init__(self, feature_extractor: nn.Module, feature_size: int, output_class: int) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor
        self.fc = nn.Linear(feature_size, output_class)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.feature_extractor(x)
        feats = feats.view(feats.shape[0], -1)
        return feats, self.fc(feats)


class BClassifier(nn.Module):
    """Attention-based bag classifier from DSMIL."""

    def __init__(
        self,
        input_size: int,
        output_class: int,
        dropout_v: float = 0.0,
        nonlinear: bool = True,
        passing_v: bool = False,
    ) -> None:
        super().__init__()
        if nonlinear:
            self.q = nn.Sequential(nn.Linear(input_size, 128), nn.ReLU(), nn.Linear(128, 128), nn.Tanh())
        else:
            self.q = nn.Linear(input_size, 128)

        if passing_v:
            self.v = nn.Sequential(nn.Dropout(dropout_v), nn.Linear(input_size, input_size), nn.ReLU())
        else:
            self.v = nn.Identity()

        self.fcc = nn.Conv1d(output_class, output_class, kernel_size=input_size)

    def forward(self, feats: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if feats.ndim != 2:
            raise ValueError(f"Expected features shaped [instances, features], got {tuple(feats.shape)}")
        if feats.shape[0] == 0:
            raise ValueError("Cannot classify an empty bag.")

        value = self.v(feats)
        query = self.q(feats).view(feats.shape[0], -1)

        _, max_indices = torch.sort(c, dim=0, descending=True)
        critical_feats = torch.index_select(feats, dim=0, index=max_indices[0, :])
        critical_query = self.q(critical_feats)

        attention = torch.mm(query, critical_query.transpose(0, 1))
        attention = F.softmax(attention / math.sqrt(query.shape[1]), dim=0)
        bag_repr = torch.mm(attention.transpose(0, 1), value)

        bag_repr = bag_repr.view(1, bag_repr.shape[0], bag_repr.shape[1])
        bag_logits = self.fcc(bag_repr).view(1, -1)
        return bag_logits, attention, bag_repr


class MILNet(nn.Module):
    """DSMIL network over a bag of feature vectors."""

    def __init__(self, i_classifier: nn.Module, b_classifier: BClassifier) -> None:
        super().__init__()
        self.i_classifier = i_classifier
        self.b_classifier = b_classifier

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, instance_logits = self.i_classifier(x)
        bag_logits, attention, bag_repr = self.b_classifier(feats, instance_logits)
        return instance_logits, bag_logits, attention, bag_repr


def build_mil_model(
    feature_size: int,
    num_classes: int = 1,
    dropout_node: float = 0.0,
    nonlinear: bool = True,
    passing_v: bool = False,
) -> MILNet:
    """Build a DSMIL model for precomputed feature bags."""

    i_classifier = FCLayer(feature_size, num_classes)
    b_classifier = BClassifier(
        input_size=feature_size,
        output_class=num_classes,
        dropout_v=dropout_node,
        nonlinear=nonlinear,
        passing_v=passing_v,
    )
    return MILNet(i_classifier, b_classifier)
