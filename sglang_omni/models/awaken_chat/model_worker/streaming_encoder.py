# SPDX-License-Identifier: Apache-2.0
"""Bound the work of each Awaken microphone frame."""

import torch
import torch.nn.functional as F
from awaken_chat.frame import EAR_POS_PERIOD, EAR_TOKENS_PER_FRAME, MEL_PER_FRAME
from awaken_chat.models.ear import (
    CONV_WAIT_COLS,
    CausalAudioEncoder,
    IncrementalTower,
    StreamingEar,
)
from transformers import WhisperFeatureExtractor

# Two kernel-3 convolutions need two Mel columns on either side of the center.
CONV_HISTORY_COLUMNS = 2


class WindowedTower(IncrementalTower):
    def step(self, mel: torch.Tensor, frame: int) -> torch.Tensor:
        assert frame == self.frames_done
        tower = self.tower
        first_column = frame * MEL_PER_FRAME
        end_column = min(mel.shape[1], first_column + MEL_PER_FRAME + CONV_WAIT_COLS)
        assert end_column >= first_column + MEL_PER_FRAME
        start_column = max(0, first_column - CONV_HISTORY_COLUMNS)
        window = mel[None, :, start_column:end_column].to(self.device, self.dtype)
        hidden = F.gelu(tower.conv2(F.gelu(tower.conv1(window)))).transpose(1, 2)
        output_start = (first_column - start_column) // tower.conv2.stride[0]
        first_token = frame * EAR_TOKENS_PER_FRAME
        positions = torch.arange(
            first_token, first_token + EAR_TOKENS_PER_FRAME, device=self.device
        )
        hidden = hidden[0, output_start : output_start + EAR_TOKENS_PER_FRAME]
        hidden = hidden + tower.positional_embedding(positions % EAR_POS_PERIOD).to(
            self.dtype
        )
        for index, layer in enumerate(tower.layers):
            hidden = hidden + self._attend(
                index, layer.self_attn_layer_norm(hidden), first_token
            )
            hidden = hidden + layer.mlp(hidden)
        self.frames_done += 1
        return tower.head(hidden)


class WindowedStreamingEar(StreamingEar):
    def __init__(
        self, tower: CausalAudioEncoder, feature_extractor: WhisperFeatureExtractor
    ) -> None:
        super().__init__(tower, feature_extractor)
        self.tower = WindowedTower(tower)
