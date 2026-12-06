# SPDX-License-Identifier: Apache-2.0
"""Capture fixed-shape Awaken encoder batches over independent session slots."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from awaken_chat.frame import (
    EAR_ATTN_WINDOW,
    EAR_POS_PERIOD,
    EAR_TOKENS_PER_FRAME,
    MEL_BINS,
    MEL_PER_FRAME,
)
from awaken_chat.models.ear import CONV_WAIT_COLS, CausalAudioEncoder
from streaming_encoder import CONV_HISTORY_COLUMNS

WINDOW_COLUMNS = CONV_HISTORY_COLUMNS + MEL_PER_FRAME + CONV_WAIT_COLS


class MelWindowCollector:
    """Keep the microphone frontend on the CPU and return one Mel window per frame."""

    def step(self, mel: torch.Tensor, frame: int) -> torch.Tensor:
        first_column = frame * MEL_PER_FRAME
        assert mel.shape[1] >= first_column + MEL_PER_FRAME + CONV_WAIT_COLS
        window = mel[
            :,
            max(0, first_column - CONV_HISTORY_COLUMNS) : first_column
            + MEL_PER_FRAME
            + CONV_WAIT_COLS,
        ]
        if frame == 0:
            return F.pad(window, (CONV_HISTORY_COLUMNS, 0))
        else:
            return window


@dataclass(kw_only=True)
class EncoderGraph:
    mel: torch.Tensor
    slots: torch.Tensor
    frames: torch.Tensor
    output: torch.Tensor
    graph: torch.cuda.CUDAGraph


class EncoderGraphs:
    def __init__(
        self, tower: CausalAudioEncoder, capacity: int, *, capture: bool = True
    ) -> None:
        self.tower = tower
        attention = tower.layers[0].self_attn
        self.heads = attention.num_heads
        shape = (
            len(tower.layers),
            capacity,
            EAR_ATTN_WINDOW,
            self.heads,
            attention.head_dim,
        )
        self.keys = torch.zeros(shape, device=tower.device, dtype=tower.dtype)
        self.values = torch.zeros_like(self.keys)
        self.positions = torch.arange(EAR_TOKENS_PER_FRAME, device=tower.device)
        self.history_positions = torch.arange(
            -EAR_ATTN_WINDOW, EAR_TOKENS_PER_FRAME, device=tower.device
        )
        self.convolution_positions = torch.arange(WINDOW_COLUMNS, device=tower.device)
        self.graphs: dict[int, EncoderGraph] = {}
        if not capture:
            return
        else:
            pass
        stream = torch.cuda.Stream(device=tower.device)
        current = torch.cuda.current_stream(tower.device)
        for batch_size in range(capacity, 0, -1):
            mel = torch.zeros(
                (batch_size, MEL_BINS, WINDOW_COLUMNS),
                device=tower.device,
                dtype=tower.dtype,
            )
            slots = torch.arange(batch_size, device=tower.device)
            frames = torch.zeros_like(slots)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.encode(mel, slots, frames)
            current.wait_stream(stream)
            current.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.encode(mel, slots, frames)
            current.wait_stream(stream)
            self.graphs[batch_size] = EncoderGraph(
                mel=mel, slots=slots, frames=frames, output=output, graph=graph
            )

    def encode(
        self, mel: torch.Tensor, slots: torch.Tensor, frames: torch.Tensor
    ) -> torch.Tensor:
        tower = self.tower
        hidden = F.gelu(tower.conv1(mel))
        # note (wirybeaver): Conv2 sees padding zeros before Conv1's first output.
        left_padding = (frames[:, None] == 0) & (
            self.convolution_positions < CONV_HISTORY_COLUMNS
        )
        hidden = hidden.masked_fill(left_padding[:, None], 0)
        convolution_offset = CONV_HISTORY_COLUMNS // tower.conv2.stride[0]
        hidden = F.gelu(tower.conv2(hidden)).transpose(1, 2)[
            :, convolution_offset : convolution_offset + EAR_TOKENS_PER_FRAME
        ]
        absolute = frames[:, None] * EAR_TOKENS_PER_FRAME
        hidden = hidden + tower.positional_embedding(
            (absolute + self.positions) % EAR_POS_PERIOD
        ).to(hidden.dtype)
        keys_available = self.history_positions + absolute >= 0
        offset = self.history_positions - self.positions[:, None]
        mask = keys_available[:, None, :] & (offset <= 0) & (offset >= -EAR_ATTN_WINDOW)
        for index, layer in enumerate(tower.layers):
            normalized = layer.self_attn_layer_norm(hidden)
            query, keys, values = layer.self_attn.qkv(normalized.flatten(0, 1))
            query = query.reshape(*hidden.shape[:2], self.heads, -1)
            keys = torch.cat(
                (self.keys[index].index_select(0, slots), keys.reshape_as(query)), dim=1
            )
            values = torch.cat(
                (self.values[index].index_select(0, slots), values.reshape_as(query)),
                dim=1,
            )
            scores = (
                torch.einsum("blhd,bshd->bhls", query.float(), keys.float())
                * layer.self_attn.scaling
            )
            scores = scores.masked_fill(~mask[:, None], float("-inf"))
            attended = torch.einsum(
                "bhls,bshd->blhd", scores.softmax(-1), values.float()
            )
            self.keys[index].index_copy_(0, slots, keys[:, -EAR_ATTN_WINDOW:])
            self.values[index].index_copy_(0, slots, values[:, -EAR_ATTN_WINDOW:])
            hidden = hidden + layer.self_attn.out_proj(
                attended.flatten(2).to(hidden.dtype)
            )
            hidden = hidden + layer.mlp(hidden)
        features = tower.head(hidden.flatten(0, 1))
        return features.reshape(hidden.shape[0], -1, features.shape[-1])

    def step(
        self, windows: list[torch.Tensor], slots: list[int], frames: list[int]
    ) -> list[torch.Tensor]:
        batch = self.graphs.get(len(windows))
        if batch is None:
            device = self.tower.device
            return list(
                self.encode(
                    torch.stack(windows).to(device, self.tower.dtype),
                    torch.tensor(slots, device=device),
                    torch.tensor(frames, device=device),
                )
            )
        else:
            batch.mel.copy_(torch.stack(windows))
            batch.slots.copy_(torch.tensor(slots))
            batch.frames.copy_(torch.tensor(frames))
            batch.graph.replay()
            return list(batch.output.clone())
