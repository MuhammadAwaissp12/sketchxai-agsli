"""
sketch_transformer.py — Standalone, version-proof, DataParallel-ready

Fixes vs previous version:
1. Dynamic batch size — self.batch_size removed from reconstruct_batch,
   actual batch size inferred at runtime from stroke_number length.
   This fixes the validation crash (last batch < batch_size) and
   makes DataParallel work correctly (each GPU gets a sub-batch).
2. DataParallel compatible — no hardcoded batch size anywhere.
3. No HuggingFace transformers internal API dependency.
"""

import math
import os
import json
import warnings

import numpy as np
import torch
from torch import nn


# ════════════════════════════════════════════════════════════════════════
# Config
# ════════════════════════════════════════════════════════════════════════

class SketchViTConfig:
    def __init__(self, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                 intermediate_size=3072, hidden_dropout_prob=0.0,
                 attention_probs_dropout_prob=0.0, layer_norm_eps=1e-12, **kwargs):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.layer_norm_eps = layer_norm_eps
        for k, v in kwargs.items():
            setattr(self, k, v)


# ════════════════════════════════════════════════════════════════════════
# ST-GCN stroke encoder (chain graph over points within a stroke)
# ════════════════════════════════════════════════════════════════════════
#
# A single stroke is one 2D trajectory (no parallel "joints" per timestep
# like a skeleton), so this treats each point as a graph node connected to
# its immediate temporal neighbours (a chain graph), and alternates a
# per-node "spatial" linear transform with a "temporal" graph aggregation
# step across that chain — the ST-GCN analogue for a single trajectory.

class STGCNBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.spatial   = nn.Linear(in_dim, out_dim)
        self.temporal  = nn.Linear(out_dim, out_dim)
        self.norm      = nn.LayerNorm(out_dim)
        self.dropout   = nn.Dropout(dropout)
        self.residual  = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x, adj):
        # x: (B, T, in_dim), adj: (T, T) symmetric-normalised chain adjacency
        res = self.residual(x)
        h = self.spatial(x)                        # per-point ("spatial") feature transform
        h = torch.einsum('tj,bjd->btd', adj, h)     # graph aggregation across the chain ("temporal")
        h = self.temporal(h)
        h = self.norm(h + res)
        return torch.relu(self.dropout(h))


class STGCNStrokeEncoder(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=768, num_layers=2, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList()
        dim = in_dim
        for _ in range(num_layers):
            self.blocks.append(STGCNBlock(dim, hidden_dim, dropout=dropout))
            dim = hidden_dim
        self.out_dim = hidden_dim

    @staticmethod
    def build_chain_adjacency(T, device):
        A = torch.eye(T, device=device)
        if T > 1:
            idx = torch.arange(T - 1, device=device)
            A[idx, idx + 1] = 1.0
            A[idx + 1, idx] = 1.0
        deg = A.sum(-1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        return deg_inv_sqrt.unsqueeze(-1) * A * deg_inv_sqrt.unsqueeze(0)

    def forward(self, x, lengths):
        # x: (B, T, in_dim) padded point sequences; lengths: (B,) valid length per stroke
        B, T, _ = x.shape
        adj = self.build_chain_adjacency(T, x.device)
        h = x
        for block in self.blocks:
            h = block(h, adj)
        mask = (torch.arange(T, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)).float().unsqueeze(-1)
        return h * mask, mask


# ════════════════════════════════════════════════════════════════════════
# Stroke Embeddings
# ════════════════════════════════════════════════════════════════════════

class StrokeEmbeddings(nn.Module):

    def __init__(self, config, opt, use_mask_token=True):
        super().__init__()

        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        lstm_hidden_size = int(config.hidden_size / 2)

        self.shape_extractor_type = opt['shape_extractor']

        if opt['shape_extractor'] == 'lstm':
            self.stroke_embeddings = nn.LSTM(
                4, lstm_hidden_size,
                num_layers=opt['shape_extractor_layer'],
                batch_first=True, bidirectional=True
            )
        elif opt['shape_extractor'] == 'gru':
            self.stroke_embeddings = nn.GRU(
                4, lstm_hidden_size,
                num_layers=opt['shape_extractor_layer'],
                batch_first=True, bidirectional=True
            )
        elif opt['shape_extractor'] == 'stgcn':
            self.stroke_embeddings = STGCNStrokeEncoder(
                in_dim=4, hidden_dim=config.hidden_size,
                num_layers=opt['shape_extractor_layer'],
                dropout=config.hidden_dropout_prob
            )
        else:
            raise ValueError(f"Unknown shape_extractor: {opt['shape_extractor']!r}")

        self.num_patches = opt['max_stroke']
        self.order_embeddings = nn.Embedding(self.num_patches, config.hidden_size)
        self.register_buffer('order', torch.arange(0, self.num_patches), persistent=False)

        self.use_mask_token = use_mask_token
        if use_mask_token:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        self.location_embeddings = nn.Linear(2, config.hidden_size)
        self.shape_func = opt['shape_emb']
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.config = config

    def reconstruct_batch(self, embeddings, position_values, stroke_number):
        """
        Dynamic batch size — inferred from stroke_number length at runtime.
        This fixes the last-batch-size-mismatch crash and enables DataParallel.
        """
        device = embeddings.device
        # ← KEY FIX: use actual runtime batch size, not hardcoded opt['bs']
        actual_bs = len(stroke_number)
        batch_embeddings = torch.zeros(actual_bs, self.num_patches, self.config.hidden_size, device=device)
        batch_positions  = torch.zeros(actual_bs, self.num_patches, 2, device=device)
        strokes = np.asarray([s.size for s in stroke_number])

        for idx in range(actual_bs):
            n = strokes[idx]
            start = int(np.sum(strokes[:idx]))
            batch_embeddings[idx, :n, :] = embeddings[start:start + n, :]
            batch_positions[idx,  :n, :] = position_values[start:start + n, :]

        return batch_embeddings, batch_positions

    def lstm_out(self, embed, text_length):
        stroke_length_order = np.hstack(text_length)
        length_tensor = torch.from_numpy(stroke_length_order).to(embed.device)
        _, idx_sort   = torch.sort(length_tensor, dim=0, descending=True)
        _, idx_unsort = torch.sort(idx_sort, dim=0)

        embed_sort  = embed.index_select(0, idx_sort).float()
        length_list = length_tensor[idx_sort]
        pack        = nn.utils.rnn.pack_padded_sequence(embed_sort, length_list.cpu(), batch_first=True)

        sort_out, _ = self.stroke_embeddings(pack)
        sort_out    = nn.utils.rnn.pad_packed_sequence(sort_out, batch_first=True)[0]
        output      = sort_out.index_select(0, idx_unsort)

        if self.shape_func == 'sum':
            return torch.sum(output, dim=1)
        return torch.mean(output, dim=1)

    def stgcn_out(self, embed, text_length):
        stroke_length_order = np.hstack(text_length)
        length_tensor = torch.from_numpy(stroke_length_order).to(embed.device)
        h, mask = self.stroke_embeddings(embed.float(), length_tensor)
        if self.shape_func == 'sum':
            return h.sum(dim=1)
        valid_counts = length_tensor.clamp(min=1).unsqueeze(-1).float()
        return h.sum(dim=1) / valid_counts

    def forward(self, points_values, position_values, stroke_number, bool_masked_pos=None):
        device = points_values.device
        if self.shape_extractor_type == 'stgcn':
            shape_emb = self.stgcn_out(points_values, stroke_number)
        else:
            shape_emb = self.lstm_out(points_values, stroke_number)
        shape_emb, new_positions = self.reconstruct_batch(shape_emb, position_values, stroke_number)

        actual_bs    = shape_emb.shape[0]
        order_emb    = self.order_embeddings(self.order.to(device)).unsqueeze(0)
        location_emb = self.location_embeddings(new_positions)
        embeddings   = shape_emb + order_emb + location_emb

        cls_tokens = self.cls_token.expand(actual_bs, -1, -1).to(device)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)

        if bool_masked_pos is not None and self.use_mask_token:
            mask       = bool_masked_pos.unsqueeze(-1).type_as(self.mask_token).to(device)
            mask_tokens = self.mask_token.expand(actual_bs, self.num_patches + 1, -1).to(device)
            embeddings = embeddings * (1.0 - mask) + mask_tokens * mask

        return self.dropout(embeddings)


# ════════════════════════════════════════════════════════════════════════
# Transformer Encoder
# ════════════════════════════════════════════════════════════════════════

class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads    = config.num_attention_heads
        self.head_dim     = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_heads * self.head_dim

        self.query   = nn.Linear(config.hidden_size, self.all_head_size)
        self.key     = nn.Linear(config.hidden_size, self.all_head_size)
        self.value   = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        x = x.view(x.size()[:-1] + (self.num_heads, self.head_dim))
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        q = self.transpose_for_scores(self.query(hidden_states))
        k = self.transpose_for_scores(self.key(hidden_states))
        v = self.transpose_for_scores(self.value(hidden_states))

        scores    = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn_probs = torch.softmax(scores, dim=-1)
        context   = torch.matmul(self.dropout(attn_probs), v)
        context   = context.permute(0, 2, 1, 3).contiguous()
        context   = context.view(context.size()[:-2] + (self.all_head_size,))
        return context, attn_probs


class SelfOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense   = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x):
        return self.dropout(self.dense(x))


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = SelfAttention(config)
        self.output    = SelfOutput(config)

    def forward(self, x):
        ctx, attn = self.attention(x)
        return self.output(ctx), attn


class Intermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense      = nn.Linear(config.hidden_size, config.intermediate_size)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.dense(x))


class Output(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense   = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden, residual):
        return self.dropout(self.dense(hidden)) + residual


class TransformerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention        = Attention(config)
        self.layernorm_after  = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.intermediate     = Intermediate(config)
        self.output           = Output(config)

    def forward(self, x):
        attn_out, attn_probs = self.attention(self.layernorm_before(x))
        x = attn_out + x
        layer_out = self.output(self.intermediate(self.layernorm_after(x)), x)
        return layer_out, attn_probs


class TransformerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList([TransformerLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, x, output_attentions=False):
        all_attentions = () if output_attentions else None
        for layer in self.layer:
            x, attn = layer(x)
            if output_attentions:
                all_attentions = all_attentions + (attn,)
        return x, all_attentions


# ════════════════════════════════════════════════════════════════════════
# Full model
# ════════════════════════════════════════════════════════════════════════

class SketchViT(nn.Module):
    def __init__(self, config, opt, labels_number=345, use_mask_token=True):
        super().__init__()
        self.config     = config
        self.embeddings = StrokeEmbeddings(config, opt, use_mask_token=use_mask_token)
        self.encoder    = TransformerEncoder(config)
        self.layernorm  = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc         = nn.Linear(config.hidden_size, labels_number)

    def forward(self, point_values=None, position_values=None, stroke_number=None,
                bool_masked_pos=None, output_attentions=True, **kwargs):
        x = self.embeddings(point_values, position_values, stroke_number,
                            bool_masked_pos=bool_masked_pos)
        x, attentions = self.encoder(x, output_attentions=output_attentions)
        x = self.layernorm(x)
        logits = self.fc(x[:, 0, :])
        return logits, x, attentions

    def get_order_embedding(self):
        return self.embeddings.order_embeddings.weight


class ViTForSketchClassification(nn.Module):
    """
    Drop-in replacement for original HuggingFace-based class.
    Same forward() interface: returns (logits, last_hidden_state, attentions)
    DataParallel-ready: no hardcoded batch size anywhere.
    """

    def __init__(self, config, opt, labels_number=345, use_mask_token=True):
        super().__init__()
        self.config = config
        self.vit    = SketchViT(config, opt, labels_number, use_mask_token=use_mask_token)

    def forward(self, point_values=None, position_values=None, stroke_number=None,
                bool_masked_pos=None, output_attentions=True, **kwargs):
        return self.vit(point_values, position_values, stroke_number,
                        bool_masked_pos=bool_masked_pos, output_attentions=output_attentions)

    @classmethod
    def from_pretrained(cls, pretrained_path, opt, labels_number=345,
                        attention_probs_dropout_prob=0.0, hidden_dropout_prob=0.0,
                        use_mask_token=False, **kwargs):
        config = SketchViTConfig(
            hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
            intermediate_size=3072,
            hidden_dropout_prob=hidden_dropout_prob,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
        )
        model = cls(config, opt, labels_number=labels_number, use_mask_token=use_mask_token)

        # Local checkpoint (saved by our own save_pretrained)
        local_pt = os.path.join(pretrained_path, 'pytorch_model.bin') if os.path.isdir(pretrained_path) else None
        if local_pt and os.path.exists(local_pt):
            state = torch.load(local_pt, map_location='cpu')
            missing, _ = model.load_state_dict(state, strict=False)
            if missing:
                print(f'[ViTForSketchClassification] {len(missing)} keys missing on load (ok if fine-tuning)')
            return model

        # HuggingFace hub — best-effort weight transfer
        try:
            cls._transfer_hf_weights(model, pretrained_path)
        except Exception as e:
            warnings.warn(
                f'[ViTForSketchClassification] Could not load HF weights from "{pretrained_path}" ({e}). '
                f'Falling back to random init — training will still work.'
            )
        return model

    @staticmethod
    def _transfer_hf_weights(model, pretrained_path):
        from transformers import AutoModel
        hf     = AutoModel.from_pretrained(pretrained_path)
        hf_sd  = hf.state_dict()
        own_sd = model.vit.encoder.state_dict()
        n = 0
        for li in range(model.config.num_hidden_layers):
            mapping = {
                f'layer.{li}.attention.attention.query.weight':  [f'encoder.layer.{li}.attention.attention.query.weight',  f'layers.{li}.attention.q_proj.weight'],
                f'layer.{li}.attention.attention.query.bias':    [f'encoder.layer.{li}.attention.attention.query.bias',    f'layers.{li}.attention.q_proj.bias'],
                f'layer.{li}.attention.attention.key.weight':    [f'encoder.layer.{li}.attention.attention.key.weight',    f'layers.{li}.attention.k_proj.weight'],
                f'layer.{li}.attention.attention.key.bias':      [f'encoder.layer.{li}.attention.attention.key.bias',      f'layers.{li}.attention.k_proj.bias'],
                f'layer.{li}.attention.attention.value.weight':  [f'encoder.layer.{li}.attention.attention.value.weight',  f'layers.{li}.attention.v_proj.weight'],
                f'layer.{li}.attention.attention.value.bias':    [f'encoder.layer.{li}.attention.attention.value.bias',    f'layers.{li}.attention.v_proj.bias'],
                f'layer.{li}.attention.output.dense.weight':     [f'encoder.layer.{li}.attention.output.dense.weight',     f'layers.{li}.attention.o_proj.weight'],
                f'layer.{li}.attention.output.dense.bias':       [f'encoder.layer.{li}.attention.output.dense.bias',       f'layers.{li}.attention.o_proj.bias'],
                f'layer.{li}.intermediate.dense.weight':         [f'encoder.layer.{li}.intermediate.dense.weight',         f'layers.{li}.mlp.fc1.weight'],
                f'layer.{li}.intermediate.dense.bias':           [f'encoder.layer.{li}.intermediate.dense.bias',           f'layers.{li}.mlp.fc1.bias'],
                f'layer.{li}.output.dense.weight':               [f'encoder.layer.{li}.output.dense.weight',               f'layers.{li}.mlp.fc2.weight'],
                f'layer.{li}.output.dense.bias':                 [f'encoder.layer.{li}.output.dense.bias',                 f'layers.{li}.mlp.fc2.bias'],
                f'layer.{li}.layernorm_before.weight':           [f'encoder.layer.{li}.layernorm_before.weight',           f'layers.{li}.layernorm_before.weight'],
                f'layer.{li}.layernorm_before.bias':             [f'encoder.layer.{li}.layernorm_before.bias',             f'layers.{li}.layernorm_before.bias'],
                f'layer.{li}.layernorm_after.weight':            [f'encoder.layer.{li}.layernorm_after.weight',            f'layers.{li}.layernorm_after.weight'],
                f'layer.{li}.layernorm_after.bias':              [f'encoder.layer.{li}.layernorm_after.bias',              f'layers.{li}.layernorm_after.bias'],
            }
            for own_key, candidates in mapping.items():
                if own_key not in own_sd:
                    continue
                for c in candidates:
                    hf_k = f'vit.{c}'
                    if hf_k in hf_sd and hf_sd[hf_k].shape == own_sd[own_key].shape:
                        own_sd[own_key] = hf_sd[hf_k].clone()
                        n += 1
                        break
        model.vit.encoder.load_state_dict(own_sd)
        print(f'[ViTForSketchClassification] Transferred {n} tensors from HF ViT weights.')

    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, 'pytorch_model.bin'))
        with open(os.path.join(save_directory, 'config.json'), 'w') as f:
            json.dump({
                'hidden_size':          self.config.hidden_size,
                'num_hidden_layers':    self.config.num_hidden_layers,
                'num_attention_heads':  self.config.num_attention_heads,
                'intermediate_size':    self.config.intermediate_size,
            }, f)
