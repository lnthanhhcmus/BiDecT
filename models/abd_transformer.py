import copy
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from collections import namedtuple
from torch.autograd import Variable
from typing import List, Optional


Hypothesis = namedtuple('Hypothesis', ['value', 'score'])


# ╭────────────────────────────────────────────────────────────╮
# │                      Embedding Layers                      │
# ╰────────────────────────────────────────────────────────────╯
class FeatEmbedding(nn.Module):
    def __init__(self, d_feat: int, d_model: int, dropout: float) -> None:
        super(FeatEmbedding, self).__init__()
        self.embeddings = nn.Sequential(
            nn.LayerNorm(d_feat),
            nn.Dropout(dropout),
            nn.Linear(d_feat, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embeddings(x)


class TextEmbedding(nn.Module):

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super(TextEmbedding, self).__init__()
        self.d_model = d_model
        self.embeddings = nn.Embedding(vocab_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embeddings(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):

    def __init__(self, dim, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp((torch.arange(0, dim, 2, dtype=torch.float) *
                              -(math.log(10000.0) / dim)))
        pe[:, 0::2] = torch.sin(position.float() * div_term)
        pe[:, 1::2] = torch.cos(position.float() * div_term)
        self.register_buffer('pe', pe)
        assert self.pe.ndim == 2
        
        self.drop_out = nn.Dropout(p=dropout)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        emb = emb + self.pe[:emb.size(1), :]
        emb = self.drop_out(emb)
        return emb


class TypeEmbedding(nn.Module):

    def __init__(self, num_types: int, d_model: int) -> None:
        super(TypeEmbedding, self).__init__()
        self.type_embeddings = nn.Embedding(num_types, d_model)

    def forward(self, x: torch.Tensor, type_ids: torch.Tensor) -> torch.Tensor:
        return x + self.type_embeddings(type_ids)


# ╭────────────────────────────────────────────────────────────╮
# │                      Attention Module                      │
# ╰────────────────────────────────────────────────────────────╯
def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    """
    Scaled Dot-Product Attention function.
    Inputs: query, key, value [batch_size, num_heads, seq_len, d_k]
    mask: [batch_size, 1, seq_q, seq_k] or broadcastable
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)  # Assuming mask is 0/1, 0 to mask out
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, d_model: int, dropout: float) -> None:
        super(MultiHeadAttention, self).__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model must be divisible by num_heads (got {d_model} % {num_heads} != 0)")
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)
        
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_size = d_model // num_heads
        self.attn_weights = None  # To store if needed

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Batch size, Sequence length, Embedding dimensionality
        B, T, D = query.shape
        
        # Query path
        q_final = self.W_q(query)
        # Key-Value path
        k_final = self.W_k(key_value)
        v_final = self.W_v(key_value)
        
        # Reshape Q, K, V for multi-head attention
        # (B, T, D) -> (B, T, num_heads, head_size) -> (B, num_heads, T, head_size)
        q_heads = q_final.view(B, -1, self.num_heads, self.head_size).transpose(1, 2)
        k_heads = k_final.view(B, -1, self.num_heads, self.head_size).transpose(1, 2)
        v_heads = v_final.view(B, -1, self.num_heads, self.head_size).transpose(1, 2)
        
        # Expand mask if provided: Add head dim for broadcasting
        if mask is not None:
            mask = mask.unsqueeze(1).to(query.device)
        
        # Scaled Dot-Product Attention
        x, self.attn_weights = scaled_dot_product_attention(
            query=q_heads, key=k_heads, value=v_heads,
            mask=mask, dropout=self.dropout
        )
        
        # Concat heads: [batch_size, num_heads, seq_len, d_k] -> [batch_size, seq_len, d_model]
        x = x.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.W_o(x)


# ╭────────────────────────────────────────────────────────────╮
# │                    Feed-Forward Network                    │
# ╰────────────────────────────────────────────────────────────╯
class NewGELUActivation(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT). Also see
    the Gaussian Error Linear Units paper: https://arxiv.org/abs/1606.08415

    Taken from https://github.com/huggingface/transformers/blob/main/src/transformers/activations.py
    """

    def forward(self, input):
        return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))


class FFN(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super(FFN, self).__init__()
        self.transform = nn.Sequential(
            nn.Linear(d_model, d_ff),
            NewGELUActivation(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.transform(x)
        return y


# ╭────────────────────────────────────────────────────────────╮
# │                   Skip Connections Layers                  │
# ╰────────────────────────────────────────────────────────────╯
class SublayerConnectionPeriLN(nn.Module):

    def __init__(self, size: int, dropout: float):
        super(SublayerConnectionPeriLN, self).__init__()
        self.norm_in  = nn.LayerNorm(size)
        self.norm_out = nn.LayerNorm(size)
        self.dropout  = nn.Dropout(p=dropout)

    def forward(self, x, sublayer):
        # return self.dropout(self.layer_norm(x + sublayer(x)))
        return self.dropout(x + self.norm_out(sublayer(self.norm_in(x))))


class SublayerConnectionOutputLN(nn.Module):

    def __init__(self, size: int, dropout: float):
        super(SublayerConnectionOutputLN, self).__init__()
        self.norm_out = nn.LayerNorm(size)
        self.dropout  = nn.Dropout(p=dropout)

    def forward(self, x, sublayer):
        return self.dropout(x + self.norm_out(sublayer(x)))


# ╭────────────────────────────────────────────────────────────╮
# │                       Decoder Layers                       │
# ╰────────────────────────────────────────────────────────────╯
class R2LDecoderLayer(nn.Module):

    def __init__(self, d_model: int, d_ff: int, num_heads: int, dropout: float, first_layer: bool):
        super(R2LDecoderLayer, self).__init__()
        self.attn_1 = MultiHeadAttention(num_heads=num_heads, d_model=d_model, dropout=dropout)
        self.attn_2 = MultiHeadAttention(num_heads=num_heads, d_model=d_model, dropout=dropout)
        self.feed_forward = FFN(d_model=d_model, d_ff=d_ff, dropout=dropout)
        if first_layer: self.sublayer_connection_1 = SublayerConnectionOutputLN(size=d_model, dropout=dropout)
        else:           self.sublayer_connection_1 = SublayerConnectionPeriLN(size=d_model, dropout=dropout)
        self.sublayer_connection_2 = SublayerConnectionPeriLN(size=d_model, dropout=dropout)
        self.sublayer_connection_3 = SublayerConnectionPeriLN(size=d_model, dropout=dropout)

    def forward(self, x, memory, src_mask, trg_mask, r2l_memory=None, r2l_trg_mask=None):
        if r2l_memory is not None:
            raise ValueError("[R2LDecoderLayer.forward] r2l_memory must be None")
        
        x = self.sublayer_connection_1(x, lambda x: self.attn_1(x, x, trg_mask))
        x = self.sublayer_connection_2(x, lambda x: self.attn_2(x, memory, src_mask))
        x = self.sublayer_connection_3(x, self.feed_forward)
        return x


class L2RDecoderLayer(nn.Module):

    def __init__(self, d_model: int, d_ff: int, num_heads: int, dropout: float, first_layer: bool):
        super(L2RDecoderLayer, self).__init__()
        self.attn_1 = MultiHeadAttention(num_heads=num_heads, d_model=d_model, dropout=dropout)
        self.attn_2 = MultiHeadAttention(num_heads=num_heads, d_model=d_model, dropout=dropout)
        self.attn_3 = MultiHeadAttention(num_heads=num_heads, d_model=d_model, dropout=dropout)
        self.feed_forward = FFN(d_model=d_model, d_ff=d_ff, dropout=dropout)
        if first_layer: self.sublayer_connection_1 = SublayerConnectionOutputLN(size=d_model, dropout=dropout)
        else:           self.sublayer_connection_1 = SublayerConnectionPeriLN(size=d_model, dropout=dropout)
        self.sublayer_connection_2 = SublayerConnectionPeriLN(size=d_model, dropout=dropout)
        self.sublayer_connection_3 = SublayerConnectionPeriLN(size=d_model, dropout=dropout)
        self.sublayer_connection_4 = SublayerConnectionPeriLN(size=d_model, dropout=dropout)

    def forward(self, x, memory, src_mask, trg_mask, r2l_memory=None, r2l_trg_mask=None):
        if r2l_memory is None:
            raise ValueError("[L2RDecoderLayer.forward] r2l_memory must not be None")
            
        x = self.sublayer_connection_1(x, lambda x: self.attn_1(x, x, trg_mask))
        x = self.sublayer_connection_2(x, lambda x: self.attn_2(x, memory, src_mask))
        x = self.sublayer_connection_3(x, lambda x: self.attn_3(x, r2l_memory, r2l_trg_mask))
        x = self.sublayer_connection_4(x, self.feed_forward)
        return x


class R2L_Decoder(nn.Module):

    def __init__(self, d_model: int, d_ff: int, num_heads: int, num_layers: int, dropout: float):
        super(R2L_Decoder, self).__init__()
        self.norm_in  = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.decoder_layers = nn.ModuleList([
            R2LDecoderLayer(d_model=d_model, d_ff=d_ff, num_heads=num_heads,
                            dropout=dropout, first_layer=(i == 0))
            for i in range(num_layers)
        ])

    def forward(self, x, memory, src_mask, r2l_trg_mask):
        x = self.norm_in(x)
        for layer in self.decoder_layers:
            x = layer(x, memory, src_mask, r2l_trg_mask)
        x = self.norm_out(x)
        return x


class L2R_Decoder(nn.Module):

    def __init__(self, d_model: int, d_ff: int, num_heads: int, num_layers: int, dropout: float):
        super(L2R_Decoder, self).__init__()
        self.norm_in  = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.decoder_layers = nn.ModuleList([
            L2RDecoderLayer(d_model=d_model, d_ff=d_ff, num_heads=num_heads,
                            dropout=dropout, first_layer=(i == 0))
            for i in range(num_layers)
        ])

    def forward(self, x, memory, src_mask, trg_mask, r2l_memory, r2l_trg_mask):
        x = self.norm_in(x)
        for layer in self.decoder_layers:
            x = layer(x, memory, src_mask, trg_mask, r2l_memory, r2l_trg_mask)
        x = self.norm_out(x)
        return x


# ╭────────────────────────────────────────────────────────────╮
# │                 Mask Generation Functions                  │
# ╰────────────────────────────────────────────────────────────╯
def pad_mask(src, r2l_trg, trg, pad_idx):
    if not isinstance(src, tuple):
        raise ValueError("[padmask] src must be a tuple of tensors for multi-feature input")
    """
    enc_src_mask = tuple([(feat[:,:,0] != pad_idx).unsqueeze(1) for feat in src])
    dec_src_mask = enc_src_mask[0]
    for mask in enc_src_mask[1:]: dec_src_mask = dec_src_mask & mask # AND
    src_mask = (enc_src_mask, dec_src_mask)
    """
    _src_masks    = tuple([(feat[:,:,0] != pad_idx) for feat in src])
    _stacked_mask = torch.stack(_src_masks, dim=2)
    _out_mask     = _stacked_mask.reshape(_src_masks[0].size(0), -1)
    
    enc_src_mask = _out_mask.unsqueeze(1)
    dec_src_mask = _out_mask.unsqueeze(1)
    src_mask     = (enc_src_mask, dec_src_mask)
    
    if trg is not None:
        sample_mask = dec_src_mask
        trg_mask = (trg != pad_idx).unsqueeze(1) & subsequent_mask(trg.size(1)).type_as(sample_mask.data)
        r2l_pad_mask = (r2l_trg != pad_idx).unsqueeze(1).type_as(sample_mask.data)
        r2l_trg_mask = r2l_pad_mask & subsequent_mask(r2l_trg.size(1)).type_as(sample_mask.data)
        return src_mask, r2l_pad_mask, r2l_trg_mask, trg_mask
    else:
        return src_mask


def subsequent_mask(size):
    """Mask out subsequent positions."""
    attn_shape = (1, size, size)
    mask = np.triu(np.ones(attn_shape), k=1).astype('uint8')
    if torch.cuda.is_available():
        return (torch.from_numpy(mask) == 0).cuda()
    else:
        return torch.from_numpy(mask) == 0


# ╭────────────────────────────────────────────────────────────╮
# │                      Generator Layer                       │
# ╰────────────────────────────────────────────────────────────╯
class Generator(nn.Module):

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super(Generator, self).__init__()
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.linear(x), dim=-1)


# ╭────────────────────────────────────────────────────────────╮
# │              Bi-directional Transformer Model              |
# ╰────────────────────────────────────────────────────────────╯
class ABDTransformer(nn.Module):

    def __init__(self, vocab, d_feat, d_model, d_ff,
                 n_heads, n_dec_layers, dropout) -> None:
        super(ABDTransformer, self).__init__()
        self.vocab  = vocab
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # --- Feature Embeddings ---
        self.r2l_src_embed = nn.ModuleList([FeatEmbedding(d_f, d_model, dropout) for d_f in d_feat])
        self.r2l_typ_embed = TypeEmbedding(num_types=len(d_feat), d_model=d_model)
        self.r2l_feat_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in d_feat])
        
        self.l2r_src_embed = nn.ModuleList([FeatEmbedding(d_f, d_model, dropout) for d_f in d_feat])
        self.l2r_typ_embed = TypeEmbedding(num_types=len(d_feat), d_model=d_model)
        self.l2r_feat_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in d_feat])
        
        # --- Text Embeddings ---
        self.r2l_trg_embed = TextEmbedding(vocab.n_vocabs, d_model)
        self.l2r_trg_embed = TextEmbedding(vocab.n_vocabs, d_model)
        
        # --- Positional Encoding ---
        self.pos_embed = PositionalEncoding(dim=d_model, dropout=dropout, max_len=256)
        
        # --- Decoders ---
        self.r2l_decoder = R2L_Decoder(d_model=d_model, d_ff=d_ff, num_heads=n_heads, num_layers=n_dec_layers, dropout=dropout)
        self.l2r_decoder = L2R_Decoder(d_model=d_model, d_ff=d_ff, num_heads=n_heads, num_layers=n_dec_layers, dropout=dropout)
        
        # --- Generators ---
        self.r2l_generator = Generator(d_model=d_model, vocab_size=vocab.n_vocabs)
        self.l2r_generator = Generator(d_model=d_model, vocab_size=vocab.n_vocabs)

    def encode(self, src, src_mask, r2l_encode=False):
        # ============== Right-to-Left Encoding ==============
        if r2l_encode:
            batch_size  = src[0].size(0)
            final_feats = []
            for i in range(len(src)):
                feat   = src[i]
                typ_id = torch.full((batch_size, feat.size(1)), i, dtype=torch.long).to(self.device)
                
                feat = self.r2l_src_embed[i](feat)
                feat = self.r2l_typ_embed(feat, typ_id)
                feat = self.pos_embed(feat)
                feat = self.r2l_feat_norm[i](feat)
                final_feats.append(feat)
            
            B, _, D  = final_feats[0].shape
            _stacked = torch.stack(final_feats, dim=2)
            return _stacked.reshape(B, -1, D)
        
        
