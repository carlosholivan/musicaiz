import torch
from torch import nn
import torch.nn.functional as F
import math


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        device: str,
        dropout: float = 0.1,
        causal: bool = False
    ):
        super(MultiheadAttention, self).__init__()

        self.n_head = n_heads
        self.d_model = embed_dim
        self.d_k = self.d_v = embed_dim // n_heads
        self.causal = causal
        self.device = device

        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)
        self.w_v = nn.Linear(embed_dim, embed_dim)
        self.w_o = nn.Linear(embed_dim, embed_dim)

        self.self_attention = self_attention
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask = True):
        batch_num = query.size(0)

        query = self.w_q(query).view(batch_num, -1, self.n_head, self.d_k).transpose(1, 2)
        key = self.w_k(key).view(batch_num, -1, self.n_head, self.d_k).transpose(1, 2)
        value = self.w_v(value).view(batch_num, -1, self.n_head, self.d_k).transpose(1, 2)

        attention_result, attention_score = self.self_attention(query, key, value, self.device, mask, self.causal)
        attention_result = attention_result.transpose(1,2).contiguous().view(batch_num, -1, self.n_head * self.d_k)
        attn_output = self.w_o(attention_result)

        return attn_output


def self_attention(query, key, value, device: str, mask=True, causal=False):
    """Scaled dot-product attention. With ``mask`` or ``causal``, each token only
    attends to itself and to the previous ones."""
    attention_score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))

    if mask or causal:
        length = query.size(2)
        following = torch.triu(torch.ones(length, length, dtype=torch.bool, device=query.device), diagonal=1)
        attention_score = attention_score.masked_fill(following, torch.finfo(attention_score.dtype).min)

    softmax_attention_score = F.softmax(attention_score, dim=-1).to(device)
    result = torch.matmul(softmax_attention_score.to(value.dtype), value)

    return result, softmax_attention_score
