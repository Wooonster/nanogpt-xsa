"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import inspect
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias."""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class ZeroPositionEmbedding(nn.Module):
    """Parameter-free positional embedding used when RoPE is enabled."""

    def __init__(self, n_embd):
        super().__init__()
        self.n_embd = n_embd

    def forward(self, pos):
        shape = tuple(pos.shape) + (self.n_embd,)
        return torch.zeros(shape, device=pos.device)


def rotate_half(x):
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached = None
        self._sin_cached = None

    def _update_cache(self, seq_len, device, dtype):
        if (
            self._cos_cached is not None
            and self._sin_cached is not None
            and self._seq_len_cached >= seq_len
            and self._cos_cached.device == device
            and self._cos_cached.dtype == dtype
        ):
            return
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cached = emb.cos()[None, None, :, :].to(dtype=dtype)
        self._sin_cached = emb.sin()[None, None, :, :].to(dtype=dtype)
        self._seq_len_cached = seq_len

    def forward(self, q, k):
        seq_len = q.size(-2)
        self._update_cache(seq_len, q.device, q.dtype)
        cos = self._cos_cached[:, :, :seq_len, :]
        sin = self._sin_cached[:, :, :seq_len, :]
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    head_dim: int = 0
    dropout: float = 0.0
    bias: bool = True
    rope: bool = False
    rope_base: int = 10000
    post_embed_ln: bool = False
    use_xsa: bool = False
    xsa_alpha: float = 1.0
    xsa_eps: float = 1e-6
    xsa_layer_indices: tuple = field(default_factory=tuple)

    def __post_init__(self):
        if self.head_dim == 0:
            if self.n_embd % self.n_head != 0:
                raise ValueError(
                    f"n_embd={self.n_embd} must be divisible by n_head={self.n_head} "
                    "when head_dim is not specified."
                )
            self.head_dim = self.n_embd // self.n_head
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.rope and self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim.")
        self.xsa_layer_indices = tuple(self.xsa_layer_indices)

    @property
    def attn_dim(self):
        return self.n_head * self.head_dim


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.attn_dim = config.attn_dim
        self.dropout = config.dropout
        self.layer_idx = layer_idx
        self.xsa_alpha = config.xsa_alpha
        self.xsa_eps = config.xsa_eps
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        self.use_xsa = config.use_xsa and (
            not config.xsa_layer_indices or layer_idx in set(config.xsa_layer_indices)
        )
        self.rope = RotaryEmbedding(config.head_dim, base=config.rope_base) if config.rope else None

        self.c_attn = nn.Linear(config.n_embd, 3 * self.attn_dim, bias=config.bias)
        self.c_proj = nn.Linear(self.attn_dim, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(config.block_size, config.block_size)).view(
                    1, 1, config.block_size, config.block_size
                ),
            )

    def _apply_xsa(self, y, v):
        if not self.use_xsa or self.xsa_alpha == 0.0:
            return y
        v_norm = F.normalize(v, dim=-1, eps=self.xsa_eps)
        proj = (y * v_norm).sum(dim=-1, keepdim=True)
        return y - (self.xsa_alpha * proj * v_norm)

    def _manual_attention(self, q, k, v, T):
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if hasattr(self, "bias"):
            causal_mask = self.bias[:, :, :T, :T]
        else:
            causal_mask = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool)).view(1, 1, T, T)
        att = att.masked_fill(causal_mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        return y, att

    def forward(self, x, return_attn_stats=False):
        B, T, _ = x.size()
        q, k, v = self.c_attn(x).split(self.attn_dim, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k)

        att = None
        if self.flash and not return_attn_stats:
            y = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0,
                is_causal=True,
            )
        else:
            y, att = self._manual_attention(q, k, v, T)

        z = self._apply_xsa(y, v)
        out = z.transpose(1, 2).contiguous().view(B, T, self.attn_dim)
        out = self.resid_dropout(self.c_proj(out))

        if not return_attn_stats:
            return out

        if att is None:
            _, att = self._manual_attention(q, k, v, T)
        v_norm = F.normalize(v, dim=-1, eps=self.xsa_eps)
        stats = {
            "layer_idx": self.layer_idx,
            "diag_attn_mean": att.diagonal(dim1=-2, dim2=-1).mean().detach(),
            "cos_y_vi_mean": F.cosine_similarity(y, v_norm, dim=-1).mean().detach(),
            "cos_z_vi_mean": F.cosine_similarity(z, v_norm, dim=-1).mean().detach(),
            "xsa_enabled": self.use_xsa,
            "xsa_alpha": self.xsa_alpha if self.use_xsa else 0.0,
        }
        return out, stats


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config, layer_idx=layer_idx)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, return_attn_stats=False):
        if return_attn_stats:
            attn_out, attn_stats = self.attn(self.ln_1(x), return_attn_stats=True)
            x = x + attn_out
            x = x + self.mlp(self.ln_2(x))
            return x, attn_stats
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.vocab_size is None or config.block_size is None:
            raise ValueError("config.vocab_size and config.block_size must be set")
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=ZeroPositionEmbedding(config.n_embd)
                if config.rope
                else nn.Embedding(config.block_size, config.n_embd),
                embed_ln=LayerNorm(config.n_embd, bias=config.bias)
                if config.post_embed_ln
                else nn.Identity(),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config, layer_idx=i) for i in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= sum(p.numel() for p in self.transformer.wpe.parameters())
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_stats=False):
        device = idx.device
        _, t = idx.size()
        if t > self.config.block_size:
            raise ValueError(
                f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
            )
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb
        x = self.transformer.embed_ln(x)
        x = self.transformer.drop(x)

        attn_stats = []
        for block in self.transformer.h:
            if return_stats:
                x, block_stats = block(x, return_attn_stats=True)
                attn_stats.append(block_stats)
            else:
                x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        if not return_stats:
            return logits, loss

        stats = {
            "layers": attn_stats,
            "diag_attn_mean": float(torch.stack([s["diag_attn_mean"] for s in attn_stats]).mean().item()),
            "cos_y_vi_mean": float(torch.stack([s["cos_y_vi_mean"] for s in attn_stats]).mean().item()),
            "cos_z_vi_mean": float(torch.stack([s["cos_z_vi_mean"] for s in attn_stats]).mean().item()),
        }
        return logits, loss, stats

    def crop_block_size(self, block_size):
        if block_size > self.config.block_size:
            raise ValueError("New block_size must be <= current block_size")
        self.config.block_size = block_size
        if isinstance(self.transformer.wpe, nn.Embedding):
            self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, "bias"):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        override_args = override_args or {}
        supported_override_args = {"dropout"}
        if not set(override_args).issubset(supported_override_args):
            raise ValueError(f"Only {supported_override_args} may be overridden for pretrained GPT-2.")
        from transformers import GPT2LMHeadModel

        print("loading weights from pretrained gpt: %s" % model_type)

        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args["vocab_size"] = 50257
        config_args["block_size"] = 1024
        config_args["bias"] = True
        if "dropout" in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args["dropout"] = override_args["dropout"]
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = [k for k in sd.keys() if not k.endswith(".attn.bias")]

        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()
        sd_keys_hf = [k for k in sd_hf.keys() if not k.endswith(".attn.masked_bias")]
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith(".attn.bias")]
        transposed = [
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        ]
        if len(sd_keys_hf) != len(sd_keys):
            raise ValueError(f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}")
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                if sd_hf[k].shape[::-1] != sd[k].shape:
                    raise ValueError(f"shape mismatch for {k}: {sd_hf[k].shape[::-1]} != {sd[k].shape}")
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                if sd_hf[k].shape != sd[k].shape:
                    raise ValueError(f"shape mismatch for {k}: {sd_hf[k].shape} != {sd[k].shape}")
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
        )
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")
        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        N = self.get_num_params()
        cfg = self.config
        L = cfg.n_layer
        H = cfg.n_head
        Q = cfg.head_dim
        T = cfg.block_size
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter * (1.0 / dt)
        flops_promised = 312e12
        return flops_achieved / flops_promised

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
