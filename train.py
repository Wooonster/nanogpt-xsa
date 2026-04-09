"""
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

The XSA additions keep the original nanoGPT spirit: one file, explicit configs,
minimal magic. The main differences are optional RoPE, XSA/Soft-XSA, SwanLab
logging, and JSON artifact export for the marimo competition notebook.
"""

import math
import os
import pickle
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from model import GPT, GPTConfig
from tracking import ExperimentTracker

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = "out"
eval_interval = 2000
log_interval = 10
eval_iters = 200
eval_only = False
always_save_checkpoint = True
init_from = "scratch"  # 'scratch' or 'resume' or 'gpt2*'
track_attention_stats = True
attention_stats_batches = 2
export_train_artifacts = True
# experiment logging
wandb_log = False
wandb_project = "xsa"
wandb_run_name = "xsa-run"
use_swanlab = False
swanlab_project = "xsa"
swanlab_workspace = ""
run_group = ""
run_name = "xsa-run"
# data
dataset = "openwebtext"
gradient_accumulation_steps = 5 * 8
batch_size = 12
block_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
head_dim = 0
dropout = 0.0
bias = False
rope = False
rope_base = 10000
post_embed_ln = False
use_xsa = False
xsa_alpha = 1.0
xsa_eps = 1e-6
xsa_layer_indices = ()
# adamw optimizer
learning_rate = 6e-4
max_iters = 600000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
# learning rate decay settings
decay_lr = True
warmup_iters = 2000
lr_decay_iters = 600000
min_lr = 6e-5
# DDP settings
backend = "nccl"
# system
device = "cuda"
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
compile = True
# -----------------------------------------------------------------------------
config_keys = [
    k
    for k, v in globals().items()
    if not k.startswith("_") and isinstance(v, (int, float, bool, str, tuple))
]
exec(open("configurator.py").read())
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------


def aggregate_attention_history(history):
    if not history:
        return {"summary": {}, "layers": []}
    layer_indices = [entry["layers"][0]["layer_idx"] for entry in history if entry["layers"]]
    if not layer_indices:
        return {"summary": {}, "layers": []}
    num_layers = len(history[0]["layers"])
    layers = []
    for layer_idx in range(num_layers):
        layer_entries = [entry["layers"][layer_idx] for entry in history]
        layers.append(
            {
                "layer_idx": layer_entries[0]["layer_idx"],
                "diag_attn_mean": float(np.mean([entry["diag_attn_mean"] for entry in layer_entries])),
                "cos_y_vi_mean": float(np.mean([entry["cos_y_vi_mean"] for entry in layer_entries])),
                "cos_z_vi_mean": float(np.mean([entry["cos_z_vi_mean"] for entry in layer_entries])),
                "xsa_enabled": bool(layer_entries[0]["xsa_enabled"]),
                "xsa_alpha": float(layer_entries[0]["xsa_alpha"]),
            }
        )
    return {
        "summary": {
            "diag_attn_mean": float(np.mean([entry["diag_attn_mean"] for entry in history])),
            "cos_y_vi_mean": float(np.mean([entry["cos_y_vi_mean"] for entry in history])),
            "cos_z_vi_mean": float(np.mean([entry["cos_z_vi_mean"] for entry in history])),
        },
        "layers": layers,
    }


# various inits, derived attributes, I/O setup
ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1

tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# poor man's data loader
data_dir = os.path.join("data", dataset)


def get_batch(split):
    if split == "train":
        data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    else:
        data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix])
    if device_type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


iter_num = 0
best_val_loss = 1e9

meta_path = os.path.join(data_dir, "meta.pkl")
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    meta_vocab_size = meta.get("vocab_size")
    if meta_vocab_size is None and "stoi" in meta:
        meta_vocab_size = len(meta["stoi"])
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

model_args = dict(
    n_layer=n_layer,
    n_head=n_head,
    n_embd=n_embd,
    head_dim=head_dim,
    block_size=block_size,
    bias=bias,
    vocab_size=None,
    dropout=dropout,
    rope=rope,
    rope_base=rope_base,
    post_embed_ln=post_embed_ln,
    use_xsa=use_xsa,
    xsa_alpha=xsa_alpha,
    xsa_eps=xsa_eps,
    xsa_layer_indices=xsa_layer_indices,
)

if init_from == "scratch":
    print("Initializing a new model from scratch")
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args["vocab_size"] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == "resume":
    print(f"Resuming training from {out_dir}")
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint["model_args"]
    for k in [
        "n_layer",
        "n_head",
        "n_embd",
        "head_dim",
        "block_size",
        "bias",
        "vocab_size",
        "rope",
        "rope_base",
        "post_embed_ln",
        "use_xsa",
        "xsa_alpha",
        "xsa_eps",
        "xsa_layer_indices",
    ]:
        model_args[k] = checkpoint_model_args[k]
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint["iter_num"]
    best_val_loss = checkpoint["best_val_loss"]
elif init_from.startswith("gpt2"):
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size"]:
        model_args[k] = getattr(model.config, k)
else:
    raise ValueError(f"Unknown init_from={init_from}")

if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args["block_size"] = block_size

model.to(device)
scaler = torch.amp.GradScaler(device=device_type, enabled=(dtype == "float16" and device_type == "cuda"))
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == "resume":
    optimizer.load_state_dict(checkpoint["optimizer"])
checkpoint = None

if compile:
    print("compiling the model... (takes a ~minute)")
    model = torch.compile(model)

if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

raw_model = model.module if ddp else model
tracker = ExperimentTracker(
    config=config,
    out_dir=out_dir,
    master_process=master_process,
    use_wandb=wandb_log,
    wandb_project=wandb_project,
    wandb_run_name=wandb_run_name,
    use_swanlab=use_swanlab,
    swanlab_project=swanlab_project,
    swanlab_workspace=swanlab_workspace,
    run_group=run_group,
    run_name=run_name,
    cwd=os.getcwd(),
    resume=(init_from == "resume"),
)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


@torch.no_grad()
def collect_attention_diagnostics(split="val"):
    if not track_attention_stats:
        return None
    model.eval()
    batches = []
    for _ in range(attention_stats_batches):
        X, Y = get_batch(split)
        with ctx:
            _, _, stats = raw_model(X, Y, return_stats=True)
        batches.append(stats)
    model.train()
    return aggregate_attention_history(batches)


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def gpu_mem_allocated_gb():
    if device_type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024**3))


X, Y = get_batch("train")
t0 = time.time()
local_iter_num = 0
running_mfu = -1.0

try:
    while True:
        lr = get_lr(iter_num) if decay_lr else learning_rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if iter_num % eval_interval == 0 and master_process:
            losses = estimate_loss()
            diagnostics = collect_attention_diagnostics("val")
            tokens_seen = iter_num * tokens_per_iter
            print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            scalar_payload = {
                "iter": iter_num,
                "tokens_seen": tokens_seen,
                "train/loss": losses["train"],
                "val/loss": losses["val"],
                "lr": lr,
                "mfu": running_mfu * 100 if running_mfu >= 0 else -1.0,
                "gpu_mem_allocated_gb": gpu_mem_allocated_gb(),
            }
            if diagnostics is not None:
                scalar_payload.update(
                    {
                        "diag_attn_mean": diagnostics["summary"]["diag_attn_mean"],
                        "cos_y_vi_mean": diagnostics["summary"]["cos_y_vi_mean"],
                        "cos_z_vi_mean": diagnostics["summary"]["cos_z_vi_mean"],
                    }
                )
                for layer in diagnostics["layers"]:
                    scalar_payload[f"layer_{layer['layer_idx']}/diag_attn_mean"] = layer["diag_attn_mean"]
                    scalar_payload[f"layer_{layer['layer_idx']}/cos_y_vi_mean"] = layer["cos_y_vi_mean"]
                    scalar_payload[f"layer_{layer['layer_idx']}/cos_z_vi_mean"] = layer["cos_z_vi_mean"]
            tracker.log_scalars(scalar_payload, step=iter_num)
            if export_train_artifacts:
                tracker.add_train_curve_point(
                    {
                        "iter": iter_num,
                        "tokens_seen": tokens_seen,
                        "train_loss": losses["train"],
                        "val_loss": losses["val"],
                        "lr": lr,
                        "mfu": running_mfu * 100 if running_mfu >= 0 else None,
                        "gpu_mem_allocated_gb": gpu_mem_allocated_gb(),
                    }
                )
                if diagnostics is not None:
                    tracker.add_diagnostics(
                        {
                            "iter": iter_num,
                            "tokens_seen": tokens_seen,
                            "summary": diagnostics["summary"],
                            "layers": diagnostics["layers"],
                        }
                    )

            if losses["val"] < best_val_loss or always_save_checkpoint:
                best_val_loss = losses["val"]
                if iter_num > 0:
                    checkpoint = {
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_args": model_args,
                        "iter_num": iter_num,
                        "best_val_loss": best_val_loss,
                        "config": config,
                    }
                    print(f"saving checkpoint to {out_dir}")
                    torch.save(checkpoint, os.path.join(out_dir, "ckpt.pt"))
        if iter_num == 0 and eval_only:
            break

        grad_norm_value = None
        for micro_step in range(gradient_accumulation_steps):
            if ddp:
                model.require_backward_grad_sync = micro_step == gradient_accumulation_steps - 1
            with ctx:
                _, loss = model(X, Y)
                loss = loss / gradient_accumulation_steps
            X, Y = get_batch("train")
            scaler.scale(loss).backward()

        if grad_clip != 0.0:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            grad_norm_value = float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if iter_num % log_interval == 0 and master_process:
            lossf = loss.item() * gradient_accumulation_steps
            if local_iter_num >= 5:
                mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
            throughput = tokens_per_iter / dt if dt > 0 else 0.0
            mfu_display = f"{running_mfu*100:.2f}%" if running_mfu >= 0 else "n/a"
            print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {mfu_display}")
            tracker.log_scalars(
                {
                    "iter": iter_num,
                    "train/loss_step": lossf,
                    "lr": lr,
                    "grad_norm": grad_norm_value,
                    "throughput_tokens_per_s": throughput,
                    "mfu": running_mfu * 100 if running_mfu >= 0 else -1.0,
                    "gpu_mem_allocated_gb": gpu_mem_allocated_gb(),
                },
                step=iter_num,
            )
        iter_num += 1
        local_iter_num += 1
        if iter_num > max_iters:
            break
finally:
    if master_process:
        tracker.write_json(
            "artifacts/run_summary.json",
            {
                "best_val_loss": best_val_loss,
                "completed_iters": iter_num,
                "tokens_per_iter": tokens_per_iter,
                "model_args": model_args,
                "config": config,
            },
        )
        tracker.finish()
    if ddp:
        destroy_process_group()
