out_dir = "out-xsa-proxy-355m-baseline"

dataset = "fineweb"
eval_interval = 250
eval_iters = 50
log_interval = 10

wandb_log = False
use_swanlab = True
swanlab_project = "xsa"
run_group = "proxy-355m"
run_name = "proxy-355m-baseline"

batch_size = 8
block_size = 2048
gradient_accumulation_steps = 8

n_layer = 24
n_head = 16
n_embd = 1024
head_dim = 64
dropout = 0.0
bias = False
rope = True
post_embed_ln = True
use_xsa = False
xsa_alpha = 0.0

learning_rate = 4e-4
max_iters = 8000
lr_decay_iters = 8000
min_lr = 4e-5
warmup_iters = 500

dtype = "bfloat16"
compile = True
track_attention_stats = True
attention_stats_batches = 2
