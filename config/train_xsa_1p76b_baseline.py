out_dir = "out-xsa-1p76b-baseline"

dataset = "fineweb"
eval_interval = 500
eval_iters = 50
log_interval = 10

wandb_log = False
use_swanlab = True
swanlab_project = "xsa"
run_group = "main-1p76b"
run_name = "main-1p76b-baseline"

batch_size = 4
block_size = 2048
gradient_accumulation_steps = 16

n_layer = 30
n_head = 24
n_embd = 2048
head_dim = 128
dropout = 0.0
bias = False
rope = True
post_embed_ln = True
use_xsa = False
xsa_alpha = 0.0

learning_rate = 3.5e-4
max_iters = 40000
lr_decay_iters = 40000
min_lr = 3.5e-5
warmup_iters = 1000

dtype = "bfloat16"
compile = True
track_attention_stats = True
attention_stats_batches = 2
