out_dir = "out-xsa-smoke"

dataset = "shakespeare_char"
eval_interval = 25
eval_iters = 20
log_interval = 5
always_save_checkpoint = False

wandb_log = False
use_swanlab = False
run_name = "xsa-smoke"

batch_size = 16
block_size = 128
gradient_accumulation_steps = 1

n_layer = 4
n_head = 4
n_embd = 128
head_dim = 32
dropout = 0.0
bias = False
rope = True
post_embed_ln = True
use_xsa = True
xsa_alpha = 1.0

learning_rate = 1e-3
max_iters = 200
lr_decay_iters = 200
min_lr = 1e-4
warmup_iters = 20

device = "cpu"
dtype = "float32"
compile = False
track_attention_stats = True
attention_stats_batches = 1
