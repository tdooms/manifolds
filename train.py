# %%
%load_ext autoreload
%autoreload 2

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from autoencoders import Autoencoder
from torch.optim.lr_scheduler import LinearLR
from torch.optim import Muon, Adam
from tqdm import tqdm

from autoencoders.utils import Hooked, Input, BatchSampler

import torch
import wandb

from torch.backends import opt_einsum
opt_einsum.strategy = "auto-hq"
# %%
model_name = "Qwen/Qwen3-0.6B-Base"
# model_name = "Qwen/Qwen3-1.7B-Base"
# model_name = "google/gemma-3-270m"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenize = lambda dataset: tokenizer(dataset["text"], truncation=True, padding=True, max_length=256)

model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="auto")
model = torch.compile(model)

dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).with_format("torch")
dataset = dataset.map(tokenize, batched=True)
# %%
max_steps = 2**10
# project = "bae"
project = None

# Initialize the autoencoder
params = dict(d_model=model.config.hidden_size, layer=18, expansion=16, bottleneck=4, alpha=0.1, beta=1.0)
autoencoder = Autoencoder.from_config("mixed", version=1, **params).cuda().type(model.dtype)

# Initialize optimizers and learning rate scheduler
muon = Muon([p for p in autoencoder.parameters() if p.ndim >= 2], lr=0.03, weight_decay=0)
adam = Adam([p for p in autoencoder.parameters() if p.ndim < 2], lr=0.001, weight_decay=0)
scheduler = LinearLR(muon, start_factor=1.0, end_factor=0.0, total_iters=max_steps)

# Set up the data sampler
# hooked = Hooked(model, module=Input(model.model.layers[autoencoder.config.layer]))
hooked = Hooked(model, module=Input(model.model.layers[autoencoder.config.layer].mlp))
progress = tqdm(zip(range(max_steps), BatchSampler(hooked, dataset)), total=max_steps)

# Set up wandb logging
name = model_name.lower().split('/')[-1] + '-' + autoencoder.config.name
run = wandb.init(project=project, name=name, config=autoencoder.config) if project else None

for step, (acts, batch) in progress:
    scale = torch.tensor(min(1.0, step / 256))
    loss, metrics = autoencoder.loss_fn(acts, batch['attention_mask'], scale)

    metrics['train/scale'] = scale.item()
    metrics['train/loss'] = loss.item()
    metrics['train/learning_rate'] = scheduler.get_last_lr()[0]
    metrics['train/grad_norm'] = torch.nn.utils.get_total_norm(autoencoder.parameters())
    metrics['train/weight_norm'] = torch.nn.utils.get_total_norm([p.data for p in autoencoder.parameters()])

    progress.set_description(f"loss = {float(loss):.3f} | mse = {float(metrics['mse']):.3f} | reg = {float(metrics['reg']):.3f}")
    
    run.log(metrics, step=step, commit=True) if project else None
    
    muon.zero_grad()
    adam.zero_grad()
    loss.backward()
    muon.step()
    adam.step()
    scheduler.step()
    
run.finish() if project else None
# %%
autoencoder.save(model_name)
# %%
import plotly.express as px
# px.bar((autoencoder.left.bias + autoencoder.right.bias).float().detach().cpu()[:100])
# px.imshow((autoencoder.left.weight - autoencoder.right.weight).float().detach().cpu()[:200, :200])