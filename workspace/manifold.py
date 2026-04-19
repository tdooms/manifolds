# %%
%load_ext autoreload
%autoreload 2

from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import Dataset, load_dataset
from einops import einsum

from autoencoders.analysis.maxact import MaxAct
from autoencoders.analysis.manifold import Manifold
from autoencoders.analysis.functions import *
from autoencoders import Autoencoder

import plotly.express as px
import torch
# %%
torch.set_grad_enabled(False)
name = "Qwen/Qwen3-0.6B-Base"
# name = "google/gemma-3-270m"

tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="cuda")
tokenize = lambda dataset: tokenizer(dataset["text"], truncation=True, padding=True, max_length=256)

dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).with_format("torch")
dataset = Dataset.from_list(list(dataset.take(2**12))).with_format("torch")
dataset = dataset.map(tokenize, batched=True)
# %%
autoencoder = Autoencoder.load(model, "mixed", layer=18, expansion=16, alpha=1.0).half()
# autoencoder = Autoencoder.load(model, "mixed", layer=12, expansion=16, alpha=1.0)
vis = MaxAct(autoencoder, tokenizer, dataset, max_steps=2**4, batch_size=2**5)
# %%
d = autoencoder.down / autoencoder.down.norm(dim=0, keepdim=True)
g = d.T @ d

gpr = generalized_effective_dimension(g)
px.scatter(y=gpr.cpu(), x=list(range(gpr.size(-1))), template='plotly_white', title="Number of active elements in the overlap matrix").show()
print(gpr.topk(200).indices.tolist()[150:])
# %%
idx = 4

fig = px.histogram(g[idx].cpu(), template='plotly_white', log_y=True, width=500, height=300, range_x=[-1.1, 1.1])
fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False).show()

vals, inds = g[idx].abs().topk(k=10)
vis(inds[:5].tolist(), k=3)
# %%
form = einsum(vals, autoencoder.left[inds], autoencoder.right[inds], "out, out in1, out in2 -> in1 in2")
# form = einsum(torch.randn(5), torch.randn(5, 1024), torch.randn(5, 1024), "out, out in1, out in2 -> in1 in2").to("cuda")
form = 0.5 * (form + form.T)

manifold = Manifold(model, autoencoder, dataset, tokenizer, form, max_steps=2**4)
manifold.spectrum().show()

manifold(k=30_000)
# %%