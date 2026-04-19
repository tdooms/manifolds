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
model_name = "Qwen/Qwen3-0.6B-Base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="cuda")
tokenize = lambda dataset: tokenizer(dataset["text"], truncation=True, padding=True, max_length=256)

dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).with_format("torch")
dataset = Dataset.from_list(list(dataset.take(2**12))).with_format("torch")
dataset = dataset.map(tokenize, batched=True)
# %%
autoencoder = Autoencoder.load(model_name, "mixed", version=1, layer=18, expansion=16, alpha=1.0).cuda().type(model.dtype)
vis = MaxAct(model, autoencoder, dataset, tokenizer, batches=2**4, batch_size=2**5)
# %%
d = autoencoder.down.weight / autoencoder.down.weight.norm(dim=0, keepdim=True)
g = (d.T @ d).float()

gpr = generalized_effective_dimension(g)
px.scatter(y=gpr.cpu(), x=list(range(gpr.size(-1))), template='plotly_white', title="Number of active elements in the overlap matrix").show()
print(gpr.topk(200).indices.tolist()[150:])
# %%
idx = 255

fig = px.histogram(g[idx].cpu(), template='plotly_white', log_y=True, width=500, height=300, range_x=[-1.1, 1.1])
fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False).show()

vals, inds = g[idx].abs().topk(k=10)
vis(inds[:5].tolist(), k=3)
# %%
l = torch.cat([autoencoder.left.bias[:, None], autoencoder.left.weight], dim=1).float()
r = torch.cat([autoencoder.right.bias[:, None], autoencoder.right.weight], dim=1).float()

form = einsum(vals, l[inds], r[inds], "out, out in1, out in2 -> in1 in2")
form = 0.5 * (form + form.T)

manifold = Manifold(model, autoencoder, dataset, tokenizer, form, batches=2**7)
# manifold.spectrum().show()

manifold(k=2**16)
# %%

for idx in [6064, 2529, 7156, 1715, 5801, 1344, 1954, 255, 9011, 14392]:
    fig = px.histogram(g[idx].cpu(), template='plotly_white', log_y=True, width=500, height=300, range_x=[-1.1, 1.1])
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False).show()

    vals, inds = g[idx].abs().topk(k=10)
    vis(inds[:5].tolist(), k=3)
    l = torch.cat([autoencoder.left.bias[:, None], autoencoder.left.weight], dim=1).float()
    r = torch.cat([autoencoder.right.bias[:, None], autoencoder.right.weight], dim=1).float()

    form = einsum(vals, l[inds], r[inds], "out, out in1, out in2 -> in1 in2")
    form = 0.5 * (form + form.T)

    manifold = Manifold(model, autoencoder, dataset, tokenizer, form, batches=2**5)
    # manifold.spectrum().show()

    manifold(k=2**15).show()
# %%