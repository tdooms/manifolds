# %%
%load_ext autoreload
%autoreload 2

from autoencoders import Autoencoder
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset, load_dataset

# %%
torch.set_grad_enabled(False)
model_name = "Qwen/Qwen3-0.6B-Base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="cuda")
tokenize = lambda dataset: tokenizer(dataset["text"], truncation=True, padding=True, max_length=256)

dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).with_format("torch")
dataset = Dataset.from_list(list(dataset.take(2**10))).with_format("torch")
dataset = dataset.map(tokenize, batched=True)
# %%
params = dict(d_model=1024, layer=18, expansion=16)
autoencoder = Autoencoder.load(model_name, "vanilla", version=1, layer=18, expansion=16, alpha=0.1).cuda().type(model.dtype)
# %%
inputs = torch.randn(4, params['d_model'], device='cuda')
mask = torch.ones_like(inputs[:, 0])
scale = torch.ones(()).cuda()

_, metrics = autoencoder.loss_fn(inputs, mask=mask, scale=scale)
print(metrics['mse'])
# %%