# %%
%load_ext autoreload
%autoreload 2

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset, load_dataset

from autoencoders.analysis import MaxAct
from autoencoders import Autoencoder

import torch
# %%
torch.set_grad_enabled(False)
model_name = "Qwen/Qwen3-0.6B-Base"
# name = "google/gemma-3-270m"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="cuda")
tokenize = lambda dataset: tokenizer(dataset["text"], truncation=True, padding=True, max_length=256)

dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).with_format("torch")
dataset = Dataset.from_list(list(dataset.take(2**11))).with_format("torch")
dataset = dataset.map(tokenize, batched=True)
# %%
autoencoder = Autoencoder.load(model_name, "vanilla", layer=18, expansion=16, alpha=0.0, tags=['v1']).eval().cuda().type(model.dtype)
# coder = Autoencoder.load(model, "biased", layer=18, expansion=16, alpha=1.0, tags=[]).eval().half()
# coder = Autoencoder.load(model, "mani", layer=18, expansion=16, alpha=1.0, tags=[]).eval().half()
# %%
vis = MaxAct(model, autoencoder, dataset, tokenizer, batches=2**5, batch_size=2**5)
# %%
vis(list(range(10)), dark=True, k=5)
# %%
vis(13, k=20)
# %%