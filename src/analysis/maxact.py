import torch
from tqdm import tqdm


def to_black_diverging_color(values):
    """Simple red-black-blue color map."""
    r = torch.where(values > 0.0, 0.0, -values)
    g = torch.zeros_like(values)
    b = torch.where(values < 0.0, 0.0, values)
    return (torch.stack([r, g, b], dim=-1) * 255).int()


class MaxAct:
    """Top-activating sequences per AE feature, from cached activations.

    The sampler MUST be opened via ``CachedSampler.open(path, layer=..., hook_target=...)`` —
    same structural guarantee as :py:class:`Manifold`: the cache's hook config matches the
    AE's training config.
    """
    def __init__(self, autoencoder, sampler, tokenizer, steps=4, k=100):
        self.tokenizer = tokenizer
        self.k = k

        features, sequences = [], []
        with torch.no_grad():
            for _, (acts, batch) in tqdm(zip(range(steps), sampler), total=steps):
                features.append(autoencoder(acts.float()).to(torch.bfloat16).cpu())
                sequences.append(batch['input_ids'].cpu())

        self.features = torch.cat(features, dim=0)                   # [n_seq, seq_len, d_features] bf16
        self.sequences = torch.cat(sequences, dim=0)                 # [n_seq, seq_len]

        per_seq_max = self.features.max(dim=1).values                # [n_seq, d_features]
        per_seq_min = self.features.min(dim=1).values
        _, self.max_inds = per_seq_max.topk(dim=0, k=k)              # [k, d_features]
        _, self.min_inds = per_seq_min.topk(dim=0, k=k, largest=False)

    @staticmethod
    def color_str(s, color):
        r, g, b = color
        s = (s[2:] if s.startswith("##") else " " + s).replace('\n', ' ')
        return f"\033[48;2;{int(r)};{int(g)};{int(b)}m{s}\033[0m"

    @staticmethod
    def color_line(line, colors, start, end):
        return "".join([MaxAct.color_str(line[i], colors[i]) for i in range(start, end)]).replace('Ġ', '')

    def color_inputs(self, activations, input_ids, view=range(-10, 10), largest=True):
        tokens = [self.tokenizer.convert_ids_to_tokens(ids) for ids in input_ids]
        colors = to_black_diverging_color(activations.cpu())

        for line, color, value in zip(tokens, colors, activations):
            _, inds = value.topk(k=1, dim=-1, largest=largest)
            start = max(0, inds.item() + view.start)
            end = min(len(color), len(line), inds.item() + view.stop)
            peak = value.max() if largest else value.min()
            print(f"{peak.item():<4.2f}: {MaxAct.color_line(line, color, start, end)}")
        print()

    def __call__(self, *args, k=3, **kwargs):
        assert k <= self.k, f"k={k} must be ≤ constructor k={self.k}"
        args = [x for arg in args for x in ([arg] if not isinstance(arg, (list, tuple)) else arg)]

        for feature in args:
            print(f"Feature {feature}:")
            max_seqs = self.max_inds[:k, feature]
            min_seqs = self.min_inds[:k, feature]
            max_acts = self.features[max_seqs, :, feature].float()
            min_acts = self.features[min_seqs, :, feature].float()
            top = torch.stack([max_acts, min_acts]).abs().max()

            self.color_inputs(max_acts / top, self.sequences[max_seqs], largest=True, **kwargs)
            self.color_inputs(min_acts / top, self.sequences[min_seqs], largest=False, **kwargs)
            print()
