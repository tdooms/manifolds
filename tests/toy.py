# %%
%load_ext autoreload
%autoreload 2

import math
import torch
import plotly.express as px
import pandas as pd

from itertools import product
from umap import UMAP
from sklearn.decomposition import PCA
from tqdm import tqdm
from torch.optim import Muon, Adam
from torch.optim.lr_scheduler import LinearLR

from utils.geometries import torus, swiss_roll, klein_bottle, gaussian_clusters, embed, random_orthogonal_matrix
from autoencoders import Autoencoder

def train(
    points: torch.Tensor,
    kind: str = "mixed",
    version: int = 1,
    d_features: int | None = None,
    d_composites: int | None = None,
    alpha: float = 0.1,
    beta: float = 0.0,
    max_steps: int = 1024,
    device: str = 'cuda',
    verbose: bool = False
) -> float:
    """Train autoencoder and return final MSE."""
    d_ambient = points.size(-1)
    
    params = dict(d_model=d_ambient, d_features=d_features, d_composites=d_composites, alpha=alpha, beta=beta)
    autoencoder = Autoencoder.from_config(kind, version=version, **params).to(device)

    muon = Muon([p for p in autoencoder.parameters() if p.ndim >= 2], lr=0.03, weight_decay=0)
    adam = Adam([p for p in autoencoder.parameters() if p.ndim < 2], lr=0.001, weight_decay=0)
    scheduler = LinearLR(muon, start_factor=1.0, end_factor=0.0, total_iters=max_steps)

    mask = torch.ones(len(points), device=device)

    history = []
    iterator = tqdm(range(max_steps), desc="Training") if verbose else range(max_steps)
    for step in iterator:
        muon.zero_grad()
        adam.zero_grad()

        scale = torch.tensor(min(1.0, step / 64), device=device)
        loss, metrics = autoencoder.loss_fn(points, mask, scale)

        loss.backward()
        muon.step()
        adam.step()
        scheduler.step()
        
        history.append({'step': step, 'loss': loss.item(), 'mse': metrics['mse'].item(), 'reg': metrics['reg'].item()})
        # progress.set_description(f"loss={loss.item():.4f} mse={metrics['mse'].item():.4f} reg={metrics['reg'].item():.4f}")

    return autoencoder, pd.DataFrame(history)


def analyze_feature_directions(autoencoder, points):
    """Extract and visualize feature directions in input space."""
    left_W = autoencoder.left.weight.detach()
    right_W = autoencoder.right.weight.detach()
    left_b = autoencoder.left.bias.detach()
    right_b = autoencoder.right.bias.detach()

    with torch.no_grad():
        left_proj = points @ left_W.T + left_b
        right_proj = points @ right_W.T + right_b
        features = autoencoder(points)

    return dict(
        left_W=left_W, right_W=right_W,
        left_b=left_b, right_b=right_b,
        left_proj=left_proj, right_proj=right_proj,
        features=features
    )


def analyze_attribution(autoencoder, points):
    """Compute per-point feature attribution."""
    with torch.no_grad():
        f = autoencoder(points)
        feature_contrib = f.abs()

        if hasattr(autoencoder, 'down'):
            h = f @ autoencoder.down.weight.T
            g = h @ autoencoder.down.weight
            bottleneck_loss = (f - g).square().sum(-1)
            return dict(features=f, composites=h, reconstructed=g,
                       bottleneck_loss=bottleneck_loss, feature_contrib=feature_contrib)

        return dict(features=f, feature_contrib=feature_contrib)


def analyze_bottleneck(autoencoder, points):
    """Analyze bottleneck representation geometry."""
    if not hasattr(autoencoder, 'down'):
        return None

    with torch.no_grad():
        f = autoencoder(points)
        h = f @ autoencoder.down.weight.T
        g = h @ autoencoder.down.weight
        U, S, Vh = torch.linalg.svd(autoencoder.down.weight)
        h_var = h.var(dim=0)

    return dict(composites=h, reconstructed=g, singular_values=S,
                composite_variance=h_var, down_weight=autoencoder.down.weight.detach())


def compare_architectures(points, d_features=12, d_composites=6, **train_kwargs):
    """Train both architectures and compare mechanistically."""
    vanilla_ae, vanilla_hist = train(points, kind="vanilla", d_features=d_features, **train_kwargs)
    mixed_ae, mixed_hist = train(points, kind="mixed", d_features=d_features,
                                  d_composites=d_composites, **train_kwargs)

    vanilla_analysis = analyze_feature_directions(vanilla_ae, points)
    mixed_analysis = analyze_feature_directions(mixed_ae, points)
    mixed_bottleneck = analyze_bottleneck(mixed_ae, points)

    vanilla_usage = (vanilla_analysis['features'].abs() > 0.1).float().mean(0)
    mixed_usage = (mixed_analysis['features'].abs() > 0.1).float().mean(0)

    return dict(
        vanilla=dict(ae=vanilla_ae, history=vanilla_hist, analysis=vanilla_analysis, usage=vanilla_usage),
        mixed=dict(ae=mixed_ae, history=mixed_hist, analysis=mixed_analysis,
                   bottleneck=mixed_bottleneck, usage=mixed_usage)
    )


# %%
# =============================================================================
# Data Generation: Torus
# =============================================================================

n_samples = 2000
d_ambient = 8
R, r = 2.0, 0.5  # major and minor radius

# Generate torus using utils/geometries
# points = torus(n=n_samples, d_ambient=d_ambient, R=R, r=r)
# points = swiss_roll(n_samples, d_ambient=d_ambient, noise=0.0)
# points = klein_bottle(n_samples, d_ambient=d_ambient, noise=0.0)
points = gaussian_clusters(n_samples, d_ambient=d_ambient, k=20, cluster_std=0.05)
color = torch.arange(points.size(0))

# %%
# =============================================================================
# Sweep: d_features x architecture
# =============================================================================

results = []
for kind, d_features in tqdm(product(["vanilla", "mixed"], [2, 4, 6, 8, 10, 12, 14, 16])):
    _, history = train(points, kind=kind, d_features=d_features, d_composites=20, max_steps=512)
    results.append({'kind': kind, 'd_features': d_features, 'mse': history['mse'].iloc[-1]})
df = pd.DataFrame(results)

fig = px.line(df, x='d_features', y='mse', color='kind', markers=True, template='plotly_white')
fig.update_layout(font=dict(size=12, family='Fira Sans', weight=600))
fig.show()

# %%
# =============================================================================
# Latent Space Visualization: Features
# =============================================================================

autoencoder, history = train(points, kind="mixed", d_features=12, d_composites=12, alpha=0.1, verbose=True)
px.line(history, x='step', y=['mse', 'reg'], title='').show()

with torch.no_grad():
    features = autoencoder(points).cpu().numpy()

# PCA on feature space
pca = PCA(n_components=3).fit_transform(features)

fig = px.scatter_3d(
    x=pca[:, 0],
    y=pca[:, 1],
    z=pca[:, 2],
    color=color.numpy(),
    color_continuous_scale='hsv',
    title='Feature Space: PCA to 3D (colored by u coordinate)',
    template='plotly_white'
)
fig.update_traces(marker_size=2)
fig.show()

# UMAP on feature space
umap = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(features)

fig = px.scatter(
    x=umap[:, 0],
    y=umap[:, 1],
    color=color.numpy(),
    color_continuous_scale='hsv',
    title='Feature Space: UMAP to 2D (colored by u coordinate)',
    template='plotly_white'
)
fig.update_traces(marker_size=3)
fig.show()

# %%
# =============================================================================
# Input Visualization: PCA to 3D
# =============================================================================

pca_3d = PCA(n_components=3)
points_pca3d = pca_3d.fit_transform(points.cpu().numpy())

fig = px.scatter_3d(
    x=points_pca3d[:, 0],
    y=points_pca3d[:, 1],
    z=points_pca3d[:, 2],
    color=color.numpy(),
    color_continuous_scale='hsv',
    title='Input Data: PCA to 3D (colored by u coordinate)',
    template='plotly_white'
)
fig.update_traces(marker_size=2)
fig.show()

# =============================================================================
# Input Visualization: UMAP to 2D
# =============================================================================

reducer = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
umap = reducer.fit_transform(points.cpu().numpy())

fig = px.scatter(
    x=umap[:, 0],
    y=umap[:, 1],
    color=color.numpy(),
    color_continuous_scale='hsv',
    title='Input Data: UMAP to 2D (colored by u coordinate)',
    labels={'color': 'u'}
)
fig.update_traces(marker_size=3)
fig.show()
# %%
# =============================================================================
# Bottleneck Visualization (if using mixed autoencoder)
# =============================================================================

if hasattr(autoencoder, 'down'):
    with torch.no_grad():
        feats = autoencoder(points)
        # Project features through bottleneck
        bottleneck = (feats @ autoencoder.down.weight.T).cpu().numpy()

    print(f"Bottleneck shape: {bottleneck.shape}")

    # The bottleneck should capture the 2D intrinsic structure
    fig = px.scatter_3d(
        x=bottleneck[:, 0],
        y=bottleneck[:, 1],
        z=bottleneck[:, 2],
        color=color.numpy(),
        color_continuous_scale='hsv',
        title='Bottleneck Space (2D) - should capture torus structure',
        labels={'color': 'u', 'x': 'Bottleneck dim 1', 'y': 'Bottleneck dim 2'}
    )
    fig.update_traces(marker_size=3)
    fig.show()

    # Also color by v coordinate
    fig = px.scatter_3d(
        x=bottleneck[:, 0],
        y=bottleneck[:, 1],
        z=bottleneck[:, 2],
        color=color.numpy(),
        color_continuous_scale='hsv',
        title='Bottleneck Space (2D) - colored by v coordinate',
        labels={'color': 'v', 'x': 'Bottleneck dim 1', 'y': 'Bottleneck dim 2'}
    )
    fig.update_traces(marker_size=3)
    fig.show()

# %%
# =============================================================================
# Mechanistic Analysis: Compare Vanilla vs Mixed
# =============================================================================

points = swiss_roll(n_samples, d_ambient=d_ambient)
color = torch.arange(points.size(0))

comparison = compare_architectures(points, d_features=12, d_composites=6, max_steps=1024)

# Training curves
fig = px.line(pd.concat([
    comparison['vanilla']['history'].assign(kind='vanilla'),
    comparison['mixed']['history'].assign(kind='mixed')
]), x='step', y='mse', color='kind', template='plotly_white', title='Training: Vanilla vs Mixed')
fig.show()

# %%
# Feature usage comparison
usage_df = pd.DataFrame({
    'feature': list(range(12)) * 2,
    'usage': torch.cat([comparison['vanilla']['usage'], comparison['mixed']['usage']]).cpu().numpy(),
    'kind': ['vanilla'] * 12 + ['mixed'] * 12
})
fig = px.bar(usage_df, x='feature', y='usage', color='kind', barmode='group',
             template='plotly_white', title='Feature Usage (% points with |f| > 0.1)')
fig.show()

# %%
# Visualize individual feature activations on the manifold
points_pca = PCA(n_components=3).fit_transform(points.cpu().numpy())

for kind in ['vanilla', 'mixed']:
    features = comparison[kind]['analysis']['features'].cpu().numpy()
    for i in range(min(4, features.shape[1])):  # Show first 4 features
        fig = px.scatter_3d(
            x=points_pca[:, 0], y=points_pca[:, 1], z=points_pca[:, 2],
            color=features[:, i], color_continuous_scale='RdBu', color_continuous_midpoint=0,
            template='plotly_white', title=f'{kind.title()} Feature {i}'
        )
        fig.update_traces(marker_size=2)
        fig.show()

# %%
# Bottleneck analysis (mixed only)
bottleneck = comparison['mixed']['bottleneck']
composites = bottleneck['composites'].cpu().numpy()

print(f"Singular values of down.weight: {bottleneck['singular_values'].cpu().numpy()}")
print(f"Composite variance: {bottleneck['composite_variance'].cpu().numpy()}")

# Visualize composite space
if composites.shape[1] >= 3:
    fig = px.scatter_3d(
        x=composites[:, 0], y=composites[:, 1], z=composites[:, 2],
        color=color.numpy(), color_continuous_scale='hsv',
        template='plotly_white', title='Mixed: Composite Space (first 3 dims)'
    )
    fig.update_traces(marker_size=2)
    fig.show()

# %%
