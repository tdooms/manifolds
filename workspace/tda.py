# %%
import pandas as pd
import ripser
import matplotlib.pyplot as plt
from persim import plot_diagrams

# Load point cloud
df = pd.read_feather("public/data/year-circle.feather")
X = df[["x", "y", "z"]].values

# Check data scale
print(f"Data range: {X.min():.3f} to {X.max():.3f}")
print(f"Std per axis: {X.std(axis=0)}")

# %%
# Filter to high-density points (the circle) using KDE
import numpy as np
from sklearn.neighbors import KernelDensity

np.random.seed(42)
kde = KernelDensity(bandwidth=0.05).fit(X)  # tune bandwidth to data scale
density = kde.score_samples(X)
circle_mask = density > np.percentile(density, 80)
X_circle = X[circle_mask]
print(f"Filtered to {len(X_circle)} high-density points ({100*len(X_circle)/len(X):.1f}%)")

# Subsample for speed
idx = np.random.choice(len(X_circle), size=min(2000, len(X_circle)), replace=False)
X_sub = X_circle[idx]

# Compute persistent homology (H0 = connected components, H1 = loops/circles)
result = ripser.ripser(X_sub, maxdim=1)
dgms = result["dgms"]

# Plot persistence diagrams
plot_diagrams(dgms, show=True)
plt.title("Persistence Diagram")
plt.savefig("workspace/persistence_diagram.png", dpi=150)
plt.show()

# Print summary
print(f"Points: {len(X)}")
print(f"H0 features (components): {len(dgms[0])}")
print(f"H1 features (loops): {len(dgms[1])}")

# Most persistent H1 feature (the circle)
if len(dgms[1]) > 0:
    lifetimes = dgms[1][:, 1] - dgms[1][:, 0]
    most_persistent = dgms[1][lifetimes.argmax()]
    print(f"Most persistent loop: birth={most_persistent[0]:.3f}, death={most_persistent[1]:.3f}")
# %%