"""
Synthetic geometry generators for testing bilinear autoencoders.

Each function generates points sampled from a geometric manifold and embeds them
into a higher-dimensional ambient space via random orthogonal projection.
"""

import math

import torch
from torch import Tensor


def random_orthogonal_matrix(
    n: int, m: int, device=None, dtype=None
) -> Tensor:
    """Generate a random orthogonal n x m matrix (n >= m) via QR decomposition."""
    A = torch.randn(n, m, device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(A)
    return Q


def embed(
    points: Tensor, d_ambient: int, noise: float = 0.0
) -> Tensor:
    """
    Embed points into ambient space via random orthogonal projection.

    Args:
        points: (n, d) tensor of points in d-dimensional space
        d_ambient: target dimension (must be >= d)
        noise: standard deviation of Gaussian noise to add

    Returns:
        (n, d_ambient) tensor of embedded points
    """
    d = points.shape[-1]
    assert d_ambient >= d, f"d_ambient ({d_ambient}) must be >= intrinsic dim ({d})"

    Q = random_orthogonal_matrix(d_ambient, d, device=points.device, dtype=points.dtype)
    embedded = points @ Q.T

    if noise > 0:
        embedded = embedded + noise * torch.randn_like(embedded)

    return embedded


# =============================================================================
# 1D Manifolds (curves)
# =============================================================================

def helix(
    n: int,
    d_ambient: int,
    turns: float = 3.0,
    radius: float = 1.0,
    pitch: float = 0.5,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a helix (1D manifold in 3D).

    Parametrization: (r*cos(t), r*sin(t), pitch*t) for t in [0, 2*pi*turns]

    Intrinsic dimension: 1
    Topology: R (line)
    """
    t = torch.linspace(0, 2 * math.pi * turns, n, device=device, dtype=dtype)
    x = radius * torch.cos(t)
    y = radius * torch.sin(t)
    z = pitch * t
    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


def trefoil_knot(
    n: int,
    d_ambient: int,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a trefoil knot (1D manifold in 3D).

    Parametrization:
        x = sin(t) + 2*sin(2t)
        y = cos(t) - 2*cos(2t)
        z = -sin(3t)

    Intrinsic dimension: 1
    Topology: S^1 (circle, but knotted)
    """
    t = torch.linspace(0, 2 * math.pi, n, device=device, dtype=dtype)
    x = torch.sin(t) + 2 * torch.sin(2 * t)
    y = torch.cos(t) - 2 * torch.cos(2 * t)
    z = -torch.sin(3 * t)
    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


def lissajous(
    n: int,
    d_ambient: int,
    a: float = 3.0,
    b: float = 2.0,
    delta: float = math.pi / 2,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a Lissajous curve (1D manifold in 2D).

    Parametrization: (sin(a*t + delta), sin(b*t))

    Intrinsic dimension: 1
    Topology: S^1 or R depending on a/b ratio
    """
    t = torch.linspace(0, 2 * math.pi, n, device=device, dtype=dtype)
    x = torch.sin(a * t + delta)
    y = torch.sin(b * t)
    points = torch.stack([x, y], dim=1)
    return embed(points, d_ambient, noise)


def linked_rings(
    n: int,
    d_ambient: int,
    radius: float = 1.0,
    separation: float = 0.5,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on two interlocking rings (two 1D manifolds in 3D).

    Creates a Hopf link - two circles that pass through each other.

    Intrinsic dimension: 1 (each ring)
    Topology: S^1 disjoint S^1 (linked)
    """
    n_per_ring = n // 2
    t1 = torch.linspace(0, 2 * math.pi, n_per_ring, device=device, dtype=dtype)
    t2 = torch.linspace(0, 2 * math.pi, n - n_per_ring, device=device, dtype=dtype)

    # Ring 1: in xy-plane, centered at origin
    ring1 = torch.stack([
        radius * torch.cos(t1),
        radius * torch.sin(t1),
        torch.zeros_like(t1),
    ], dim=1)

    # Ring 2: in xz-plane, offset in x
    ring2 = torch.stack([
        separation + radius * torch.cos(t2),
        torch.zeros_like(t2),
        radius * torch.sin(t2),
    ], dim=1)

    points = torch.cat([ring1, ring2], dim=0)
    return embed(points, d_ambient, noise)


def torus_knot(
    n: int,
    d_ambient: int,
    p: int = 2,
    q: int = 3,
    R: float = 2.0,
    r: float = 0.5,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a (p,q)-torus knot (1D manifold in 3D).

    A curve that winds p times around the torus hole and q times through it.
    p=2, q=3 gives a trefoil; p=2, q=5 gives a cinquefoil.

    Intrinsic dimension: 1
    Topology: S^1 (knotted)
    """
    t = torch.linspace(0, 2 * math.pi, n, device=device, dtype=dtype)
    x = (R + r * torch.cos(q * t)) * torch.cos(p * t)
    y = (R + r * torch.cos(q * t)) * torch.sin(p * t)
    z = r * torch.sin(q * t)
    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


# =============================================================================
# 2D Manifolds (surfaces)
# =============================================================================

def torus(
    n: int,
    d_ambient: int,
    R: float = 2.0,
    r: float = 0.5,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a torus (2D manifold in 3D).

    Parametrization:
        x = (R + r*cos(v)) * cos(u)
        y = (R + r*cos(v)) * sin(u)
        z = r * sin(v)

    Intrinsic dimension: 2
    Topology: T^2 = S^1 x S^1
    """
    sqrt_n = int(math.sqrt(n))
    u = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    v = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    u, v = torch.meshgrid(u, v, indexing='ij')
    u, v = u.flatten(), v.flatten()

    x = (R + r * torch.cos(v)) * torch.cos(u)
    y = (R + r * torch.cos(v)) * torch.sin(u)
    z = r * torch.sin(v)

    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


def clifford_torus(
    n: int,
    d_ambient: int,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on the Clifford torus (2D manifold in 4D).

    A flat torus embedded in 4D as the product of two circles:
        (cos(u)/sqrt(2), sin(u)/sqrt(2), cos(v)/sqrt(2), sin(v)/sqrt(2))

    Intrinsic dimension: 2
    Topology: T^2 (flat metric, unlike standard 3D torus)
    """
    sqrt_n = int(math.sqrt(n))
    u = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    v = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    u, v = torch.meshgrid(u, v, indexing='ij')
    u, v = u.flatten(), v.flatten()

    s = 1 / math.sqrt(2)
    x = s * torch.cos(u)
    y = s * torch.sin(u)
    z = s * torch.cos(v)
    w = s * torch.sin(v)

    points = torch.stack([x, y, z, w], dim=1)
    return embed(points, d_ambient, noise)


def sphere(
    n: int,
    d_ambient: int,
    radius: float = 1.0,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate uniformly distributed points on a 2-sphere (2D manifold in 3D).

    Uses rejection sampling for uniform distribution.

    Intrinsic dimension: 2
    Topology: S^2
    """
    # Uniform on sphere via normalized Gaussians
    points = torch.randn(n, 3, device=device, dtype=dtype)
    points = points / points.norm(dim=1, keepdim=True)
    points = radius * points
    return embed(points, d_ambient, noise)


def swiss_roll(
    n: int,
    d_ambient: int,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a Swiss roll (2D manifold in 3D).

    A classic manifold learning test case.

    Intrinsic dimension: 2
    Topology: R^2 (rectangle rolled up)
    """
    t = 1.5 * math.pi * (1 + 2 * torch.rand(n, device=device, dtype=dtype))
    height = 21 * torch.rand(n, device=device, dtype=dtype)

    x = t * torch.cos(t)
    y = height
    z = t * torch.sin(t)

    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


def mobius_strip(
    n: int,
    d_ambient: int,
    R: float = 2.0,
    w: float = 1.0,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a Mobius strip (2D manifold in 3D).

    Parametrization with u in [0, 2*pi], s in [-w/2, w/2]:
        x = (R + s*cos(u/2)) * cos(u)
        y = (R + s*cos(u/2)) * sin(u)
        z = s * sin(u/2)

    Intrinsic dimension: 2
    Topology: Non-orientable surface
    """
    sqrt_n = int(math.sqrt(n))
    u = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    s = torch.linspace(-w / 2, w / 2, sqrt_n, device=device, dtype=dtype)
    u, s = torch.meshgrid(u, s, indexing='ij')
    u, s = u.flatten(), s.flatten()

    x = (R + s * torch.cos(u / 2)) * torch.cos(u)
    y = (R + s * torch.cos(u / 2)) * torch.sin(u)
    z = s * torch.sin(u / 2)

    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


def klein_bottle(
    n: int,
    d_ambient: int,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a Klein bottle (2D manifold in 4D).

    The Klein bottle cannot be embedded in 3D without self-intersection,
    but can be embedded in 4D. Uses the "figure-8" immersion.

    Intrinsic dimension: 2
    Topology: Non-orientable, no boundary
    """
    sqrt_n = int(math.sqrt(n))
    u = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    v = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    u, v = torch.meshgrid(u, v, indexing='ij')
    u, v = u.flatten(), v.flatten()

    r = 4 * (1 - torch.cos(u) / 2)
    x = 6 * torch.cos(u) * (1 + torch.sin(u)) + r * torch.cos(u) * torch.cos(v)
    y = 16 * torch.sin(u) + r * torch.sin(u) * torch.cos(v)
    z = r * torch.sin(v) * torch.cos(u / 2)
    w = r * torch.sin(v) * torch.sin(u / 2)

    points = torch.stack([x, y, z, w], dim=1)
    # Normalize to reasonable scale
    points = points / points.std()
    return embed(points, d_ambient, noise)


def s_curve(
    n: int,
    d_ambient: int,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on an S-curve (2D manifold in 3D).

    A classic manifold learning test case - a 2D S-shaped surface.

    Intrinsic dimension: 2
    Topology: R^2
    """
    t = 3 * math.pi * (torch.rand(n, device=device, dtype=dtype) - 0.5)
    height = 2 * torch.rand(n, device=device, dtype=dtype)

    x = torch.sin(t)
    y = height
    z = torch.sign(t) * (torch.cos(t) - 1)

    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


def figure_eight(
    n: int,
    d_ambient: int,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on a figure-8 surface (2D manifold in 3D).

    A self-intersecting surface.

    Intrinsic dimension: 2
    Topology: Immersed surface with crossing
    """
    sqrt_n = int(math.sqrt(n))
    u = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    v = torch.linspace(0, 2 * math.pi, sqrt_n, device=device, dtype=dtype)
    u, v = torch.meshgrid(u, v, indexing='ij')
    u, v = u.flatten(), v.flatten()

    x = torch.cos(u) * torch.sin(2 * v)
    y = torch.sin(u) * torch.sin(2 * v)
    z = torch.sin(v)

    points = torch.stack([x, y, z], dim=1)
    return embed(points, d_ambient, noise)


# =============================================================================
# Higher-dimensional / Special
# =============================================================================

def hypersphere(
    n: int,
    d_ambient: int,
    d_intrinsic: int = 2,
    radius: float = 1.0,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate uniformly distributed points on an n-sphere.

    An d_intrinsic-sphere lives in (d_intrinsic + 1) dimensions.
    E.g., d_intrinsic=2 gives S^2 (surface of a ball in 3D).

    Intrinsic dimension: d_intrinsic
    Topology: S^d_intrinsic
    """
    native_dim = d_intrinsic + 1
    # Uniform on sphere via normalized Gaussians
    points = torch.randn(n, native_dim, device=device, dtype=dtype)
    points = points / points.norm(dim=1, keepdim=True)
    points = radius * points
    return embed(points, d_ambient, noise)


def gaussian_clusters(
    n: int,
    d_ambient: int,
    k: int = 5,
    cluster_std: float = 0.2,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points from k Gaussian clusters (for baseline comparison).

    Cluster centers are placed randomly in ambient space.

    Intrinsic dimension: 0 (approximately, when cluster_std is small)
    Topology: k discrete points (approximately)
    """
    # Random cluster centers
    centers = torch.randn(k, d_ambient, device=device, dtype=dtype)

    # Assign points to clusters
    labels = torch.randint(0, k, (n,), device=device)
    points = centers[labels] + cluster_std * torch.randn(n, d_ambient, device=device, dtype=dtype)

    if noise > 0:
        points = points + noise * torch.randn_like(points)

    return points


def orthogonal_planes(
    n: int,
    d_ambient: int,
    k: int = 3,
    d_plane: int = 2,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points from k random orthogonal subspaces.

    Each subspace is a d_plane-dimensional subspace of ambient space.

    Intrinsic dimension: d_plane (for each plane)
    """
    n_per_plane = n // k
    all_points = []

    for i in range(k):
        # Random orthogonal basis for this plane
        Q = random_orthogonal_matrix(d_ambient, d_plane, device=device, dtype=dtype)
        # Random points in the plane
        coords = torch.randn(n_per_plane if i < k - 1 else n - len(all_points) * n_per_plane,
                            d_plane, device=device, dtype=dtype)
        points = coords @ Q.T
        all_points.append(points)

    points = torch.cat(all_points, dim=0)

    if noise > 0:
        points = points + noise * torch.randn_like(points)

    return points


def concentric_spheres(
    n: int,
    d_ambient: int,
    radii: tuple[float, ...] = (1.0, 2.0),
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points on multiple concentric spheres.

    Useful for testing whether autoencoders can separate nested manifolds.

    Intrinsic dimension: 2 (for each sphere)
    Topology: Multiple disjoint S^2
    """
    k = len(radii)
    n_per_sphere = n // k
    all_points = []

    for i, r in enumerate(radii):
        count = n_per_sphere if i < k - 1 else n - sum(len(p) for p in all_points)
        points = torch.randn(count, 3, device=device, dtype=dtype)
        points = r * points / points.norm(dim=1, keepdim=True)
        all_points.append(points)

    points = torch.cat(all_points, dim=0)
    return embed(points, d_ambient, noise)


def random_manifold(
    n: int,
    d_ambient: int,
    d_intrinsic: int = 2,
    noise: float = 0.0,
    device='cuda',
    dtype=torch.float32,
) -> Tensor:
    """
    Generate points from a random smooth manifold via neural network mapping.

    Uses a small random MLP to map from intrinsic to ambient space,
    creating a smooth but arbitrary manifold.

    Intrinsic dimension: d_intrinsic
    """
    # Random MLP mapping
    hidden = 32
    W1 = torch.randn(d_intrinsic, hidden, device=device, dtype=dtype) / math.sqrt(d_intrinsic)
    W2 = torch.randn(hidden, hidden, device=device, dtype=dtype) / math.sqrt(hidden)
    W3 = torch.randn(hidden, d_ambient, device=device, dtype=dtype) / math.sqrt(hidden)

    # Sample in intrinsic space
    z = torch.randn(n, d_intrinsic, device=device, dtype=dtype)

    # Map through MLP
    h = torch.tanh(z @ W1)
    h = torch.tanh(h @ W2)
    points = h @ W3

    if noise > 0:
        points = points + noise * torch.randn_like(points)

    return points
