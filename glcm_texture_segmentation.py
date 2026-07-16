"""
glcm_texture_segmentation.py
============================

The texture round-trip, in Python:

    visible texture  ->  GLCM signature  ->  point in feature space  ->  localization
    (pixels)             (Haralick vec)      (a row in feature stack)    (label painted
                                                                          back on image)

Pipeline
--------
1. Quantize the image to a small number of gray levels (GLCMs blow up with
   256 levels and get noisy; 8-16 is standard).
2. Slide a window across the image. At every window position, build a
   gray-level co-occurrence matrix with ``skimage.feature.graycomatrix`` and
   reduce it to a handful of Haralick descriptors with ``graycoprops`` (plus
   entropy, computed by hand). That descriptor vector is the window's
   *signature*.
3. Stacked over all positions, those vectors form a per-window feature stack:
   every window is now a point in feature space.
4. Cluster the points (k-means, unsupervised) or classify them against known
   prototype signatures (nearest-signature, supervised). Paint the resulting
   label back onto each window's footprint -> texture segmentation /
   localization.

Run ``python glcm_texture_segmentation.py`` with no arguments for a self-
contained demo on a synthesized multi-texture scene. Pass an image path to run
it on your own grayscale image:

    python glcm_texture_segmentation.py path/to/image.png --k 5 --window 32 --stride 8
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.cluster import KMeans

# Haralick descriptors we pull straight from graycoprops, plus 'entropy',
# which graycoprops does not compute, so we add it by hand below.
GRAYCOPROP_FEATURES = ("contrast", "homogeneity", "energy", "correlation")
FEATURE_NAMES = GRAYCOPROP_FEATURES + ("entropy",)


# --------------------------------------------------------------------------- #
# 1. quantization                                                             #
# --------------------------------------------------------------------------- #
def quantize(gray: np.ndarray, levels: int = 8) -> np.ndarray:
    """Scale a float/uint image into ``levels`` integer bins [0, levels-1]."""
    g = gray.astype(np.float64)
    lo, hi = float(g.min()), float(g.max())
    if hi - lo < 1e-12:
        return np.zeros(g.shape, dtype=np.uint8)
    q = np.floor((g - lo) / (hi - lo) * levels).astype(int)
    return np.clip(q, 0, levels - 1).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 2. one window -> one signature                                              #
# --------------------------------------------------------------------------- #
ANGLE_TAGS = ("0", "45", "90", "135")


def signature_feature_names(angles, directional):
    """Names for the vector glcm_signature returns under the given settings."""
    if not directional:
        return FEATURE_NAMES
    tags = ANGLE_TAGS[: len(angles)]
    names = [f"{p}@{t}" for p in GRAYCOPROP_FEATURES for t in tags]
    names += [f"entropy@{t}" for t in tags]
    return tuple(names)


def glcm_signature(
    patch_q: np.ndarray,
    levels: int = 8,
    distances=(1,),
    angles=(0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
    directional: bool = False,
) -> np.ndarray:
    """Reduce a quantized patch to a Haralick feature vector.

    The GLCM is built symmetric + normalized. With ``directional=False`` (the
    default, matching the interactive demo) the four principal angles are
    averaged into a compact rotation-robust 5-vector aligned with
    ``FEATURE_NAMES``. With ``directional=True`` each Haralick property is kept
    per angle, so anisotropic textures such as vertical vs. diagonal stripes
    stay separable.
    """
    glcm = graycomatrix(
        patch_q,
        distances=list(distances),
        angles=list(angles),
        levels=levels,
        symmetric=True,
        normed=True,
    )  # shape: (levels, levels, n_dist, n_angle)

    # per-angle entropy (graycoprops has no 'entropy'); average over distances
    p = glcm.astype(np.float64)
    nz = p > 0
    plogp = np.zeros_like(p)
    plogp[nz] = -p[nz] * np.log2(p[nz])
    entropy_by_angle = plogp.sum(axis=(0, 1)).mean(axis=0)   # (n_angle,)

    if directional:
        feats = []
        for prop in GRAYCOPROP_FEATURES:
            feats.extend(graycoprops(glcm, prop).mean(axis=0))  # per angle
        feats.extend(entropy_by_angle)
        return np.asarray(feats, dtype=np.float64)

    feats = [graycoprops(glcm, prop).mean() for prop in GRAYCOPROP_FEATURES]
    feats.append(float(entropy_by_angle.mean()))
    return np.asarray(feats, dtype=np.float64)


# --------------------------------------------------------------------------- #
# 3. sliding window -> per-window feature stack                               #
# --------------------------------------------------------------------------- #
@dataclass
class FeatureStack:
    features: np.ndarray          # (n_windows, n_features)
    grid_shape: tuple             # (rows, cols) of window centers
    centers: np.ndarray           # (n_windows, 2) -> (y, x) center in image px
    window: int
    stride: int
    image_shape: tuple            # (H, W)
    feature_names: tuple = field(default=FEATURE_NAMES)


def feature_stack(
    gray: np.ndarray,
    window: int = 32,
    stride: int = 8,
    levels: int = 8,
    distances=(1,),
    angles=(0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
    directional: bool = False,
) -> FeatureStack:
    """Slide ``window`` over the image with step ``stride`` and stack signatures."""
    q = quantize(gray, levels)
    H, W = q.shape
    half = window // 2
    # pad by reflection so windows are valid right up to the border
    qp = np.pad(q, half, mode="reflect")

    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    rows, cols = len(ys), len(xs)
    names = signature_feature_names(angles, directional)

    feats = np.empty((rows * cols, len(names)), dtype=np.float64)
    centers = np.empty((rows * cols, 2), dtype=np.int32)

    k = 0
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            patch = qp[y : y + window, x : x + window]  # padded coords
            feats[k] = glcm_signature(patch, levels, distances, angles, directional)
            centers[k] = (y, x)
            k += 1

    return FeatureStack(feats, (rows, cols), centers, window, stride, (H, W), names)


# --------------------------------------------------------------------------- #
# standardization + label upsampling                                          #
# --------------------------------------------------------------------------- #
def standardize(features: np.ndarray, ref: np.ndarray | None = None):
    """Z-score columns so no single Haralick feature dominates the distance.

    Pass ``ref`` to standardize with statistics learned elsewhere (e.g. use the
    scene's stats to normalize prototype signatures).
    """
    src = features if ref is None else ref
    mu = src.mean(axis=0)
    sd = src.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (features - mu) / sd, mu, sd


def labels_to_image(labels: np.ndarray, fs: FeatureStack) -> np.ndarray:
    """Paint one label per window back onto a full-resolution label image."""
    rows, cols = fs.grid_shape
    grid = labels.reshape(rows, cols)
    H, W = fs.image_shape
    ys = np.arange(0, H, fs.stride)
    xs = np.arange(0, W, fs.stride)
    # nearest window center for every pixel
    yi = np.clip(np.searchsorted(ys, np.arange(H)) , 0, rows - 1)
    xi = np.clip(np.searchsorted(xs, np.arange(W)), 0, cols - 1)
    return grid[np.ix_(yi, xi)]


# --------------------------------------------------------------------------- #
# 4a. unsupervised segmentation (k-means)                                     #
# --------------------------------------------------------------------------- #
def segment_kmeans(fs: FeatureStack, k: int = 5, seed: int = 0):
    """Cluster window signatures with k-means. Returns (label_image, model, Xz)."""
    Xz, _, _ = standardize(fs.features)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xz)
    return labels_to_image(km.labels_, fs), km, Xz


# --------------------------------------------------------------------------- #
# 4b. supervised localization (nearest signature)                             #
# --------------------------------------------------------------------------- #
def segment_nearest(fs: FeatureStack, prototype_features: np.ndarray):
    """Assign each window to the nearest prototype signature.

    ``prototype_features`` is (n_proto, n_features) in *raw* feature units;
    everything is standardized with the scene's own statistics so the match is
    scale-balanced. Returns (label_image, distances_image).
    """
    Xz, mu, sd = standardize(fs.features)
    Pz = (prototype_features - mu) / sd                     # same frame
    # squared euclidean distance from every window to every prototype
    d2 = ((Xz[:, None, :] - Pz[None, :, :]) ** 2).sum(axis=2)  # (n_win, n_proto)
    labels = d2.argmin(axis=1)
    nearest_d = np.sqrt(d2.min(axis=1))
    return labels_to_image(labels, fs), labels_to_image_float(nearest_d, fs)


def labels_to_image_float(values: np.ndarray, fs: FeatureStack) -> np.ndarray:
    rows, cols = fs.grid_shape
    grid = values.reshape(rows, cols)
    H, W = fs.image_shape
    ys = np.arange(0, H, fs.stride)
    xs = np.arange(0, W, fs.stride)
    yi = np.clip(np.searchsorted(ys, np.arange(H)), 0, rows - 1)
    xi = np.clip(np.searchsorted(xs, np.arange(W)), 0, cols - 1)
    return grid[np.ix_(yi, xi)]


def prototype_signature(patch_gray: np.ndarray, levels=8,
                        distances=(1,),
                        angles=(0.0, np.pi/4, np.pi/2, 3*np.pi/4),
                        directional=False) -> np.ndarray:
    """Signature of a clean prototype patch, computed the same way as windows."""
    q = quantize(patch_gray, levels)
    return glcm_signature(q, levels, distances, angles, directional)


def prototype_signature_windowed(patch_gray: np.ndarray, window: int,
                                 levels=8, n_samples=9,
                                 distances=(1,),
                                 angles=(0.0, np.pi/4, np.pi/2, 3*np.pi/4),
                                 directional=False):
    """Average signature over several ``window``-sized crops of a clean texture.

    Matching the crop size to the sliding-window size keeps the GLCM statistics
    comparable, which sharply improves nearest-signature matching.
    """
    h, w = patch_gray.shape
    rng = np.random.default_rng(0)
    sigs = []
    for _ in range(n_samples):
        y = rng.integers(0, max(1, h - window + 1))
        x = rng.integers(0, max(1, w - window + 1))
        crop = patch_gray[y:y + window, x:x + window]
        sigs.append(prototype_signature(crop, levels, distances, angles, directional))
    return np.mean(sigs, axis=0)


# --------------------------------------------------------------------------- #
# demo: synthesize a multi-texture scene                                      #
# --------------------------------------------------------------------------- #
def _texture(kind: str, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == "checker":
        s = 3
        base = ((xx // s + yy // s) % 2).astype(float)
    elif kind == "vstripes":
        base = 0.5 + 0.45 * np.sin(2 * np.pi * xx / 5)
    elif kind == "dstripes":
        base = 0.5 + 0.45 * np.sin(2 * np.pi * (xx + yy) / 7)
    elif kind == "speckle":
        base = rng.random((h, w))
    elif kind == "blobs":
        coarse = rng.random((max(2, h // 8), max(2, w // 8)))
        base = np.kron(coarse, np.ones((8, 8)))[:h, :w]
    else:  # gradient
        base = (xx + yy) / (w + h - 2)
    return np.clip(base + (rng.random((h, w)) - 0.5) * 0.05, 0, 1)


TEX_KINDS = ["checker", "vstripes", "dstripes", "speckle", "blobs", "gradient"]


def synthesize_scene(size=256, seed=7):
    """Voronoi-tiled scene of the six textures + ground-truth region map."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    n_seeds = 12
    sy = rng.integers(0, size, n_seeds)
    sx = rng.integers(0, size, n_seeds)
    stex = np.array([i % len(TEX_KINDS) for i in range(n_seeds)])
    rng.shuffle(stex)
    d = (yy[..., None] - sy) ** 2 + (xx[..., None] - sx) ** 2
    region = stex[d.argmin(axis=2)]                         # ground-truth labels
    patches = {k: _texture(k, size, size, np.random.default_rng(100 + i))
               for i, k in enumerate(TEX_KINDS)}
    scene = np.zeros((size, size))
    for i, k in enumerate(TEX_KINDS):
        scene[region == i] = patches[k][region == i]
    return scene, region


# --------------------------------------------------------------------------- #
# main / demo                                                                 #
# --------------------------------------------------------------------------- #
def _demo(out_png: str, size=256, window=32, stride=8, levels=8, k=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from sklearn.decomposition import PCA

    scene, region = synthesize_scene(size=size)
    print(f"scene {scene.shape}, window={window}, stride={stride}, levels={levels}")

    # directional=True keeps per-angle features so vertical / diagonal stripes
    # don't collapse into the same signature.
    fs = feature_stack(scene, window=window, stride=stride, levels=levels,
                       directional=True)
    print(f"feature stack: {fs.features.shape[0]} windows x "
          f"{fs.features.shape[1]} features (per-angle Haralick)")

    # --- unsupervised ---
    seg, km, Xz = segment_kmeans(fs, k=k)

    # --- supervised: prototype signatures from clean patches, cropped to the
    #     same window size the sliding scan uses so the statistics line up ---
    protos = np.stack([
        prototype_signature_windowed(
            _texture(kd, 128, 128, np.random.default_rng(555 + i)),
            window=window, levels=levels, directional=True)
        for i, kd in enumerate(TEX_KINDS)
    ])
    near_label, near_dist = segment_nearest(fs, protos)

    # locate two specific textures to mirror the interactive demo
    tA, tB = TEX_KINDS.index("vstripes"), TEX_KINDS.index("speckle")

    # 2D view of feature space via PCA, colored by k-means cluster
    pca = PCA(n_components=2).fit(Xz)
    P2 = pca.transform(Xz)

    fig, ax = plt.subplots(2, 3, figsize=(13.5, 9))
    fig.patch.set_facecolor("#0E1418")
    seg_cmap = ListedColormap(plt.cm.tab10(np.linspace(0, 1, 10))[:max(k, 6)])

    def style(a, title):
        a.set_title(title, color="#DCE4EA", fontsize=11)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color("#2A3742")

    ax[0, 0].imshow(scene, cmap="gray"); style(ax[0, 0], "01  scene (visible texture)")
    ax[0, 1].imshow(region, cmap=seg_cmap); style(ax[0, 1], "ground-truth regions")

    ax[0, 2].set_facecolor("#0a0f13")
    ax[0, 2].scatter(P2[:, 0], P2[:, 1], c=km.labels_, cmap=seg_cmap, s=10)
    style(ax[0, 2], "03  feature space (PCA of signatures)")
    ax[0, 2].set_xticks([]); ax[0, 2].set_yticks([])

    ax[1, 0].imshow(seg, cmap=seg_cmap); style(ax[1, 0], f"04  k-means segmentation (k={k})")

    ovl = np.dstack([scene] * 3)
    mA = (near_label == tA)
    ovl_a = ovl.copy(); ovl_a[mA] = [0.91, 0.70, 0.30]
    ax[1, 1].imshow(ovl_a); style(ax[1, 1], f"localize '{TEX_KINDS[tA]}' (nearest-signature)")

    ovl_b = ovl.copy(); mB = (near_label == tB)
    ovl_b[mB] = [0.31, 0.82, 0.77]
    ax[1, 2].imshow(ovl_b); style(ax[1, 2], f"localize '{TEX_KINDS[tB]}' (nearest-signature)")

    # accuracy of nearest-signature vs ground truth
    acc = float((near_label == region).mean())
    fig.suptitle(f"GLCM texture round-trip   ·   nearest-signature pixel accuracy = {acc:.1%}",
                 color="#E9B44C", fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=130, facecolor=fig.get_facecolor())
    print(f"nearest-signature pixel accuracy vs ground truth: {acc:.1%}")
    print(f"saved -> {out_png}")


def main():
    ap = argparse.ArgumentParser(description="GLCM sliding-window texture segmentation")
    ap.add_argument("image", nargs="?", help="grayscale image path (omit for synthetic demo)")
    ap.add_argument("--k", type=int, default=6, help="k-means clusters")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--levels", type=int, default=8, help="gray levels for quantization")
    ap.add_argument("--out", default="glcm_segmentation.png")
    args = ap.parse_args()

    if args.image is None:
        _demo(args.out, window=args.window, stride=args.stride,
              levels=args.levels, k=args.k)
        return

    from skimage.io import imread
    from skimage.color import rgb2gray
    img = imread(args.image)
    if img.ndim == 3:
        img = rgb2gray(img)
    fs = feature_stack(img, window=args.window, stride=args.stride, levels=args.levels)
    seg, km, _ = segment_kmeans(fs, k=args.k)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("input"); ax[0].axis("off")
    ax[1].imshow(seg, cmap="tab10"); ax[1].set_title(f"k-means seg (k={args.k})"); ax[1].axis("off")
    fig.tight_layout(); fig.savefig(args.out, dpi=130)
    print(f"segmented {img.shape} -> {args.out}")


if __name__ == "__main__":
    main()
