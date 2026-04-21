import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage import img_as_float

from src.dwt import (
    dwt2D,
    idwt2D,
    vectorRepresentation,
    scaleRepresentation,
    dwt2D_compression,
)

# ============================================================
# Paramètres
# ============================================================
WAVENAME = "db8"
DEC_LEVEL = 2
NBINS = 120


# ============================================================
# Fonctions utilitaires
# ============================================================
def second_local_min_from_right(abs_vec: np.ndarray, nbins: int = 120):
    """
    Trouve le 2e minimum local en partant de la droite
    dans l'histogramme log-log des amplitudes non nulles.

    Retourne :
        x_min, y_min, hist, bins, bin_centers
    """
    abs_vec_nonzero = abs_vec[abs_vec > 0]

    xmin = abs_vec_nonzero.min()
    xmax = abs_vec_nonzero.max()
    bins = np.logspace(np.log10(xmin), np.log10(xmax), nbins)

    hist, bin_edges = np.histogram(abs_vec_nonzero, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    local_minima = []
    for i in range(len(hist) - 2, 0, -1):  # droite -> gauche
        if hist[i] < hist[i - 1] and hist[i] < hist[i + 1]:
            local_minima.append(i)

    if len(local_minima) >= 2:
        min_idx = local_minima[1]
    elif len(local_minima) == 1:
        min_idx = local_minima[0]
    else:
        min_idx = np.argmin(hist)

    x_min = bin_centers[min_idx]
    y_min = hist[min_idx]

    return x_min, y_min, hist, bins, bin_centers


def compress_from_threshold(
    x: np.ndarray,
    wavename: str,
    threshold: float,
    dec_level: int
):
    """
    Reconstruit une image après avoir annulé tous les coefficients
    d'amplitude inférieure au seuil.
    """
    coeff = dwt2D(x, wavename, dec_level=dec_level)
    vec = vectorRepresentation(coeff).copy()

    vec[np.abs(vec) < threshold] = 0.0
    kept = np.count_nonzero(vec)

    coeff_thresh = scaleRepresentation(vec, x.shape, dec_level=dec_level)
    reconstructed = idwt2D(coeff_thresh, wavename)

    return np.clip(reconstructed, 0.0, 1.0), kept


def shrink_coefficients(vec: np.ndarray, threshold: float) -> np.ndarray:
    """
    Atténue les coefficients :
    sign(c) * max(|c| - threshold, 0)
    """
    return np.sign(vec) * np.maximum(np.abs(vec) - threshold, 0.0)


def denoise_from_threshold(
    x: np.ndarray,
    wavename: str,
    threshold: float,
    dec_level: int,
    mode: str = "zero"
):
    """
    Débruitage par seuillage dans le domaine des ondelettes.

    mode = "zero"   : on annule les coefficients sous le seuil
    mode = "shrink" : on réduit leur amplitude
    """
    coeff = dwt2D(x, wavename, dec_level=dec_level)
    vec = vectorRepresentation(coeff).copy()

    if mode == "zero":
        vec[np.abs(vec) < threshold] = 0.0
    elif mode == "shrink":
        vec = shrink_coefficients(vec, threshold)
    else:
        raise ValueError("mode doit valoir 'zero' ou 'shrink'")

    kept = np.count_nonzero(vec)

    coeff_thresh = scaleRepresentation(vec, x.shape, dec_level=dec_level)
    reconstructed = idwt2D(coeff_thresh, wavename)

    return np.clip(reconstructed, 0.0, 1.0), kept


def plot_histogram(abs_vec, bins, x_min, y_min, title):
    """
    Affiche un histogramme log-log avec le minimum local marqué.
    """
    data = abs_vec[abs_vec > 0]

    plt.figure(figsize=(7, 4))
    plt.hist(data, bins=bins, log=True)
    plt.xscale("log")

    plt.scatter(x_min, y_min, color="red", s=60, zorder=3)
    plt.text(
        x_min,
        y_min,
        f"{x_min:.2e}",
        color="red",
        fontsize=10,
        ha="left",
        va="bottom"
    )

    plt.title(title)
    plt.xlabel(r"$|c_i|$")
    plt.ylabel("Nombre de coefficients")
    plt.grid(alpha=0.25, which="both")
    plt.tight_layout()
    plt.show()


# ============================================================
# Chargement des images
# ============================================================
original = img_as_float(imread("./imgs/camera.png", as_gray=True))
image_bruitee = img_as_float(imread("./imgs/noisy.png", as_gray=True))


# ============================================================
# Transformées en ondelettes
# ============================================================
coefs_orig = dwt2D(original, WAVENAME, dec_level=DEC_LEVEL)
vec_orig = vectorRepresentation(coefs_orig)
abs_vec_orig = np.abs(vec_orig)

coefs_bruit = dwt2D(image_bruitee, WAVENAME, dec_level=DEC_LEVEL)
vec_bruit = vectorRepresentation(coefs_bruit)
abs_vec_bruit = np.abs(vec_bruit)


# ============================================================
# Histogrammes
# ============================================================
x_min_orig, y_min_orig, hist_orig, bins_orig, centers_orig = second_local_min_from_right(
    abs_vec_orig, nbins=NBINS
)
x_min_bruit, y_min_bruit, hist_bruit, bins_bruit, centers_bruit = second_local_min_from_right(
    abs_vec_bruit, nbins=NBINS
)

plot_histogram(
    abs_vec_orig,
    bins_orig,
    x_min_orig,
    y_min_orig,
    "Histogramme (log-log) - image originale"
)
print(f"Originale : 2e minimum local en partant de la droite = {x_min_orig:.6e}")

plot_histogram(
    abs_vec_bruit,
    bins_bruit,
    x_min_bruit,
    y_min_bruit,
    "Histogramme (log-log) - image bruitée"
)
print(f"Image bruitée : 2e minimum local en partant de la droite = {x_min_bruit:.6e}")


# ============================================================
# Différence des histogrammes
# ============================================================
data_orig = abs_vec_orig[abs_vec_orig > 0]
data_bruit = abs_vec_bruit[abs_vec_bruit > 0]

xmin_common = min(data_orig.min(), data_bruit.min())
xmax_common = max(data_orig.max(), data_bruit.max())
common_bins = np.logspace(np.log10(xmin_common), np.log10(xmax_common), NBINS)

hist_orig_common, _ = np.histogram(data_orig, bins=common_bins)
hist_bruit_common, _ = np.histogram(data_bruit, bins=common_bins)
diff_hist = hist_bruit_common - hist_orig_common
bin_centers_common = (common_bins[:-1] + common_bins[1:]) / 2

plt.figure(figsize=(10, 6))
plt.bar(
    bin_centers_common,
    diff_hist,
    width=np.diff(common_bins),
    color="purple",
    alpha=0.7,
    edgecolor="black",
    label="Excès de coefficients dus au bruit"
)
plt.xscale("log")
plt.axhline(0, color="black", linewidth=1)
plt.title("Différence des histogrammes : image bruitée - image originale")
plt.xlabel(r"Amplitude $|c_i|$")
plt.ylabel("Différence du nombre de coefficients")
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# Compression de l'image originale
# ============================================================
compression_rates = [0.01, 0.05, 0.10, 0.20]

plt.figure(figsize=(17, 4))
plt.subplot(1, len(compression_rates) + 2, 1)
plt.imshow(original, cmap="gray")
plt.title("Originale")
plt.axis("off")

print("\nRésultats de compression sur l'image originale :")

for i, rate in enumerate(compression_rates, start=2):
    k = int(rate * original.size)
    compressed = dwt2D_compression(original, WAVENAME, k, dec_level=DEC_LEVEL)
    mse_val = np.mean((original - compressed) ** 2)

    print(f" - Taux conservé = {100 * rate:>4.0f}% | k = {k:>6d} | MSE = {mse_val:.6e}")

    plt.subplot(1, len(compression_rates) + 2, i)
    plt.imshow(compressed, cmap="gray")
    plt.title(f"{int(100 * rate)}% coeffs\nMSE={mse_val:.2e}")
    plt.axis("off")

compressed_min_orig, kept_min_orig = compress_from_threshold(
    original, WAVENAME, x_min_orig, dec_level=DEC_LEVEL
)
mse_min_orig = np.mean((original - compressed_min_orig) ** 2)

print(
    f" - Seuil histogramme = {x_min_orig:.6e} | "
    f"coeffs gardés = {kept_min_orig:>6d} ({100 * kept_min_orig / vec_orig.size:.2f}%) | "
    f"MSE = {mse_min_orig:.6e}"
)

plt.subplot(1, len(compression_rates) + 2, len(compression_rates) + 2)
plt.imshow(compressed_min_orig, cmap="gray")
plt.title(f"Seuil histo\nMSE={mse_min_orig:.2e}")
plt.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# Débruitage de l'image bruitée
# ============================================================
mse_noisy = np.mean((original - image_bruitee) ** 2)
print(f"\nMSE image bruitée vs originale = {mse_noisy:.6e}")

threshold_factors = np.linspace(0.1, 2.0, 8)

# ----------------------------
# Méthode 1 : annulation
# ----------------------------
best_mse_zero = mse_noisy
best_img_zero = image_bruitee
best_T_zero = None

print("\nDébruitage par annulation des petits coefficients :")
for alpha in threshold_factors:
    T = alpha * x_min_bruit
    denoised, kept = denoise_from_threshold(
        image_bruitee,
        WAVENAME,
        T,
        DEC_LEVEL,
        mode="zero"
    )
    mse_val = np.mean((original - denoised) ** 2)

    print(
        f" - alpha = {alpha:.2f} | T = {T:.6e} | "
        f"coeffs gardés = {kept:>6d} ({100 * kept / vec_bruit.size:.2f}%) | "
        f"MSE = {mse_val:.6e}"
    )

    if mse_val < best_mse_zero:
        best_mse_zero = mse_val
        best_img_zero = denoised
        best_T_zero = T


# ----------------------------
# Méthode 2 : atténuation
# ----------------------------
best_mse_shrink = mse_noisy
best_img_shrink = image_bruitee
best_T_shrink = None

shrink_results = []
shrink_mse = []

print("\nDébruitage par atténuation des coefficients :")
for alpha in threshold_factors:
    T = alpha * x_min_bruit
    denoised, kept = denoise_from_threshold(
        image_bruitee,
        WAVENAME,
        T,
        DEC_LEVEL,
        mode="shrink"
    )
    mse_val = np.mean((original - denoised) ** 2)

    shrink_results.append((alpha, T, denoised, mse_val, kept))
    shrink_mse.append(mse_val)

    print(
        f" - alpha = {alpha:.2f} | T = {T:.6e} | "
        f"coeffs non nuls = {kept:>6d} ({100 * kept / vec_bruit.size:.2f}%) | "
        f"MSE = {mse_val:.6e}"
    )

    if mse_val < best_mse_shrink:
        best_mse_shrink = mse_val
        best_img_shrink = denoised
        best_T_shrink = T


# ============================================================
# Comparaison visuelle des résultats avec atténuation
# ============================================================
plt.figure(figsize=(16, 4))

plt.subplot(1, len(shrink_results) + 1, 1)
plt.imshow(image_bruitee, cmap="gray")
plt.title(f"Bruitée\nMSE={mse_noisy:.2e}")
plt.axis("off")

for i, (alpha, T, img_soft, mse_val, kept) in enumerate(shrink_results, start=2):
    plt.subplot(1, len(shrink_results) + 1, i)
    plt.imshow(img_soft, cmap="gray")
    plt.title(f"{alpha:.2f} × Tmin\nMSE={mse_val:.2e}")
    plt.axis("off")

plt.suptitle("Comparaison des résultats avec atténuation des coefficients", fontsize=14)
plt.tight_layout()
plt.show()


# ============================================================
# Courbe MSE pour l'atténuation
# ============================================================
plt.figure(figsize=(7, 4))
plt.plot(threshold_factors, shrink_mse, marker="o")
plt.axhline(mse_noisy, linestyle="--", label="Image bruitée")
plt.xlabel(r"Facteur multiplicatif $\alpha$")
plt.ylabel("MSE par rapport à l'image originale")
plt.title("Influence du seuil pour l'atténuation des coefficients")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# Comparaison finale
# ============================================================
best_global_mse = mse_noisy
best_global_img = image_bruitee
best_global_method = "Aucune amélioration"
best_global_T = None

if best_mse_zero < best_global_mse:
    best_global_mse = best_mse_zero
    best_global_img = best_img_zero
    best_global_method = "Annulation des petits coefficients"
    best_global_T = best_T_zero

if best_mse_shrink < best_global_mse:
    best_global_mse = best_mse_shrink
    best_global_img = best_img_shrink
    best_global_method = "Atténuation des coefficients"
    best_global_T = best_T_shrink

plt.figure(figsize=(16, 4))

plt.subplot(1, 4, 1)
plt.imshow(original, cmap="gray")
plt.title("Originale")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(image_bruitee, cmap="gray")
plt.title(f"Bruitée\nMSE={mse_noisy:.2e}")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(best_img_zero, cmap="gray")
if best_T_zero is None:
    plt.title("Annulation\naucune amélioration")
else:
    plt.title(f"Annulation\nT={best_T_zero:.2e}\nMSE={best_mse_zero:.2e}")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(best_img_shrink, cmap="gray")
if best_T_shrink is None:
    plt.title("Atténuation\naucune amélioration")
else:
    plt.title(f"Atténuation\nT={best_T_shrink:.2e}\nMSE={best_mse_shrink:.2e}")
plt.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# Synthèse finale
# ============================================================
print("\nSynthèse des résultats :")
print(f" - MSE initiale (image bruitée) : {mse_noisy:.6e}")

if best_T_zero is None:
    print(" - Annulation des petits coefficients : aucune amélioration")
else:
    print(f" - Meilleur résultat par annulation : T = {best_T_zero:.6e}, MSE = {best_mse_zero:.6e}")

if best_T_shrink is None:
    print(" - Atténuation des coefficients : aucune amélioration")
else:
    print(f" - Meilleur résultat par atténuation : T = {best_T_shrink:.6e}, MSE = {best_mse_shrink:.6e}")

print(f" - Meilleure méthode globale : {best_global_method}")
if best_global_T is not None:
    print(f" - Seuil correspondant : {best_global_T:.6e}")
print(f" - Meilleure MSE obtenue : {best_global_mse:.6e}")

gain = 100.0 * (mse_noisy - best_global_mse) / mse_noisy
print(f" - Gain relatif : {gain:.2f}%")


import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage import img_as_float

from src.dwt import (
    dwt2D,
    idwt2D,
    vectorRepresentation,
    scaleRepresentation,
    dwt2D_compression,
)

# ============================================================
# Paramètres
# ============================================================
WAVENAME = "db8"
DEC_LEVEL = 2
NBINS = 120


# ============================================================
# Fonctions utilitaires
# ============================================================
def second_local_min_from_right(abs_vec: np.ndarray, nbins: int = 120):
    """
    Trouve le 2e minimum local en partant de la droite
    dans l'histogramme log-log des amplitudes non nulles.

    Retourne :
        x_min, y_min, hist, bins, bin_centers
    """
    abs_vec_nonzero = abs_vec[abs_vec > 0]

    xmin = abs_vec_nonzero.min()
    xmax = abs_vec_nonzero.max()
    bins = np.logspace(np.log10(xmin), np.log10(xmax), nbins)

    hist, bin_edges = np.histogram(abs_vec_nonzero, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    local_minima = []
    for i in range(len(hist) - 2, 0, -1):  # droite -> gauche
        if hist[i] < hist[i - 1] and hist[i] < hist[i + 1]:
            local_minima.append(i)

    if len(local_minima) >= 2:
        min_idx = local_minima[1]
    elif len(local_minima) == 1:
        min_idx = local_minima[0]
    else:
        min_idx = np.argmin(hist)

    x_min = bin_centers[min_idx]
    y_min = hist[min_idx]

    return x_min, y_min, hist, bins, bin_centers


def plot_histogram(abs_vec, bins, x_min, y_min, title):
    """
    Affiche un histogramme log-log avec le minimum local marqué.
    """
    data = abs_vec[abs_vec > 0]

    plt.figure(figsize=(7, 4))
    plt.hist(data, bins=bins, log=True)
    plt.xscale("log")

    plt.scatter(x_min, y_min, color="red", s=60, zorder=3)
    plt.text(
        x_min,
        y_min,
        f"{x_min:.2e}",
        color="red",
        fontsize=10,
        ha="left",
        va="bottom"
    )

    plt.title(title)
    plt.xlabel(r"$|c_i|$")
    plt.ylabel("Nombre de coefficients")
    plt.grid(alpha=0.25, which="both")
    plt.tight_layout()
    plt.show()


def compress_from_threshold(
    x: np.ndarray,
    wavename: str,
    threshold: float,
    dec_level: int
):
    """
    Reconstruit une image après avoir annulé tous les coefficients
    d'amplitude inférieure au seuil.
    """
    coeff = dwt2D(x, wavename, dec_level=dec_level)
    vec = vectorRepresentation(coeff).copy()

    vec[np.abs(vec) < threshold] = 0.0
    kept = np.count_nonzero(vec)

    coeff_thresh = scaleRepresentation(vec, x.shape, dec_level=dec_level)
    reconstructed = idwt2D(coeff_thresh, wavename)

    return np.clip(reconstructed, 0.0, 1.0), kept


def attenuate_coefficients(vec: np.ndarray, threshold: float, beta: float) -> np.ndarray:
    """
    Atténuation paramétrée des coefficients.

    Pour les coefficients suffisamment grands (|c| >= threshold),
    on applique :
        sign(c) * max(|c| - beta * threshold, 0)

    beta contrôle l'intensité de l'atténuation :
    - beta petit  -> faible atténuation
    - beta grand  -> atténuation plus forte
    """
    out = np.zeros_like(vec)
    mask = np.abs(vec) >= threshold
    out[mask] = np.sign(vec[mask]) * np.maximum(np.abs(vec[mask]) - beta * threshold, 0.0)
    return out


def denoise_with_attenuation(
    x: np.ndarray,
    wavename: str,
    threshold: float,
    beta: float,
    dec_level: int
):
    """
    Débruitage par annulation des petits coefficients puis atténuation
    des coefficients conservés.
    """
    coeff = dwt2D(x, wavename, dec_level=dec_level)
    vec = vectorRepresentation(coeff).copy()

    vec = attenuate_coefficients(vec, threshold, beta)
    kept = np.count_nonzero(vec)

    coeff_new = scaleRepresentation(vec, x.shape, dec_level=dec_level)
    reconstructed = idwt2D(coeff_new, wavename)

    return np.clip(reconstructed, 0.0, 1.0), kept


# ============================================================
# Chargement des images
# ============================================================
original = img_as_float(imread("./imgs/camera.png", as_gray=True))
image_bruitee = img_as_float(imread("./imgs/noisy.png", as_gray=True))


# ============================================================
# Transformées en ondelettes
# ============================================================
coefs_orig = dwt2D(original, WAVENAME, dec_level=DEC_LEVEL)
vec_orig = vectorRepresentation(coefs_orig)
abs_vec_orig = np.abs(vec_orig)

coefs_bruit = dwt2D(image_bruitee, WAVENAME, dec_level=DEC_LEVEL)
vec_bruit = vectorRepresentation(coefs_bruit)
abs_vec_bruit = np.abs(vec_bruit)


# ============================================================
# Histogrammes
# ============================================================
x_min_orig, y_min_orig, hist_orig, bins_orig, centers_orig = second_local_min_from_right(
    abs_vec_orig, nbins=NBINS
)
x_min_bruit, y_min_bruit, hist_bruit, bins_bruit, centers_bruit = second_local_min_from_right(
    abs_vec_bruit, nbins=NBINS
)

plot_histogram(
    abs_vec_orig,
    bins_orig,
    x_min_orig,
    y_min_orig,
    "Histogramme (log-log) - image originale"
)
print(f"Originale : 2e minimum local en partant de la droite = {x_min_orig:.6e}")

plot_histogram(
    abs_vec_bruit,
    bins_bruit,
    x_min_bruit,
    y_min_bruit,
    "Histogramme (log-log) - image bruitée"
)
print(f"Image bruitée : 2e minimum local en partant de la droite = {x_min_bruit:.6e}")


# ============================================================
# Différence des histogrammes
# ============================================================
data_orig = abs_vec_orig[abs_vec_orig > 0]
data_bruit = abs_vec_bruit[abs_vec_bruit > 0]

xmin_common = min(data_orig.min(), data_bruit.min())
xmax_common = max(data_orig.max(), data_bruit.max())
common_bins = np.logspace(np.log10(xmin_common), np.log10(xmax_common), NBINS)

hist_orig_common, _ = np.histogram(data_orig, bins=common_bins)
hist_bruit_common, _ = np.histogram(data_bruit, bins=common_bins)
diff_hist = hist_bruit_common - hist_orig_common
bin_centers_common = (common_bins[:-1] + common_bins[1:]) / 2

plt.figure(figsize=(10, 6))
plt.bar(
    bin_centers_common,
    diff_hist,
    width=np.diff(common_bins),
    color="purple",
    alpha=0.7,
    edgecolor="black",
    label="Excès de coefficients dus au bruit"
)
plt.xscale("log")
plt.axhline(0, color="black", linewidth=1)
plt.title("Différence des histogrammes : image bruitée - image originale")
plt.xlabel(r"Amplitude $|c_i|$")
plt.ylabel("Différence du nombre de coefficients")
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# Compression de l'image originale
# ============================================================
compression_rates = [0.01, 0.05, 0.10, 0.20]

plt.figure(figsize=(17, 4))
plt.subplot(1, len(compression_rates) + 2, 1)
plt.imshow(original, cmap="gray")
plt.title("Originale")
plt.axis("off")

print("\nRésultats de compression sur l'image originale :")

for i, rate in enumerate(compression_rates, start=2):
    k = int(rate * original.size)
    compressed = dwt2D_compression(original, WAVENAME, k, dec_level=DEC_LEVEL)
    mse_val = np.mean((original - compressed) ** 2)

    print(f" - Taux conservé = {100 * rate:>4.0f}% | k = {k:>6d} | MSE = {mse_val:.6e}")

    plt.subplot(1, len(compression_rates) + 2, i)
    plt.imshow(compressed, cmap="gray")
    plt.title(f"{int(100 * rate)}% coeffs\nMSE={mse_val:.2e}")
    plt.axis("off")

compressed_min_orig, kept_min_orig = compress_from_threshold(
    original, WAVENAME, x_min_orig, dec_level=DEC_LEVEL
)
mse_min_orig = np.mean((original - compressed_min_orig) ** 2)

print(
    f" - Seuil histogramme = {x_min_orig:.6e} | "
    f"coeffs gardés = {kept_min_orig:>6d} ({100 * kept_min_orig / vec_orig.size:.2f}%) | "
    f"MSE = {mse_min_orig:.6e}"
)

plt.subplot(1, len(compression_rates) + 2, len(compression_rates) + 2)
plt.imshow(compressed_min_orig, cmap="gray")
plt.title(f"Seuil histo\nMSE={mse_min_orig:.2e}")
plt.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# Comparaison seuil / atténuation sur l'image bruitée
# ============================================================
mse_noisy = np.mean((original - image_bruitee) ** 2)
print(f"\nMSE image bruitée vs originale = {mse_noisy:.6e}")

threshold_factors = [0.5, 0.75, 1.0, 1.25, 1.5]
attenuation_levels = [0.25, 0.50, 0.75, 1.00]

mse_grid = np.zeros((len(attenuation_levels), len(threshold_factors)))
best_images_by_beta = []
best_mse_att = mse_noisy
best_img_att = image_bruitee
best_T_att = None
best_beta_att = None

print("\nComparaison des seuils et des niveaux d'atténuation :")
for i, beta in enumerate(attenuation_levels):
    best_local_mse = np.inf
    best_local_img = None
    best_local_alpha = None
    best_local_T = None

    for j, alpha in enumerate(threshold_factors):
        T = alpha * x_min_bruit

        denoised, kept = denoise_with_attenuation(
            image_bruitee,
            WAVENAME,
            T,
            beta,
            DEC_LEVEL
        )

        mse_val = np.mean((original - denoised) ** 2)
        mse_grid[i, j] = mse_val

        print(
            f"beta = {beta:.2f} | alpha = {alpha:.2f} | "
            f"T = {T:.6e} | coeffs non nuls = {kept:>6d} "
            f"({100 * kept / vec_bruit.size:.2f}%) | MSE = {mse_val:.6e}"
        )

        if mse_val < best_local_mse:
            best_local_mse = mse_val
            best_local_img = denoised
            best_local_alpha = alpha
            best_local_T = T

        if mse_val < best_mse_att:
            best_mse_att = mse_val
            best_img_att = denoised
            best_T_att = T
            best_beta_att = beta

    best_images_by_beta.append(
        (beta, best_local_alpha, best_local_T, best_local_mse, best_local_img)
    )


# ============================================================
# Graphe MSE pour comparer seuils et atténuations
# ============================================================
plt.figure(figsize=(8, 5))

for i, beta in enumerate(attenuation_levels):
    plt.plot(
        threshold_factors,
        mse_grid[i],
        marker="o",
        label=f"Atténuation = {beta:.2f}"
    )

plt.axhline(mse_noisy, linestyle="--", label="Image bruitée")
plt.xlabel(r"Facteur sur le seuil $\alpha$")
plt.ylabel("MSE par rapport à l'image originale")
plt.title("Comparaison des seuils et des niveaux d'atténuation")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# Comparaison visuelle des meilleurs résultats pour chaque
# niveau d'atténuation
# ============================================================
plt.figure(figsize=(18, 4))

plt.subplot(1, len(best_images_by_beta) + 2, 1)
plt.imshow(original, cmap="gray")
plt.title("Originale")
plt.axis("off")

plt.subplot(1, len(best_images_by_beta) + 2, 2)
plt.imshow(image_bruitee, cmap="gray")
plt.title(f"Bruitée\nMSE={mse_noisy:.2e}")
plt.axis("off")

for idx, (beta, alpha, T, mse_val, img_best) in enumerate(best_images_by_beta, start=3):
    plt.subplot(1, len(best_images_by_beta) + 2, idx)
    plt.imshow(img_best, cmap="gray")
    plt.title(f"β={beta:.2f}\nα={alpha:.2f}\nMSE={mse_val:.2e}")
    plt.axis("off")

plt.suptitle("Meilleur résultat pour chaque niveau d'atténuation", fontsize=14)
plt.tight_layout()
plt.show()


# ============================================================
# Comparaison finale
# ============================================================
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(original, cmap="gray")
plt.title("Originale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(image_bruitee, cmap="gray")
plt.title(f"Bruitée\nMSE={mse_noisy:.2e}")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(best_img_att, cmap="gray")
if best_T_att is None:
    plt.title("Aucune amélioration")
else:
    plt.title(f"Meilleur résultat\nβ={best_beta_att:.2f}\nT={best_T_att:.2e}\nMSE={best_mse_att:.2e}")
plt.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# Synthèse finale
# ============================================================
print("\nSynthèse des résultats :")
print(f" - MSE initiale (image bruitée) : {mse_noisy:.6e}")

if best_T_att is None:
    print(" - Aucun test n'améliore l'image bruitée.")
else:
    print(f" - Meilleur niveau d'atténuation : beta = {best_beta_att:.2f}")
    print(f" - Meilleur seuil : T = {best_T_att:.6e}")
    print(f" - Meilleure MSE obtenue : {best_mse_att:.6e}")

gain = 100.0 * (mse_noisy - best_mse_att) / mse_noisy
print(f" - Gain relatif : {gain:.2f}%")