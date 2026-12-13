"""VIP Assignment 3: photometric stereo. Run: python main.py
Expects ps_utils.py next to this file and the .mat files in ./data."""
import os
import numpy as np
import matplotlib.pyplot as plt
import ps_utils

DATA, OUT = "data", "figures"


def woodham(J, S):
    """Least-squares albedo-scaled normals. J: (k, npix), S: (k, 3) -> M: (3, npix).
    For k = 3 and invertible S the pseudo-inverse equals the inverse."""
    return np.linalg.pinv(S) @ J


def ransac(J, S, threshold):
    """Robust estimate, one pixel at a time. Falls back to least squares
    for pixels where RANSAC returns no model."""
    np.random.seed(0)                      # reproducible figures
    M = woodham(J, S)
    failed = 0
    for p in range(J.shape[1]):
        res = ps_utils.ransac_3dvector((J[:, p], S), threshold, verbose=0)
        m = res[0] if isinstance(res, tuple) else res
        if m is None:
            failed += 1
        else:
            M[:, p] = np.ravel(m)
    print(f"    RANSAC fell back to least squares on {failed}/{J.shape[1]} pixels")
    return M


def to_fields(M, mask):
    """Split M into an albedo image and unit normal images n1, n2, n3."""
    rho = np.linalg.norm(M, axis=0)
    N = M / np.maximum(rho, 1e-12)
    N[:, rho < 1e-12] = np.array([[0.], [0.], [1.]])  # black pixels: face camera
    albedo = np.full(mask.shape, np.nan)
    albedo[mask] = rho
    fields = []
    for c in range(3):
        f = np.zeros(mask.shape)
        f[mask] = N[c]
        fields.append(f)
    return albedo, fields

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(tag, albedo, normals, mask):
    """Save albedo, normal components and three views of the depth map."""
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
    images = [albedo] + [np.where(mask, n, np.nan) for n in normals]
    for a, img, title in zip(ax, images, ["albedo", "n1", "n2", "n3"]):
        fig.colorbar(a.imshow(img, cmap="gray"), ax=a, shrink=0.7)
        a.set_title(title)
        a.axis("off")
    save(fig, tag + "_maps")

    z = ps_utils.unbiased_integrate(*normals, mask)
    y, x = np.mgrid[:mask.shape[0], :mask.shape[1]]
    fig = plt.figure(figsize=(12, 4))
    for i, (elev, azim) in enumerate([(90, -90), (45, -45), (30, -120)]):
        a = fig.add_subplot(1, 3, i + 1, projection="3d")
        a.plot_surface(x, y, z, cmap="viridis", linewidth=0)
        a.invert_yaxis()                    # image row 0 at the top
        a.set_box_aspect((np.ptp(x), np.ptp(y), max(np.nanmax(z) - np.nanmin(z), 1)))
        a.view_init(elev, azim)
        a.set_title(f"elev {elev}, azim {azim}")
    save(fig, tag + "_depth")


def run(name, threshold=None, smooth_iters=(), least_squares=True):
    print(name)
    I, mask, S = ps_utils.read_data_file(os.path.join(DATA, name + ".mat"))
    mask = mask.astype(bool)
    J = I.astype(float)[mask].T             # (k, number of masked pixels)

    if least_squares:
        report(name + "_woodham", *to_fields(woodham(J, S), mask), mask)
    if threshold is None:
        return

    albedo, normals = to_fields(ransac(J, S, threshold), mask)
    report(f"{name}_ransac{threshold:g}", albedo, normals, mask)
    for it in smooth_iters:
        # copies, so each run starts from the unsmoothed field
        smoothed = ps_utils.smooth_normal_field(
            *[n.copy() for n in normals], mask, iters=it)
        report(f"{name}_ransac{threshold:g}_smooth{it}", albedo, smoothed, mask)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    run("data/mat_vase")
    run("data/shiny_vase", threshold=2.0, smooth_iters=(50, 200, 1000))