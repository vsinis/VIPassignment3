import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    import ps_utils

    return Path, mo, np, plt, ps_utils


@app.cell
def _(mo):
    mo.md("""
    # Assignment 3: Photometric stereo

    Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd830), Lennart Moritz Reh (rqj141)
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Setup: data

    The datasets are in `data/`. Each file holds the images `I` (m, n, k), the
    binary `mask` (m, n) and the light directions `S` (k, 3). The helper
    functions come from `ps_utils.py`, provided with the assignment.
    """)


@app.cell
def _(Path, ps_utils):
    DATA_DIR = Path(__file__).parent / "data"
    FIG_DIR = Path(__file__).parent / "figures"


    def load(name):
        """Load a dataset from data/ and return I, mask, S."""
        return ps_utils.read_data_file(str(DATA_DIR / name))

    return FIG_DIR, load


@app.cell
def _(mo):
    mo.md("""
    ## 1. A bit of modeling

    Brief answers: Lambert's law, self-shadows, cast shadows, limitations of Lambert's law, Woodham's estimate of albedo and normals, and the use of RANSAC compared with least squares. These go in the report; no code needed.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. Beethoven

    3 images, (semi-)synthetic. Build J of shape (3, nz), solve M = S⁻¹J, show the albedo as a 2D image, normalise M to get n1, n2, n3, integrate to depth and show it from several viewpoints.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. mat_vase

    3 images, synthetic. Same steps as Beethoven.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. shiny_vase

    3 images, synthetic, with specular highlights. Woodham as above and comment; then RANSAC per pixel (threshold at most 2.0), albedo and normals, comparison with Woodham; then `smooth_normal_field` with different `iters`.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. shiny_vase2

    22 images, synthetic, with specular highlights. Woodham with the pseudo-inverse M = S†J and comment; then RANSAC (threshold at most 2.0), comparison, and smoothing with different `iters`.
    """)


@app.cell
def _(load, np):
    # I holds 22 images, mask the vase pixels and S one light direction per row
    sv2_I, sv2_mask, sv2_S = load("shiny_vase2")
    sv2_nz = np.where(sv2_mask > 0)

    # J has one row per image and one column per vase pixel, shape (22, nz)
    sv2_J = sv2_I[sv2_nz].T.astype(float)

    def sv2_split(M):
        """Split M (3, nz) into the albedo (column lengths) and the unit normals."""
        rho = np.linalg.norm(M, axis=0)
        return rho, M / rho

    def sv2_image(values, background=np.nan):
        """Put one value per vase pixel back into a 2D image."""
        img = np.full(sv2_mask.shape, background, dtype=float)
        img[sv2_nz] = values
        return img

    def sv2_normal_images(N):
        """Return n1, n2, n3 as images, with the normal (0, 0, 1) outside the mask."""
        return sv2_image(N[0], 0), sv2_image(N[1], 0), sv2_image(N[2], 1)

    # Woodham: S is not square, so the pseudo-inverse gives the least-squares M
    sv2_rho_w, sv2_N_w = sv2_split(np.linalg.pinv(sv2_S) @ sv2_J)
    return (
        sv2_J,
        sv2_N_w,
        sv2_S,
        sv2_image,
        sv2_mask,
        sv2_normal_images,
        sv2_nz,
        sv2_rho_w,
        sv2_split,
    )


@app.cell
def _(np, ps_utils, sv2_J, sv2_N_w, sv2_S, sv2_rho_w, sv2_split):
    import random as _random

    # RANSAC replaces the pseudo-inverse and estimates M one pixel at a time
    _random.seed(0)  # ps_utils samples with the random module, so this makes runs repeatable
    _M = np.zeros((3, sv2_J.shape[1]))
    _n_inliers = np.zeros(sv2_J.shape[1])
    for _i in range(sv2_J.shape[1]):
        _M[:, _i], _inliers, _ = ps_utils.ransac_3dvector((sv2_J[:, _i], sv2_S), threshold=2.0, verbose=0)
        _n_inliers[_i] = len(_inliers)
    sv2_rho_r, sv2_N_r = sv2_split(_M)
    print(f"RANSAC: {_n_inliers.mean():.1f} inliers of 22 on average")

    def sv2_angle(A, B):
        """Angle in degrees between the unit normals in the columns of A and B."""
        return np.degrees(np.arccos(np.clip((A * B).sum(axis=0), -1, 1)))

    for _name, _rho in [("Woodham", sv2_rho_w), ("RANSAC", sv2_rho_r)]:
        print(f"{_name}: albedo min {_rho.min():.0f}, median {np.median(_rho):.0f}, max {_rho.max():.0f}")
    _angle = sv2_angle(sv2_N_w, sv2_N_r)
    print(f"angle between Woodham and RANSAC normals: median {np.median(_angle):.2f}, max {_angle.max():.1f} degrees")
    return sv2_N_r, sv2_angle, sv2_rho_r


@app.cell
def _(FIG_DIR, plt, sv2_N_r, sv2_N_w, sv2_image, sv2_rho_r, sv2_rho_w):
    # Albedo and normals, Woodham in the top row and RANSAC in the bottom row, on the same scales
    _fig, _axes = plt.subplots(2, 4, figsize=(13, 6.5), layout="constrained")
    for _row, _rho, _N, _name in zip(_axes, [sv2_rho_w, sv2_rho_r], [sv2_N_w, sv2_N_r], ["Woodham", "RANSAC"]):
        _im_rho = _row[0].imshow(sv2_image(_rho), cmap="gray", vmin=100, vmax=220)
        _row[0].set_title(f"Albedo, {_name}")
        for _k in range(3):
            _im_n = _row[_k + 1].imshow(sv2_image(_N[_k]), cmap="gray", vmin=-1, vmax=1)
            _row[_k + 1].set_title(f"$n_{_k + 1}$, {_name}")
    for _ax in _axes.flat:
        _ax.axis("off")
    _fig.colorbar(_im_rho, ax=_axes[:, 0], fraction=0.046)
    _fig.colorbar(_im_n, ax=_axes[:, 3], fraction=0.046)
    _fig.savefig(FIG_DIR / "shiny_vase2_albedo_normals.png", dpi=150, bbox_inches="tight")
    _fig


@app.cell
def _(np, ps_utils, sv2_N_r, sv2_angle, sv2_mask, sv2_normal_images, sv2_nz):
    # Smooth the RANSAC normals with increasing numbers of iterations
    sv2_smooth = {}
    for _iters in [10, 100, 1000]:
        _n = ps_utils.smooth_normal_field(*sv2_normal_images(sv2_N_r), sv2_mask, iters=_iters)
        sv2_smooth[_iters] = np.array([c[sv2_nz] for c in _n])
        _angle = sv2_angle(sv2_smooth[_iters], sv2_N_r)
        print(f"{_iters} iters: normals change by {_angle.mean():.2f} degrees on average, {_angle.max():.1f} at most")
    return (sv2_smooth,)


@app.cell
def _(FIG_DIR, np, plt, ps_utils, sv2_N_r, sv2_N_w, sv2_mask, sv2_normal_images, sv2_smooth):
    # Integrate each normal field to depth and draw it from the front and from the side
    _fields = {"Woodham": sv2_N_w, "RANSAC": sv2_N_r, "RANSAC, 1000 iters": sv2_smooth[1000]}
    _views = {"front": (0, -90), "side": (0, 0)}
    _light = np.array([0.4, -0.4, 1.0]) / np.linalg.norm([0.4, -0.4, 1.0])
    _rows, _cols = np.mgrid[0:sv2_mask.shape[0], 0:sv2_mask.shape[1]]

    _fig = plt.figure(figsize=(15, 4))
    for _i, (_name, _N) in enumerate(_fields.items()):
        _z = ps_utils.unbiased_integrate(*sv2_normal_images(_N), sv2_mask)
        print(f"{_name}: depth range {np.nanmax(_z) - np.nanmin(_z):.1f} pixels")
        # Lambert shading with the slopes of the depth map, so errors in the surface are visible
        _dy, _dx = np.gradient(_z)
        _shade = (-_light[0] * _dx - _light[1] * _dy + _light[2]) / np.sqrt(_dx**2 + _dy**2 + 1)
        _shade = np.nan_to_num(np.clip(_shade, 0, 1))
        for _j, (_view, (_elev, _azim)) in enumerate(_views.items()):
            _ax = _fig.add_subplot(1, 6, 3 * _j + _i + 1, projection="3d")
            _ax.plot_surface(_cols, -_z, -_rows, facecolors=plt.cm.gray(_shade),
                             rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
            _ax.view_init(elev=_elev, azim=_azim)
            _ax.set_aspect("equal")
            _ax.set_title(f"{_name},\n{_view}", fontsize=11)
            _ax.axis("off")
    _fig.subplots_adjust(wspace=0)
    _fig.savefig(FIG_DIR / "shiny_vase2_depth.png", dpi=150, bbox_inches="tight")
    _fig


@app.cell
def _(mo):
    mo.md(r"""
    **Woodham.** We have 22 images, so $S$ is not square and we use the pseudo-inverse, $M = S^{\dagger}J$. The vase should have the same albedo everywhere, but the result goes from 106 to 216, with a median of 180. There are two problems. First, the highlights are brighter than Lambert's law allows. Least squares uses all 22 images, so the highlights change the result: they give bright spots in the albedo, marks in the normals and small dents in the surface. Second, the albedo is too low near the edges, mostly on the right. There, some lights are behind the surface. The model predicts a negative value but the image shows 0, and least squares makes the albedo smaller to fit these zeros.

    **RANSAC.** We expected RANSAC to work better, because highlights and shadows affect only a few of the 22 images at each pixel. The other images agree with each other, so RANSAC can find the wrong ones and ignore them. We used a threshold of 2.0, and on average 21.4 of the 22 images were inliers. The albedo is now almost constant, from 175 to 183, and the marks and the dents disappear. For most pixels the normals are the same as with Woodham. They are different at the highlights and near the edges, by up to 17°.

    **Smoothing.** We smoothed the RANSAC normals with 10, 100 and 1000 iterations. On average the normals changed by 0.13°, 0.51° and 2.64°, mostly near the edges. The RANSAC normals have almost no noise, so smoothing does not improve them. With 1000 iterations the vase becomes flatter: its depth range goes from 63.6 to 59.3 pixels.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 6. Buddha

    10 images, real. Woodham with the pseudo-inverse; then RANSAC with threshold at least 25.0 (experiment with it), and smoothing with different `iters`.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 7. face

    27 images, real. RANSAC with threshold 10.0, then smoothing with different `iters`. Report the results.
    """)


@app.cell
def _():
    # TODO
    return


if __name__ == "__main__":
    app.run()
