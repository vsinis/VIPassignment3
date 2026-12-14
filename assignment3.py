import marimo

__generated_with = "0.25.2"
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
    return


@app.cell
def _(mo):
    mo.md("""
    ## Setup: data

    The datasets are in `data/`. Each file holds the images `I` (m, n, k), the
    binary `mask` (m, n) and the light directions `S` (k, 3). The helper
    functions come from `ps_utils.py`, provided with the assignment.
    """)
    return


@app.cell
def _(Path, ps_utils):
    DATA_DIR = Path(__file__).parent / "data"
    FIG_DIR = Path(__file__).parent / "figures"


    def load(name):
        """Load a dataset from data/ and return I, mask, S."""
        return ps_utils.read_data_file(str(DATA_DIR / name))

    return (FIG_DIR,)


@app.cell
def _(mo):
    mo.md("""
    ## 1. A bit of modeling

    Brief answers: Lambert's law, self-shadows, cast shadows, limitations of Lambert's law, Woodham's estimate of albedo and normals, and the use of RANSAC compared with least squares. These go in the report; no code needed.
    """)
    return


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
    return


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
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Plotting helpers
    `show` plots the albedo and normal components, integrates the normals to depth
    and shows the front and side views. `show_smoothing` compares the normals and
    depth for 0, 50 and 200 smoothing iterations. All figures are saved in `figures/`.
    """)
    return


@app.cell
def _(FIG_DIR, np, plt, ps_utils):
    def plot_depth(a, z, mask, azim):
        y, x = np.mgrid[:mask.shape[0], :mask.shape[1]]
        X, Y, Z = x, -z, -y              # width, depth, height
        a.plot_surface(X, Y, Z, color="lightgray", shade=True,
                       rcount=mask.shape[0], ccount=mask.shape[1],
                       linewidth=0, antialiased=False)
        a.set_box_aspect((np.ptp(X), max(np.nanmax(Y) - np.nanmin(Y), 1), np.ptp(Z)))
        a.view_init(elev=0, azim=azim)
        a.set_axis_off()


    def show(rho, n1, n2, n3, mask, title):
        FIG_DIR.mkdir(exist_ok=True)
        name = title.lower().replace(" ", "_")

        maps, ax = plt.subplots(1, 4, figsize=(14, 3.5))
        for a, img, label in zip(ax, [rho, n1, n2, n3], ["albedo", "n1", "n2", "n3"]):
            a.imshow(np.where(mask, img, np.nan), cmap="gray")
            a.set_title(f"{title}: {label}")
            a.axis("off")
        maps.savefig(FIG_DIR / f"{name}_maps.png", dpi=200, bbox_inches="tight")

        z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
        depth = plt.figure(figsize=(8, 5))
        for i, (view, azim) in enumerate([("front", -90), ("side", 0)]):
            a = depth.add_subplot(1, 2, i + 1, projection="3d")
            plot_depth(a, z, mask, azim)
            a.set_title(f"{title}: {view}")
        depth.savefig(FIG_DIR / f"{name}_depth.png", dpi=200, bbox_inches="tight")
        plt.show()


    def show_smoothing(n1, n2, n3, mask, name, iters_list=(0, 50, 200)):
        FIG_DIR.mkdir(exist_ok=True)
        fig = plt.figure(figsize=(14, 3.5 * len(iters_list)))
        for row, iters in enumerate(iters_list):
            normals = (n1, n2, n3)
            if iters > 0:
                normals = ps_utils.smooth_normal_field(
                    n1.copy(), n2.copy(), n3.copy(), mask, iters=iters)
            label = f"{iters} iterations" if iters else "no smoothing"

            for col, (img, comp) in enumerate(zip(normals, ["n1", "n2", "n3"])):
                a = fig.add_subplot(len(iters_list), 5, row * 5 + col + 1)
                a.imshow(np.where(mask, img, np.nan), cmap="gray", vmin=-1, vmax=1)
                a.set_title(f"{comp}, {label}")
                a.axis("off")

            z = ps_utils.unbiased_integrate(*normals, mask)
            for col, (view, azim) in enumerate([("front", -90), ("side", 0)], start=3):
                a = fig.add_subplot(len(iters_list), 5, row * 5 + col + 1, projection="3d")
                plot_depth(a, z, mask, azim)
                a.set_title(f"{view}, {label}")

        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.show()

    return show, show_smoothing


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The intensities inside the mask form $J$ (3 × nz). We solve $M = S^{-1}J$, then
    split each column $\mathbf{m}$ into the albedo $\rho = \|\mathbf{m}\|$ and the
    normal $\mathbf{n} = \mathbf{m}/\rho$.
    """)
    return


@app.cell
def _(np, ps_utils, show):
    I_MAT_VASE, mask_MAT_VASE, S_MAT_VASE = ps_utils.read_data_file("data/mat_vase.mat")
    mask_MAT_VASE = mask_MAT_VASE.astype(bool)
    J_MAT_VASE = I_MAT_VASE.astype(float)[mask_MAT_VASE].T          # (3, nz)

    M_MAT_VASE = np.linalg.inv(S_MAT_VASE) @ J_MAT_VASE             # (3, nz)
    albedo_MAT_VASE = np.linalg.norm(M_MAT_VASE, axis=0) 
    N_MAT_VASE = M_MAT_VASE / np.maximum(albedo_MAT_VASE, 1e-12)

    rho_MAT_VASE, n1_MAT_VASE, n2_MAT_VASE, n3_MAT_VASE = (np.zeros(mask_MAT_VASE.shape) for _ in range(4))
    rho_MAT_VASE[mask_MAT_VASE], n1_MAT_VASE[mask_MAT_VASE], n2_MAT_VASE[mask_MAT_VASE], n3_MAT_VASE[mask_MAT_VASE] = albedo_MAT_VASE, N_MAT_VASE[0], N_MAT_VASE[1], N_MAT_VASE[2]
    show(rho_MAT_VASE, n1_MAT_VASE, n2_MAT_VASE, n3_MAT_VASE, mask_MAT_VASE, "mat_vase")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. shiny_vase

    3 images, synthetic, with specular highlights. Woodham as above and comment; then RANSAC per pixel (threshold at most 2.0), albedo and normals, comparison with Woodham; then `smooth_normal_field` with different `iters`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Woodham
    Same steps as for mat_vase. The specular highlights violate Lambert's law and
    give wrong albedo and normals there, which show up as spikes in the depth.
    """)
    return


@app.cell
def _(np, ps_utils, show):
    I_SHINY_VASE, mask_SHINY_VASE, S_SHINY_VASE = ps_utils.read_data_file("data/shiny_vase.mat")
    mask_SHINY_VASE = mask_SHINY_VASE.astype(bool)
    J_SHINY_VASE = I_SHINY_VASE.astype(float)[mask_SHINY_VASE].T


    M_SHINY_VASE = np.linalg.inv(S_SHINY_VASE) @ J_SHINY_VASE
    albedo_SHINY_VASE = np.linalg.norm(M_SHINY_VASE, axis=0)
    N_SHINY_VASE = M_SHINY_VASE / np.maximum(albedo_SHINY_VASE, 1e-12)

    rho_SHINY_VASE, n1_SHINY_VASE, n2_SHINY_VASE, n3_SHINY_VASE = (np.zeros(mask_SHINY_VASE.shape) for _ in range(4))
    rho_SHINY_VASE[mask_SHINY_VASE], n1_SHINY_VASE[mask_SHINY_VASE], n2_SHINY_VASE[mask_SHINY_VASE], n3_SHINY_VASE[mask_SHINY_VASE] = albedo_SHINY_VASE, N_SHINY_VASE[0], N_SHINY_VASE[1], N_SHINY_VASE[2]
    show(rho_SHINY_VASE, n1_SHINY_VASE, n2_SHINY_VASE, n3_SHINY_VASE, mask_SHINY_VASE, "shiny_vase Woodham")
    return J_SHINY_VASE, M_SHINY_VASE, S_SHINY_VASE, mask_SHINY_VASE


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### RANSAC
    Each pixel is fitted separately. A measurement is an inlier if
    $|I_i - \mathbf{s}_i \cdot \mathbf{m}| \le 2.0$. With only 3 images, every
    sample contains all the measurements, so no outlier can be rejected and we
    expect the same result as Woodham.
    """)
    return


@app.cell
def _(
    J_SHINY_VASE,
    M_SHINY_VASE,
    S_SHINY_VASE,
    mask_SHINY_VASE,
    np,
    ps_utils,
    show,
):
    np.random.seed(0)
    M_ransac = M_SHINY_VASE.copy()                  # keeps Woodham's value if RANSAC fails
    for p in range(J_SHINY_VASE.shape[1]):
        result = ps_utils.ransac_3dvector((J_SHINY_VASE[:, p], S_SHINY_VASE), 2.0, verbose=0)
        m = result[0] if isinstance(result, tuple) else result
        if m is not None:
            M_ransac[:, p] = np.ravel(m)

    albedo = np.linalg.norm(M_ransac, axis=0)
    N = M_ransac / np.maximum(albedo, 1e-12)

    rho_SHINY_VASE_RANSAC, n1_SHINY_VASE_RANSAC, n2_SHINY_VASE_RANSAC, n3_SHINY_VASE_RANSAC = (np.zeros(mask_SHINY_VASE.shape) for _ in range(4))
    rho_SHINY_VASE_RANSAC[mask_SHINY_VASE], n1_SHINY_VASE_RANSAC[mask_SHINY_VASE], n2_SHINY_VASE_RANSAC[mask_SHINY_VASE], n3_SHINY_VASE_RANSAC[mask_SHINY_VASE] = albedo, N[0], N[1], N[2]
    show(rho_SHINY_VASE_RANSAC, n1_SHINY_VASE_RANSAC, n2_SHINY_VASE_RANSAC, n3_SHINY_VASE_RANSAC, mask_SHINY_VASE, "shiny_vase RANSAC")
    return n1_SHINY_VASE_RANSAC, n2_SHINY_VASE_RANSAC, n3_SHINY_VASE_RANSAC


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Smoothing
    `smooth_normal_field` diffuses the RANSAC normals on the unit sphere with step
    size `tau = 0.05`. It reduces the isolated highlight errors by making each
    normal more like its neighbours, but it does not recover them from the images.
    """)
    return


@app.cell
def _(
    mask_SHINY_VASE,
    n1_SHINY_VASE_RANSAC,
    n2_SHINY_VASE_RANSAC,
    n3_SHINY_VASE_RANSAC,
    show_smoothing,
):
    show_smoothing(n1_SHINY_VASE_RANSAC, n2_SHINY_VASE_RANSAC, n3_SHINY_VASE_RANSAC,
                   mask_SHINY_VASE, "shiny_vase_smoothing")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. shiny_vase2

    22 images, synthetic, with specular highlights. Woodham with the pseudo-inverse M = S†J and comment; then RANSAC (threshold at most 2.0), comparison, and smoothing with different `iters`.
    """)
    return


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. Buddha

    10 images, real. Woodham with the pseudo-inverse; then RANSAC with threshold at least 25.0 (experiment with it), and smoothing with different `iters`.
    """)
    return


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
    return


@app.cell
def _():
    # TODO
    return


if __name__ == "__main__":
    app.run()
