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

    return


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


@app.cell
def _(np, plt, ps_utils):

    def show(rho, n1, n2, n3, mask, title):
        fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
        for a, img, name in zip(ax, [rho, n1, n2, n3], ["albedo", "n1", "n2", "n3"]):
            a.imshow(np.where(mask, img, np.nan), cmap="gray")
            a.set_title(f"{title}: {name}")
            a.axis("off")

        z = ps_utils.unbiased_integrate(n1, n2, n3, mask)
        y, x = np.mgrid[:mask.shape[0], :mask.shape[1]]
        fig = plt.figure(figsize=(12, 4))
        for i, (elev, azim) in enumerate([(90, -90), (45, -45), (30, -120)]):
            a = fig.add_subplot(1, 3, i + 1, projection="3d")
            a.plot_surface(x, y, z, cmap="gray")
            a.invert_yaxis()
            a.view_init(elev, azim)
        plt.show()

    return (show,)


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


@app.cell
def _(np, ps_utils, show):
    I_SHINY_VASE, mask_SHINY_VASE, S_SHINY_VASE = ps_utils.read_data_file("data/shiny_vase.mat")
    mask_SHINY_VASE = mask_SHINY_VASE.astype(bool)
    J_SHINY_VASE = I_SHINY_VASE.astype(float)[mask_SHINY_VASE].T

    print(J_SHINY_VASE.shape)

    M_SHINY_VASE = np.linalg.inv(S_SHINY_VASE) @ J_SHINY_VASE
    albedo_SHINY_VASE = np.linalg.norm(M_SHINY_VASE, axis=0)
    N_SHINY_VASE = M_SHINY_VASE / np.maximum(albedo_SHINY_VASE, 1e-12)

    rho_SHINY_VASE, n1_SHINY_VASE, n2_SHINY_VASE, n3_SHINY_VASE = (np.zeros(mask_SHINY_VASE.shape) for _ in range(4))
    rho_SHINY_VASE[mask_SHINY_VASE], n1_SHINY_VASE[mask_SHINY_VASE], n2_SHINY_VASE[mask_SHINY_VASE], n3_SHINY_VASE[mask_SHINY_VASE] = albedo_SHINY_VASE, N_SHINY_VASE[0], N_SHINY_VASE[1], N_SHINY_VASE[2]
    show(rho_SHINY_VASE, n1_SHINY_VASE, n2_SHINY_VASE, n3_SHINY_VASE, mask_SHINY_VASE, "shiny_vase Woodham")
    return (
        J_SHINY_VASE,
        M_SHINY_VASE,
        S_SHINY_VASE,
        mask_SHINY_VASE,
        n1_SHINY_VASE,
        n2_SHINY_VASE,
        n3_SHINY_VASE,
        rho_SHINY_VASE,
    )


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
    return


@app.cell
def _(
    mask_SHINY_VASE,
    n1_SHINY_VASE,
    n2_SHINY_VASE,
    n3_SHINY_VASE,
    ps_utils,
    rho_SHINY_VASE,
    show,
):
    for iters in [50, 200]:
        s1, s2, s3 = ps_utils.smooth_normal_field(
            n1_SHINY_VASE.copy(), n2_SHINY_VASE.copy(), n3_SHINY_VASE.copy(), mask_SHINY_VASE, iters=iters)
        show(rho_SHINY_VASE, s1, s2, s3, mask_SHINY_VASE, f"shiny_vase smoothed {iters}")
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
