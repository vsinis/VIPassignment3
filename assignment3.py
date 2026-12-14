import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import random
    from pathlib import Path

    import ps_utils

    return Path, mo, np, plt, ps_utils, random


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Assignment 3: Photometric stereo

    Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd830), Lennart Moritz Reh (rqj141)
    """)


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. A bit of modeling
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **For a generic pixel, light source and normal, write Lambert's law in its simplest form.**

    In the Lambertian reflectance model, the observed pixel intensity $I$ is given by

    $$I = \rho\,\mathbf{s}\cdot\mathbf{n} = \rho\,\|\mathbf{s}\|\cos\theta,$$

    where the albedo, denoted by the variable $0 \le \rho \le 1$, is the fraction of incident light reflected by the surface; the unit surface normal vector is denoted by the variable $\mathbf{n}$; and the light source vector, whose direction points towards the light, is denoted by the variable $\mathbf{s}$. The magnitude of the light source vector, denoted by the variable $\|\mathbf{s}\|$, encodes its intensity. The angle between the light source vector and the unit surface normal determines the observed brightness, which decreases as the surface is inclined away from the light. The observed intensity is independent of the viewing direction.

    When extended to the full image, the law becomes $I(p) = \rho(x)\,\mathbf{s}(x)\cdot\mathbf{n}(x)$, where $x$ denotes the surface point projected onto pixel $p$. Albedo and normal vector generally vary across the surface. Assuming a distant light source, the incident rays are parallel and of uniform intensity, so $\mathbf{s}$ is constant over the entire object.

    - **How is Lambert's law modified to deal with self-shadows?**

    To account for self-shadows, the Lambertian reflectance model is modified so that the observed pixel intensity $I$ is given by

    $$I = \rho\,\max(\mathbf{s}\cdot\mathbf{n},\, 0).$$

    Here, the albedo $\rho$, the unit surface normal $\mathbf{n}$ and the light source vector $\mathbf{s}$ are defined as above. A self-shadow, also described as an attached shadow, occurs when a surface point is facing away from the light source, i.e. when the angle between the light source vector and the unit surface normal exceeds $90^\circ$, so that $\mathbf{s}\cdot\mathbf{n} \le 0$. In this case, the unmodified model would predict a negative intensity, which is physically impossible. Clamping negative values to zero ensures that self-shadowed points appear black.

    However, since every self-shadowed point yields $I = 0$ regardless of its normal, this renders the model non-linear and these measurements carry no information about the surface orientation. Therefore, they must be excluded from Woodham's linear system, $\mathbf{I} = S\mathbf{m}$, which is one of the motivations for employing RANSAC.

    - **What about cast shadows? Comment on the difference between self- and cast shadows.**

    A cast shadow occurs when another part of the object or scene blocks the light before it reaches a surface point. Unlike a self-shadow, the point itself may be facing the light (i.e. $\mathbf{s}\cdot\mathbf{n} > 0$), and would therefore be lit according to the Lambertian model, yet it still appears dark.

    The key difference is that self-shadows are local phenomena, whereas cast shadows are non-local. A self-shadow depends only on the orientation of the surface point itself, so it can be predicted from $\mathbf{n}$ alone. This is why the $\max$ operator suffices. In contrast, a cast shadow depends on the global geometry of the object and the position of the light since it is determined by whether another surface lies between the point and the light source. Since Lambert's law only describes the relationship between the light and the local surface normal, it cannot model cast shadows. This would require an additional visibility term, which in turn depends on the shape that photometric stereo is trying to recover.

    - **Comment on the modeling limitations of Lambert's law.**

    The Lambertian model is based on several simplifying assumptions that limit its broader validity. (1) It assumes perfectly diffuse (matte) surfaces, meaning it cannot represent specular reflections, the intensity of which depends on the viewing direction. (2) It is a strictly local model that disregards global illumination effects, such as cast shadows and reflections between surfaces. (3) It assumes that lighting is idealised, i.e. that there is a single distant point source without ambient light. (4) It assumes that the camera response is linear without noise or saturation. Measurements that violate these assumptions lead to erroneous estimates of albedo and normals, motivating the need for robust estimation methods such as RANSAC.

    - **How can we obtain an estimate of albedo and normals in Woodham's approach to photometric stereo? Write the equation.**

    Woodham uses $k \ge 3$ images taken from a fixed camera under known, non-coplanar distant lights $\mathbf{s}_i$. Assuming Lambertian reflectance, the intensity at each pixel is given by $I_i = \rho\,\mathbf{s}_i\cdot\mathbf{n}$. Setting $\mathbf{m} = \rho\,\mathbf{n}$ gives the linear system $\mathbf{I} = S\mathbf{m}$, with $\mathbf{I}$ the observed intensities and $S$ the $k \times 3$ light matrix. For $k = 3$, solve for $\mathbf{m}$ using $\mathbf{m} = S^{-1}\mathbf{I}$, or use the least-squares solution $\mathbf{m} = S^{\dagger}\mathbf{I} = (S^\top S)^{-1}S^\top\mathbf{I}$ for $k > 3$. The albedo is then given by the formula $\rho = \|\mathbf{m}\|$, and the normal is given by the formula $\mathbf{n} = \mathbf{m}/\|\mathbf{m}\|$.

    - **How is RANSAC used in this context, and what changes compared to basic least-squares implementation? Briefly describe.**

    In the basic least-squares solution, $\mathbf{m} = S^{\dagger}\mathbf{I}$, all $k$ measurements of a pixel contribute equal amounts. Therefore, measurements that contradict the Lambertian model, such as specular highlights or shadows, act as outliers and distort the estimate. Excluding the outliers would enable the correct fit; however, knowing which measurements to exclude would be necessary for this. RANSAC resolves this issue by using random sampling. For each pixel, it repeatedly selects three measurements with non-coplanar light vectors, solves for $\mathbf{m} = S_3^{-1}\mathbf{I}_3$ and counts all measurements with $|I_i - \mathbf{s}_i\cdot\mathbf{m}| \le \tau$ as inliers. The candidate with the most inliers is kept and $\mathbf{m}$ is re-estimated by least squares on these inliers only.

    Outliers are therefore discarded rather than being averaged into the solution. However, RANSAC must be run separately for each pixel, which is computationally expensive and depends on the threshold $\tau$. It also requires $k > 3$ images since three measurements always fit exactly.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Beethoven

    Three images of a clean semi-synthetic bust are taken from a fixed camera, each lit from a different known direction, so only the brightness of each pixel changes. By Lambert's law $I_i = \rho\,\mathbf{s}_i\cdot\mathbf{n}$, and writing $\mathbf{m} = \rho\,\mathbf{n}$ turns this into a linear system with three equations and three unknowns per pixel. Stacking all bust pixels as columns of $J$ solves them at once with $M = S^{-1}J$. The length of each column of $M$ is the albedo $\rho$ and its direction is the normal $(n_1, n_2, n_3)$, which we then integrate into a depth map.
    """)


@app.cell
def _(FIG_DIR, load, mo, np, plt):
    # Load the Beethoven data from the data folder
    # I holds the three photos stacked on top of each other so I[:, :, i] is the photo taken under light i
    # mask is one where the bust is and zero for the black background
    # S holds the three light directions with one row per light written as x y z
    I, mask, S = load("Beethoven")
    print("I:", I.shape, " mask:", mask.shape, " S:", S.shape)

    # Photometric stereo only makes sense where there is a surface so we only use pixels inside the mask
    # nz remembers the row and column of every bust pixel
    # We use it to pull those pixels out of the photos and later to put our results back in the right place
    nz = np.where(mask > 0)
    print("object pixels:", len(nz[0]))

    # Build J with one row per light and one column per bust pixel
    # Each column is the brightness of one surface point seen under light 0 then light 1 then light 2
    # This brightness pattern is what tells us which way the surface is facing
    J = np.zeros((3, len(nz[0])))
    for i in range(3):
        J[i, :] = I[:, :, i][nz]
    print("J:", J.shape)
    print("pixels black in at least one image:", np.any(J == 0, axis=0).sum())

    # Woodham's idea is that Lambert's law for all pixels together reads J = S M
    # Every column of M is the albedo times the unit normal of one pixel
    # With exactly three lights S is a square matrix we can invert so M is simply S inverse times J
    M = np.linalg.inv(S) @ J
    print("M:", M.shape)

    # A unit normal always has length one so the length of each column of M is exactly the albedo
    rho = np.linalg.norm(M, axis=0)

    # Dividing every column by its albedo removes the brightness and leaves only the direction which is the surface normal
    N = M / rho

    # Turn the long lists of results back into 256 by 256 images using nz
    # Outside the bust we set the albedo to zero and the normal to 0 0 1 which means flat and facing the camera
    albedo_img = np.zeros(mask.shape)
    n1 = np.zeros(mask.shape)
    n2 = np.zeros(mask.shape)
    n3 = np.ones(mask.shape)
    albedo_img[nz] = rho
    n1[nz] = N[0]
    n2[nz] = N[1]
    n3[nz] = N[2]

    # First figure shows the albedo as a grey image which the task asks for
    # A single material should give one even grey and anything brighter hints at places where Lambert's law fits badly
    _fig_albedo, _ax = plt.subplots(figsize=(5, 5))
    _im = _ax.imshow(albedo_img, cmap="gray")
    _ax.set_title("Beethoven: albedo ρ")
    _ax.axis("off")
    _fig_albedo.colorbar(_im, ax=_ax, fraction=0.046, label="albedo (image brightness units)")
    _fig_albedo.savefig(FIG_DIR / "beethoven_albedo.png", dpi=150, bbox_inches="tight")

    # Second figure shows the three parts of the normal side by side on the same grey scale
    # Black means minus one and mid grey means zero and white means plus one so the panels can be compared directly
    # The background is hidden because the 0 0 1 we put there is just a filler and not a measurement
    _cmap = plt.get_cmap("gray").copy()
    _cmap.set_bad("white")
    _fig_normals, _axes = plt.subplots(1, 3, figsize=(15, 5))
    for _ax, _img, _title in zip(_axes, [n1, n2, n3], ["n1", "n2", "n3"]):
        _shown = np.where(mask > 0, _img, np.nan)
        _im = _ax.imshow(_shown, cmap=_cmap, vmin=-1, vmax=1)
        _ax.set_title(f"normal component {_title}")
        _ax.axis("off")
    _fig_normals.colorbar(_im, ax=_axes, fraction=0.02)
    _fig_normals.savefig(FIG_DIR / "beethoven_normals.png", dpi=150, bbox_inches="tight")

    # Show both figures underneath this cell
    mo.vstack([_fig_albedo, _fig_normals])
    return mask, n1, n2, n3


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The albedo is fairly uniform across the bust, as expected for a single material, with 90% of the pixels between 151 and 272, and the shading of the input photos is gone. The values are far above 1, because the images are stored as 0 to 255 and the strength of the lights is folded into $\rho$. The bright streaks along the hair and at steep edges come from pixels in shadow or under grazing light, where Lambert's law does not hold and the error ends up in $\mathbf{m}$, and therefore also in $\rho$ since $\rho = \|\mathbf{m}\|$. The normal components share one scale because $n_1^2 + n_2^2 + n_3^2 = 1$: $n_1$ and $n_2$ show how the surface turns left/right and up/down, while $n_3$ is close to 1 wherever the surface faces the camera.
    """)


@app.cell
def _(FIG_DIR, mask, n1, n2, n3, np, plt, ps_utils):
    # Every normal tells us how steep the surface is at that pixel
    # Adding up all these slopes across the image gives the height of the surface which is the depth map z
    # unbiased_integrate does this only inside the mask and gives NaN outside so the background is never drawn
    z = ps_utils.unbiased_integrate(n1, n2, n3, mask)

    # To make the 3D plot readable we light it with Lambert's law again using our own normals
    # The brightness of each point is how much its normal faces a light coming from the upper left front
    # Negative values would mean the point faces away from the light so we clip them to black like a self shadow
    light = np.array([0.4, -0.4, 1.0])
    light = light / np.linalg.norm(light)
    shade = np.clip(light[0] * n1 + light[1] * n2 + light[2] * n3, 0, 1)

    # The row and column number of every pixel become the coordinates of the surface
    # In the plot the columns go left to right and the depth goes towards the camera and the rows go up and down
    rows, cols = np.mgrid[0:256, 0:256]

    # Three camera positions given as elevation and azimuth so we can look at the bust from different sides
    views = {
        "front (camera view)": (0, -90),
        "side (profile)": (0, 0),
        "back": (0, 90),
    }
    _fig = plt.figure(figsize=(12, 5))
    for _k, (_name, (_elev, _azim)) in enumerate(views.items()):
        _ax = _fig.add_subplot(1, 3, _k + 1, projection="3d")
        # Draw every pixel as part of the surface and flip the rows so the head ends up at the top
        _ax.plot_surface(cols, -z, -rows, facecolors=plt.cm.gray(shade),
                         rstride=1, cstride=1, linewidth=0, shade=False)
        _ax.view_init(elev=_elev, azim=_azim)
        _ax.set_box_aspect((1, 0.5, 1))   # keep the depth about half as deep as the bust is wide so it is not stretched
        _ax.set_title(_name)
        _ax.axis("off")
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "beethoven_depth_views.png", dpi=150, bbox_inches="tight")
    _fig
    return shade, z


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The depth map is obtained by integrating the normals with `unbiased_integrate` and is shaded with Lambert's law using our own normals. The front view shows the face, hair and collar in fine detail, so the normals are accurate on this clean dataset. From the side the shape is plausible but flatter than a real head, because $n_3$ goes towards zero at the silhouette and the slopes $-n_1/n_3$ and $-n_2/n_3$ become unreliable there. Integration also only recovers depth up to a constant, so the absolute distance to the camera is unknown. The back view is open and hollow, because photometric stereo only recovers the surface the camera sees.

    Below is the same depth map as an interactive plot: drag to rotate, scroll to zoom and double-click to reset.
    """)


@app.cell
def _(shade, z):
    # The same depth map as an interactive 3D surface you can drag to rotate and scroll to zoom
    # It opens looking at the bust from the front just like the camera saw it
    import plotly.graph_objects as go

    surface = go.Surface(
        z=z[::-1],                 # the depth map with its rows flipped so the head is at the top
        surfacecolor=shade[::-1],  # colour every point with the Lambert shading we computed above
        colorscale="gray",
        showscale=False,           # hide the colour bar because the grey only shows shading and not a value
    )
    fig3d = go.Figure(surface)
    fig3d.update_layout(
        title="Beethoven: reconstructed depth",
        width=750, height=750,
        scene=dict(
            aspectmode="data",                             # keep the real proportions of the bust
            camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0)),  # start in front of the face with the head pointing up
        ),
    )
    fig3d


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
def _(FIG_DIR, mo, np, plt, ps_utils):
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
        return mo.vstack([maps, depth])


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
        return fig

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
def _(load, np, show):
    I_MAT_VASE, mask_MAT_VASE, S_MAT_VASE = load("mat_vase")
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
def _(load, np, show):
    I_SHINY_VASE, mask_SHINY_VASE, S_SHINY_VASE = load("shiny_vase")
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
    random,
    show,
):
    random.seed(0)  # ps_utils samples with the random module
    M_ransac = M_SHINY_VASE.copy()                  # keeps Woodham's value if RANSAC fails
    for p in range(J_SHINY_VASE.shape[1]):
        result = ps_utils.ransac_3dvector((J_SHINY_VASE[:, p], S_SHINY_VASE), 2.0, verbose=0)
        m = result[0] if isinstance(result, tuple) else result
        if m is not None:
            M_ransac[:, p] = np.ravel(m)

    albedo_RANSAC = np.linalg.norm(M_ransac, axis=0)
    N_RANSAC = M_ransac / np.maximum(albedo_RANSAC, 1e-12)

    rho_SHINY_VASE_RANSAC, n1_SHINY_VASE_RANSAC, n2_SHINY_VASE_RANSAC, n3_SHINY_VASE_RANSAC = (np.zeros(mask_SHINY_VASE.shape) for _ in range(4))
    rho_SHINY_VASE_RANSAC[mask_SHINY_VASE], n1_SHINY_VASE_RANSAC[mask_SHINY_VASE], n2_SHINY_VASE_RANSAC[mask_SHINY_VASE], n3_SHINY_VASE_RANSAC[mask_SHINY_VASE] = albedo_RANSAC, N_RANSAC[0], N_RANSAC[1], N_RANSAC[2]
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


@app.cell(hide_code=True)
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
def _(np, ps_utils, random, sv2_J, sv2_N_w, sv2_S, sv2_rho_w, sv2_split):
    # RANSAC replaces the pseudo-inverse and estimates M one pixel at a time
    random.seed(0)  # ps_utils samples with the random module, so this makes runs repeatable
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
    return


@app.cell
def _(load, np, ps_utils):
    # Load the dataset and construct the intensity matrix J.
    # Each row of J represents one light source, and each column represents one masked pixel.
    buddha_I, buddha_mask, buddha_S = load("Buddha.mat")
    buddha_mask_bool = buddha_mask.astype(bool)
    buddha_nz = np.count_nonzero(buddha_mask_bool)
    buddha_J = buddha_I[buddha_mask_bool, :].T

    print("Images shape:", buddha_I.shape)
    print("Mask shape:", buddha_mask.shape)
    print("Light direction matrix shape:", buddha_S.shape)
    print("Pixels inside mask:", buddha_nz)
    print("J shape:", buddha_J.shape)

    # Woodham estimation using the pseudoinverse.
    # Estimate the albedo-modulated normal vectors for all masked pixels.
    # The vector magnitude gives the albedo, while its direction gives the unit normal.
    buddha_S_pinv = np.linalg.pinv(buddha_S)
    buddha_M = buddha_S_pinv @ buddha_J
    buddha_albedo = np.linalg.norm(buddha_M, axis=0)

    buddha_N = buddha_M / buddha_albedo[np.newaxis, :]
    buddha_n1 = np.zeros(buddha_mask.shape, dtype=float)
    buddha_n2 = np.zeros(buddha_mask.shape, dtype=float)
    buddha_n3 = np.zeros(buddha_mask.shape, dtype=float)
    buddha_n1[buddha_mask_bool] = buddha_N[0, :]
    buddha_n2[buddha_mask_bool] = buddha_N[1, :]
    buddha_n3[buddha_mask_bool] = buddha_N[2, :]

    buddha_albedo_img = np.zeros(buddha_mask.shape, dtype=float)
    buddha_albedo_img[buddha_mask_bool] = buddha_albedo

    buddha_normal_lengths = np.linalg.norm(buddha_N, axis=0)
    print("Pseudoinverse M shape:", buddha_M.shape)
    print(f"Pseudoinverse albedo: median {np.median(buddha_albedo):.0f}, max {buddha_albedo.max():.0f}")
    print("Mean normal length:", np.mean(buddha_normal_lengths))
    print("Minimum normal length:", np.min(buddha_normal_lengths))
    print("Maximum normal length:", np.max(buddha_normal_lengths))

    # Integrate the pseudoinverse normal field to obtain depth.
    # This reconstructs the surface from the estimated normal directions.
    buddha_z = ps_utils.unbiased_integrate(
        buddha_n1, buddha_n2, buddha_n3, buddha_mask_bool
    )
    print("Pseudoinverse depth shape:", buddha_z.shape)
    return (
        buddha_J,
        buddha_S,
        buddha_albedo_img,
        buddha_mask,
        buddha_mask_bool,
        buddha_n1,
        buddha_n2,
        buddha_n3,
        buddha_nz,
        buddha_z,
    )


@app.cell
def _(
    buddha_J,
    buddha_S,
    buddha_mask,
    buddha_mask_bool,
    buddha_nz,
    np,
    ps_utils,
    random,
):
    random.seed(42) # Seed for reproducibility.

    # Run RANSAC for each pixel using the assignment's threshold values.
    # Compare how different thresholds affect the number of inliers and the resulting estimates.
    buddha_thresholds = [25.0, 50.0, 100.0, 200.0]
    buddha_ransac_threshold_results = {}

    for _threshold in buddha_thresholds:
        _M = np.zeros((3, buddha_nz))
        _inlier_counts = []
        _failed = 0

        for _pixel in range(buddha_nz):
            _result = ps_utils.ransac_3dvector(
                data=(buddha_J[:, _pixel], buddha_S),
                threshold=_threshold,
                verbose=0
            )
            if _result is not None:
                _m, _inliers, _best_fit = _result
                _M[:, _pixel] = _m
                _inlier_counts.append(len(_inliers))
            else:
                _failed += 1

        buddha_ransac_threshold_results[_threshold] = _M
        print(f"\nThreshold: {_threshold}")
        print("Successful estimates:", buddha_nz - _failed)
        print("Failed estimates:", _failed)
        print("Average inliers:", np.mean(_inlier_counts) if _inlier_counts else 0)

    # Select threshold 25.0 for the final reconstruction.
    # Use the strictest tested threshold to reject more inconsistent observations.
    buddha_chosen_threshold = 25.0
    buddha_M_ransac = buddha_ransac_threshold_results[buddha_chosen_threshold]
    buddha_albedo_ransac = np.linalg.norm(buddha_M_ransac, axis=0)

    # Exclude zero-length estimates before normalizing. Only valid estimates can be converted into unit normal vectors.
    buddha_valid_estimates = buddha_albedo_ransac > 1e-10
    buddha_N_ransac = np.zeros_like(buddha_M_ransac)
    buddha_N_ransac[:, buddha_valid_estimates] = (
        buddha_M_ransac[:, buddha_valid_estimates]
        / buddha_albedo_ransac[np.newaxis, buddha_valid_estimates]
    )

    buddha_mask_ransac = np.zeros(buddha_mask.shape, dtype=bool)
    buddha_mask_ransac[buddha_mask_bool] = buddha_valid_estimates

    buddha_n1_ransac = np.zeros(buddha_mask.shape, dtype=float)
    buddha_n2_ransac = np.zeros(buddha_mask.shape, dtype=float)
    buddha_n3_ransac = np.zeros(buddha_mask.shape, dtype=float)
    buddha_n1_ransac[buddha_mask_bool] = buddha_N_ransac[0, :]
    buddha_n2_ransac[buddha_mask_bool] = buddha_N_ransac[1, :]
    buddha_n3_ransac[buddha_mask_bool] = buddha_N_ransac[2, :]

    buddha_albedo_ransac_img = np.zeros(buddha_mask.shape, dtype=float)
    buddha_albedo_ransac_img[buddha_mask_bool] = buddha_albedo_ransac

    _valid_lengths = np.linalg.norm(
        buddha_N_ransac[:, buddha_valid_estimates], axis=0
    )
    print("\nSelected RANSAC threshold:", buddha_chosen_threshold)
    print(f"RANSAC albedo: median {np.median(buddha_albedo_ransac):.0f}, max {buddha_albedo_ransac.max():.0f}")
    print("Zero/near-zero albedo estimates:", np.sum(~buddha_valid_estimates))
    print("Valid normal estimates:", np.sum(buddha_valid_estimates))
    print("Mean valid normal length:", np.mean(_valid_lengths))
    print("Minimum valid normal length:", np.min(_valid_lengths))
    print("Maximum valid normal length:", np.max(_valid_lengths))

    # Experiment with smoothing iterations and record depth statistics.
    # Compare how smoothing affects the normal field and the stability of depth integration.
    buddha_smoothing_iterations = [10, 25, 50, 100]
    buddha_smoothing_results = {}

    for _iters in buddha_smoothing_iterations:
        _n1, _n2, _n3 = ps_utils.smooth_normal_field(
            buddha_n1_ransac,
            buddha_n2_ransac,
            buddha_n3_ransac,
            buddha_mask_ransac,
            iters=_iters
        )
        _lengths = np.sqrt(_n1**2 + _n2**2 + _n3**2)
        _valid = buddha_mask_ransac & (_lengths > 1e-10)
        _n1[_valid] /= _lengths[_valid]
        _n2[_valid] /= _lengths[_valid]
        _n3[_valid] /= _lengths[_valid]

        _z = ps_utils.unbiased_integrate(_n1, _n2, _n3, _valid)
        _depth_values = _z[_valid & np.isfinite(_z)]
        _min_abs_n3 = np.min(np.abs(_n3[_valid]))
        buddha_smoothing_results[_iters] = (
            _min_abs_n3,
            np.percentile(_depth_values, [0, 1, 50, 99, 100])
        )
        print(f"\nSmoothing iterations: {_iters}")
        print("Minimum absolute n3:", _min_abs_n3)
        print("Depth percentiles [0, 1, 50, 99, 100]:",
              buddha_smoothing_results[_iters][1])

    # Keep the 25-iteration normal field for the final figures.
    # Renormalize the smoothed normals so that they remain unit vectors.
    buddha_n1_ransac_smooth, buddha_n2_ransac_smooth, buddha_n3_ransac_smooth = (
        ps_utils.smooth_normal_field(
            buddha_n1_ransac,
            buddha_n2_ransac,
            buddha_n3_ransac,
            buddha_mask_ransac,
            iters=25
        )
    )
    _smooth_lengths = np.sqrt(
        buddha_n1_ransac_smooth**2
        + buddha_n2_ransac_smooth**2
        + buddha_n3_ransac_smooth**2
    )
    _smooth_valid = buddha_mask_ransac & (_smooth_lengths > 1e-10)
    buddha_n1_ransac_smooth[_smooth_valid] /= _smooth_lengths[_smooth_valid]
    buddha_n2_ransac_smooth[_smooth_valid] /= _smooth_lengths[_smooth_valid]
    buddha_n3_ransac_smooth[_smooth_valid] /= _smooth_lengths[_smooth_valid]

    buddha_min_abs_n3_before = np.min(np.abs(
        buddha_n3_ransac[buddha_mask_ransac]
    ))
    buddha_min_abs_n3_after = np.min(np.abs(
        buddha_n3_ransac_smooth[buddha_mask_ransac]
    ))
    print("\nMinimum absolute n3 before smoothing:", buddha_min_abs_n3_before)
    print("Minimum absolute n3 after 25 iterations:", buddha_min_abs_n3_after)

    # Integrate the smoothed RANSAC normal field to obtain the final depth reconstruction.
    buddha_z_ransac_smooth = ps_utils.unbiased_integrate(
        buddha_n1_ransac_smooth,
        buddha_n2_ransac_smooth,
        buddha_n3_ransac_smooth,
        buddha_mask_ransac
    )
    print("Smoothed RANSAC depth shape:", buddha_z_ransac_smooth.shape)
    return (
        buddha_albedo_ransac_img,
        buddha_mask_ransac,
        buddha_n1_ransac_smooth,
        buddha_n2_ransac_smooth,
        buddha_n3_ransac_smooth,
        buddha_z_ransac_smooth,
    )


@app.cell
def _(
    FIG_DIR,
    buddha_albedo_img,
    buddha_albedo_ransac_img,
    buddha_mask,
    buddha_mask_bool,
    buddha_mask_ransac,
    buddha_n1,
    buddha_n1_ransac_smooth,
    buddha_n2,
    buddha_n2_ransac_smooth,
    buddha_n3,
    buddha_n3_ransac_smooth,
    buddha_z,
    buddha_z_ransac_smooth,
    mo,
    np,
    plt,
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: pseudoinverse and smoothed RANSAC albedo/normal components.
    # Crop the images around the masked Buddha and display both estimation methods.
    _normal_sets = [
        [buddha_n1, buddha_n2, buddha_n3],
        [buddha_n1_ransac_smooth, buddha_n2_ransac_smooth,
         buddha_n3_ransac_smooth]
    ]
    _masks = [buddha_mask_bool, buddha_mask_ransac]
    _normal_crops = []

    _rows, _cols = np.where(buddha_mask_bool)
    _padding = 15
    _r_min = max(0, _rows.min() - _padding)
    _r_max = min(buddha_mask.shape[0], _rows.max() + _padding + 1)
    _c_min = max(0, _cols.min() - _padding)
    _c_max = min(buddha_mask.shape[1], _cols.max() + _padding + 1)
    _crop = np.s_[_r_min:_r_max, _c_min:_c_max]

    for _components, _valid_mask in zip(_normal_sets, _masks):
        _cropped_components = []
        for _component in _components:
            _component_copy = _component.copy()
            _component_copy[~_valid_mask] = 0
            _cropped_components.append(_component_copy[_crop])
        _normal_crops.append(_cropped_components)

    _fig_normals, _axes = plt.subplots(2, 4, figsize=(14, 7))
    _axes[0, 0].imshow(buddha_albedo_img[_crop], cmap="gray")
    _axes[0, 0].set_title("Albedo (Pseudoinverse)")
    for _i, (_component, _title) in enumerate(zip(
        _normal_crops[0], ["Normal X", "Normal Y", "Normal Z"]
    )):
        _axes[0, _i + 1].imshow(_component, cmap="gray", vmin=-1, vmax=1)
        _axes[0, _i + 1].set_title(f"{_title} (Pseudoinverse)")

    _axes[1, 0].imshow(buddha_albedo_ransac_img[_crop], cmap="gray")
    _axes[1, 0].set_title("Albedo (RANSAC)")
    for _i, (_component, _title) in enumerate(zip(
        _normal_crops[1], ["Normal X", "Normal Y", "Normal Z"]
    )):
        _axes[1, _i + 1].imshow(_component, cmap="gray", vmin=-1, vmax=1)
        _axes[1, _i + 1].set_title(f"{_title} (RANSAC, 25 iterations)")

    for _ax in _axes.flat:
        _ax.axis("off")
    _fig_normals.suptitle("Buddha Albedo and Normal Components", fontsize=15)
    _fig_normals.tight_layout()
    _fig_normals.savefig(
        FIG_DIR / "buddha_albedo_normals.png",
        dpi=300, bbox_inches="tight"
    )

    # Figure 2: compare the pseudoinverse and smoothed RANSAC surfaces.
    # Use the estimated normals for shading and display each reconstruction from three viewpoints.
    _rows_grid, _cols_grid = np.mgrid[
        0:buddha_z.shape[0], 0:buddha_z.shape[1]
    ]
    _surface_pinv = np.where(buddha_mask_bool, buddha_z, np.nan)
    _surface_ransac = np.where(
        buddha_mask_ransac, buddha_z_ransac_smooth, np.nan
    )

    _light = np.array([0.4, -0.4, 1.0])
    _light = _light / np.linalg.norm(_light)
    _shade_pinv = np.clip(
        _light[0] * buddha_n1
        + _light[1] * buddha_n2
        + _light[2] * buddha_n3, 0, 1
    )
    _shade_ransac = np.clip(
        _light[0] * buddha_n1_ransac_smooth
        + _light[1] * buddha_n2_ransac_smooth
        + _light[2] * buddha_n3_ransac_smooth, 0, 1
    )

    _viewpoints = [
        (0, -90, "Front view"),
        (0, 0, "Side view"),
        (0, 90, "Opposite-side view")
    ]
    _reconstructions = [
        (_surface_pinv, _shade_pinv, "Pseudoinverse"),
        (_surface_ransac, _shade_ransac, "Smoothed RANSAC")
    ]

    _fig_surface = plt.figure(figsize=(16, 9))
    _background = "#e8e8e8"
    for _row, (_surface, _shading, _method) in enumerate(_reconstructions):
        for _col, (_elev, _azim, _view_title) in enumerate(_viewpoints):
            _ax = _fig_surface.add_subplot(
                2, 3, _row * 3 + _col + 1, projection="3d"
            )
            _ax.set_facecolor(_background)
            _pane = (*plt.matplotlib.colors.to_rgba(_background)[:3], 1)
            _ax.xaxis.set_pane_color(_pane)
            _ax.yaxis.set_pane_color(_pane)
            _ax.zaxis.set_pane_color(_pane)
            _ax.plot_surface(
                _cols_grid, -_surface, -_rows_grid,
                facecolors=plt.cm.gray(_shading),
                rstride=2, cstride=2,
                linewidth=0, shade=False
            )
            _ax.view_init(elev=_elev, azim=_azim)
            _ax.set_box_aspect((500, 200, 433))
            _ax.set_title(_view_title)
            _ax.axis("off")

    _fig_surface.suptitle(
        "Buddha 3D Reconstruction: Pseudoinverse vs. Smoothed RANSAC",
        fontsize=15
    )
    _fig_surface.text(
        0.02, 0.70, "Pseudoinverse",
        rotation=90, va="center", fontsize=13, fontweight="bold"
    )
    _fig_surface.text(
        0.02, 0.29, "Smoothed RANSAC (25 iterations)",
        rotation=90, va="center", fontsize=13, fontweight="bold"
    )
    _fig_surface.tight_layout(rect=[0.05, 0.02, 1, 0.95])
    _fig_surface.savefig(
        FIG_DIR / "buddha_surface_comparison.png",
        dpi=300, bbox_inches="tight"
    )
    mo.vstack([_fig_normals, _fig_surface])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Overall, the pseudoinverse method produced the more detailed 3D reconstruction, with clearer facial features and more distinct structures around the ears and headdress. In comparison, RANSAC with 25 smoothing iterations resulted in a more uniform surface by reducing irregularities in the estimated normals, although some finer details became less pronounced. This highlights the trade-off between preserving surface details and obtaining a smoother reconstruction. In this case, the pseudoinverse provided the most visually detailed result, while smoothing improved the regularity of the RANSAC reconstruction.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 7. face

    27 images, real. RANSAC with threshold 10.0, then smoothing with different `iters`. Report the results.
    """)
    return


@app.cell
def _(load, np, ps_utils, random):
    # Load the dataset and construct the intensity matrix J.
    # Each column represents one masked pixel, with its observations across the 27 light sources.
    face_I, face_mask, face_S = load("face.mat")
    face_mask_bool = face_mask.astype(bool)
    face_nz = np.count_nonzero(face_mask_bool)
    face_J = face_I[face_mask_bool, :].T

    print("Images shape:", face_I.shape)
    print("Mask shape:", face_mask.shape)
    print("Light direction matrix shape:", face_S.shape)
    print("Pixels inside mask:", face_nz)
    print("J shape:", face_J.shape)

    # Estimate each masked pixel using RANSAC.
    face_M_ransac = np.zeros((3, face_nz))
    face_inlier_counts = []
    face_failed = 0

    random.seed(43) # Seed for reproducibility.

    for _pixel in range(face_nz):
        _result = ps_utils.ransac_3dvector(
            data=(face_J[:, _pixel], face_S),
            threshold=10.0,
            verbose=0
        )
        if _result is not None:
            _m, _inliers, _best_fit = _result
            face_M_ransac[:, _pixel] = _m
            face_inlier_counts.append(len(_inliers))
        else:
            face_failed += 1

    face_albedo_ransac = np.linalg.norm(face_M_ransac, axis=0)
    face_valid_estimates = face_albedo_ransac > 1e-10
    face_N_ransac = np.zeros_like(face_M_ransac)
    face_N_ransac[:, face_valid_estimates] = (
        face_M_ransac[:, face_valid_estimates]
        / face_albedo_ransac[np.newaxis, face_valid_estimates]
    )

    face_valid_mask = np.zeros(face_mask.shape, dtype=bool)
    face_valid_mask[face_mask_bool] = face_valid_estimates

    face_albedo_img = np.zeros(face_mask.shape, dtype=float)
    face_albedo_img[face_mask_bool] = face_albedo_ransac

    face_n1 = np.zeros(face_mask.shape, dtype=float)
    face_n2 = np.zeros(face_mask.shape, dtype=float)
    face_n3 = np.zeros(face_mask.shape, dtype=float)
    face_n1[face_mask_bool] = face_N_ransac[0, :]
    face_n2[face_mask_bool] = face_N_ransac[1, :]
    face_n3[face_mask_bool] = face_N_ransac[2, :]

    _face_normal_lengths = np.linalg.norm(
        face_N_ransac[:, face_valid_estimates], axis=0
    )
    print("\nRANSAC threshold: 10.0")
    print("Successful estimates:", face_nz - face_failed)
    print("Failed estimates:", face_failed)
    print("Valid non-zero estimates:", np.sum(face_valid_estimates))
    print("Average inliers:", np.mean(face_inlier_counts))
    print("Mean normal length:", np.mean(_face_normal_lengths))

    # Compare smoothing iteration counts and retain the 10-iteration result.
    # Evaluate different smoothing strengths to reduce noise while preserving facial details.
    face_smoothing_iterations = [5, 10, 25, 50, 100]
    face_smoothing_results = {}

    for _iters in face_smoothing_iterations:
        _n1, _n2, _n3 = ps_utils.smooth_normal_field(
            face_n1, face_n2, face_n3, face_valid_mask, iters=_iters
        )
        _lengths = np.sqrt(_n1**2 + _n2**2 + _n3**2)
        _valid = face_valid_mask & (_lengths > 1e-10)
        _n1[_valid] /= _lengths[_valid]
        _n2[_valid] /= _lengths[_valid]
        _n3[_valid] /= _lengths[_valid]
        face_smoothing_results[_iters] = (_n1, _n2, _n3)

    face_n1_smooth, face_n2_smooth, face_n3_smooth = (
        face_smoothing_results[10]
    )
    return (
        face_albedo_img,
        face_mask,
        face_mask_bool,
        face_n1,
        face_n1_smooth,
        face_n2,
        face_n2_smooth,
        face_n3,
        face_n3_smooth,
    )


@app.cell
def _(
    FIG_DIR,
    face_albedo_img,
    face_mask,
    face_mask_bool,
    face_n1,
    face_n1_smooth,
    face_n2,
    face_n2_smooth,
    face_n3,
    face_n3_smooth,
    np,
    plt,
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Crop the face to its masked bounding box.
    _rows, _cols = np.where(face_mask_bool)
    _padding = 3
    _r_min = max(0, _rows.min() - _padding)
    _r_max = min(face_mask.shape[0], _rows.max() + _padding + 1)
    _c_min = max(0, _cols.min() - _padding)
    _c_max = min(face_mask.shape[1], _cols.max() + _padding + 1)
    _crop = np.s_[_r_min:_r_max, _c_min:_c_max]

    _original = [
        face_n1[_crop], face_n2[_crop], face_n3[_crop]
    ]
    _smoothed = [
        face_n1_smooth[_crop], face_n2_smooth[_crop],
        face_n3_smooth[_crop]
    ]

    _fig_face, _axes = plt.subplots(2, 4, figsize=(12, 4.5))
    _axes[0, 0].imshow(face_albedo_img[_crop], cmap="gray")
    _axes[0, 0].set_title("Albedo")

    for _i, _component in enumerate(_original):
        _axes[0, _i + 1].imshow(
            _component, cmap="gray", vmin=-1, vmax=1
        )
        _axes[0, _i + 1].set_title(
            f"Original Normal {['X', 'Y', 'Z'][_i]}"
        )

    _axes[1, 0].text(
        0.5, 0.5, "Smoothed\n(10 iterations)",
        ha="center", va="center", fontsize=11,
        transform=_axes[1, 0].transAxes
    )

    for _i, _component in enumerate(_smoothed):
        _axes[1, _i + 1].imshow(
            _component, cmap="gray", vmin=-1, vmax=1
        )
        _axes[1, _i + 1].set_title(
            f"Smoothed Normal {['X', 'Y', 'Z'][_i]}"
        )

    for _ax in _axes.flat:
        _ax.axis("off")

    _fig_face.subplots_adjust(
        left=0.02, right=0.98, top=0.88, bottom=0.03,
        wspace=0.08, hspace=0.18
    )
    _fig_face.suptitle("Face: Albedo and Normal Components", fontsize=14)
    _fig_face.savefig(
        FIG_DIR / "face_ransac_smoothing.png",
        dpi=300, bbox_inches="tight"
    )
    _fig_face
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The smoothing experiments showed that reducing noise in the estimated normal components can improve the visual consistency of the reconstructed facial structure. However, excessive smoothing also removes important details, making features such as the eyes, nose and mouth less distinct. We found that 10 iterations provided the best balance, reducing pixel-level irregularities while preserving the main facial features. This shows why it is important to choose an appropriate smoothing strength depending on the level of noise and detail in the estimated normal field.
    """)
    return


if __name__ == "__main__":
    app.run()
