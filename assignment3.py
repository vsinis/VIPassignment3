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
    The albedo is almost constant across the bust, as expected for a single material, and the shading of the input photos is gone. Its values lie around 100 to 400 rather than between 0 and 1, because the images are stored as 0 to 255 and the strength of the lights is folded into $\rho$. The bright streaks along the hair and at steep edges come from pixels in shadow or under grazing light, where Lambert's law does not hold and the error ends up in $\mathbf{m}$, and therefore also in $\rho$ since $\rho = \|\mathbf{m}\|$. The normal components share one scale because $n_1^2 + n_2^2 + n_3^2 = 1$: $n_1$ and $n_2$ show how the surface turns left/right and up/down, while $n_3$ is close to 1 wherever the surface faces the camera.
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
    The depth map is obtained by integrating the normals with `unbiased_integrate` and is shaded with Lambert's law using our own normals. The front view shows the face, hair and collar in fine detail, so the normals are accurate on this clean dataset. From the side the shape is plausible but flatter than a real head, because $n_3$ goes towards zero at the silhouette and the slopes $-n_1/n_3$ and $-n_2/n_3$ become unreliable there. Integration also only recovers depth up to a constant, so the absolute distance to the camera is unknown. The back is just a mirror image of the front, because photometric stereo only recovers the surface the camera sees.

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


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. mat_vase

    3 images, synthetic. Same steps as Beethoven.
    """)


@app.cell
def _(FIG_DIR, load, np, plt, ps_utils, random):
    def vase_woodham(J, S):
        """Least-squares albedo-scaled normals. J: (k, npix), S: (k, 3) -> M: (3, npix).
        For k = 3 and invertible S the pseudo-inverse equals the inverse."""
        return np.linalg.pinv(S) @ J

    def vase_ransac(J, S, threshold):
        """Robust estimate, one pixel at a time. Falls back to least squares
        for pixels where RANSAC returns no model."""
        random.seed(0)  # ps_utils samples with the random module
        M = vase_woodham(J, S)
        failed = 0
        for p in range(J.shape[1]):
            result = ps_utils.ransac_3dvector((J[:, p], S), threshold, verbose=0)
            if result is None:
                failed += 1
            else:
                M[:, p] = result[0]
        print(f"RANSAC fell back to least squares on {failed}/{J.shape[1]} pixels")
        return M

    def vase_fields(M, mask):
        """Split M into an albedo image and unit normal images n1, n2, n3."""
        rho = np.linalg.norm(M, axis=0)
        N = M / np.maximum(rho, 1e-12)
        N[:, rho < 1e-12] = np.array([[0.], [0.], [1.]])  # black pixels: face camera
        albedo = np.full(mask.shape, np.nan)
        albedo[mask] = rho
        normals = []
        for c in range(3):
            field = np.zeros(mask.shape)
            field[mask] = N[c]
            normals.append(field)
        return albedo, normals

    def vase_figures(tag, albedo, normals, mask):
        """Save and return two figures: albedo with normal components, and three views of the depth map."""
        fig_maps, axes = plt.subplots(1, 4, figsize=(14, 3.5))
        images = [albedo] + [np.where(mask, n, np.nan) for n in normals]
        for a, img, title in zip(axes, images, ["albedo", "n1", "n2", "n3"]):
            fig_maps.colorbar(a.imshow(img, cmap="gray"), ax=a, shrink=0.7)
            a.set_title(title)
            a.axis("off")
        fig_maps.savefig(FIG_DIR / f"{tag}_maps.png", dpi=150, bbox_inches="tight")

        z = ps_utils.unbiased_integrate(*normals, mask)
        y, x = np.mgrid[:mask.shape[0], :mask.shape[1]]
        fig_depth = plt.figure(figsize=(12, 4))
        for i, (elev, azim) in enumerate([(90, -90), (45, -45), (30, -120)]):
            a = fig_depth.add_subplot(1, 3, i + 1, projection="3d")
            a.plot_surface(x, y, z, cmap="viridis", linewidth=0)
            a.invert_yaxis()  # image row 0 at the top
            a.set_box_aspect((np.ptp(x), np.ptp(y), max(np.nanmax(z) - np.nanmin(z), 1)))
            a.view_init(elev, azim)
            a.set_title(f"elev {elev}, azim {azim}")
        fig_depth.savefig(FIG_DIR / f"{tag}_depth.png", dpi=150, bbox_inches="tight")
        return [fig_maps, fig_depth]

    def vase_run(name, threshold=None, smooth_iters=()):
        """Woodham, then RANSAC and smoothing when a threshold is given; return all figures."""
        I_vase, mask_vase, S_vase = load(name)
        mask_vase = mask_vase.astype(bool)
        J = I_vase.astype(float)[mask_vase].T  # (k, number of masked pixels)
        figures = vase_figures(f"{name}_woodham", *vase_fields(vase_woodham(J, S_vase), mask_vase), mask_vase)
        if threshold is not None:
            albedo, normals = vase_fields(vase_ransac(J, S_vase, threshold), mask_vase)
            figures += vase_figures(f"{name}_ransac{threshold:g}", albedo, normals, mask_vase)
            for iters in smooth_iters:
                # copies, so each run starts from the unsmoothed field
                smoothed = ps_utils.smooth_normal_field(*[n.copy() for n in normals], mask_vase, iters=iters)
                figures += vase_figures(f"{name}_ransac{threshold:g}_smooth{iters}", albedo, smoothed, mask_vase)
        return figures

    return (vase_run,)


@app.cell
def _(mo, vase_run):
    mo.vstack(vase_run("mat_vase"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. shiny_vase

    3 images, synthetic, with specular highlights. Woodham as above and comment; then RANSAC per pixel (threshold at most 2.0), albedo and normals, comparison with Woodham; then `smooth_normal_field` with different `iters`.
    """)


@app.cell
def _(mo, vase_run):
    mo.vstack(vase_run("shiny_vase", threshold=2.0, smooth_iters=(50, 200, 1000)))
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


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6. Buddha

    10 images, real. Woodham with the pseudo-inverse; then RANSAC with threshold at least 25.0 (experiment with it), and smoothing with different `iters`.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell(hide_code=True)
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
