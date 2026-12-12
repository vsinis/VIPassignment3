import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    import ps_utils

    return Path, mo, np, plt, ps_utils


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
def _():
    # TODO
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. shiny_vase

    3 images, synthetic, with specular highlights. Woodham as above and comment; then RANSAC per pixel (threshold at most 2.0), albedo and normals, comparison with Woodham; then `smooth_normal_field` with different `iters`.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. shiny_vase2

    22 images, synthetic, with specular highlights. Woodham with the pseudo-inverse M = S†J and comment; then RANSAC (threshold at most 2.0), comparison, and smoothing with different `iters`.
    """)


@app.cell
def _():
    # TODO
    return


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
