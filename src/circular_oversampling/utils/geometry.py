"""
The geometry toolbox: everything the oversamplers need to place a point
somewhere sensible.

Two themes run through this file. First, sampling: drawing points uniformly
(or with a directional bias) inside disks and balls of any dimension. Second,
the little bits of supporting machinery -- rotations, circle construction,
membership tests, Voronoi assignment -- that the sampling routines lean on.

Wherever a "batch" or "_vec" variant exists, prefer it: those take whole
arrays of centres and radii and keep the heavy lifting inside NumPy instead of
a Python loop.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 2-D disk sampling
# ---------------------------------------------------------------------------

def uniform_in_disk_vec(rng, centers, radii):
    """Drop one uniformly random point into each 2-D disk.

    The subtlety is the radius. Sampling the radius uniformly would bunch
    points near the centre, because there's far more area out at the rim than
    in the middle. Scaling by ``sqrt(U)`` cancels that out and spreads points
    evenly across the disk's area. ``centers`` is (n, 2) and ``radii`` is (n,);
    you get one point back per disk.
    """
    centers = np.asarray(centers, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64).ravel()
    n = centers.shape[0]

    # A direction: angle drawn flat over the full circle.
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n)
    # A distance from the centre, with the sqrt correction for equal area.
    r = radii * np.sqrt(rng.uniform(0.0, 1.0, size=n))

    # Polar -> Cartesian, then shift each offset onto its disk's centre.
    offsets = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    return centers + offsets


# ---------------------------------------------------------------------------
# High-dimensional ball sampling
# ---------------------------------------------------------------------------

def uniform_in_ball(rng, center, R, dim):
    """Single uniformly random point inside a ``dim``-dimensional ball.

    The textbook two-step construction: pick a direction, then a distance.
    A Gaussian vector normalised to unit length is uniform on the sphere, so
    it gives the direction for free. The distance uses ``U^{1/dim}`` -- the
    higher-dimensional cousin of the 2-D sqrt trick -- so points spread evenly
    through the ball's volume rather than clustering at the middle.
    """
    center = np.asarray(center, dtype=np.float64)
    # A random direction: normalise a standard Gaussian onto the unit sphere.
    direction = rng.standard_normal(dim)
    norm = np.linalg.norm(direction)
    if norm < 1e-30:
        # Vanishingly unlikely, but a near-zero vector has no usable direction,
        # so we just return the centre and move on.
        return center.copy()
    direction /= norm

    # Radial part: r ~ R * U^{1/d} keeps the volume distribution uniform.
    r = R * (rng.uniform() ** (1.0 / dim))
    return center + r * direction


def uniform_in_ball_batch(rng, centers, radii):
    """Batched version of :func:`uniform_in_ball` -- one point per ball.

    Same direction-then-radius idea, but every ball is handled in a single
    vectorised pass. The dimensionality is read straight off
    ``centers.shape[1]``, so this happily covers 2-D through arbitrary d.
    """
    centers = np.asarray(centers, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64).ravel()
    n, d = centers.shape

    # One random direction per ball, again via normalised Gaussians.
    directions = rng.standard_normal((n, d))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    # Floor the norms so the divide below is always safe (a zero vector here is
    # astronomically unlikely, but cheap to rule out).
    norms = np.maximum(norms, 1e-30)
    directions /= norms

    # Matching radii, volume-uniform in d dimensions.
    u = rng.uniform(size=n)
    r = radii * (u ** (1.0 / d))  # shape (n,)

    # Broadcast each scalar radius across its direction vector.
    return centers + r[:, np.newaxis] * directions


# ---------------------------------------------------------------------------
# 2-D rotation utilities
# ---------------------------------------------------------------------------

def rotate_2d(v, angle):
    """Rotate one 2-D vector counter-clockwise by ``angle`` radians."""
    v = np.asarray(v, dtype=np.float64)
    # Standard 2x2 rotation matrix, written out by hand for a single vector.
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1],
                     s * v[0] + c * v[1]])


def rotate_batch_2d(V, angles):
    """Rotate a stack of 2-D vectors, each by its own angle.

    ``V`` is (n, 2) and ``angles`` is (n,); row i of the result is row i of
    ``V`` turned counter-clockwise by ``angles[i]``. Same formula as
    :func:`rotate_2d`, just applied column-wise so all n rotations happen at
    once.
    """
    V = np.asarray(V, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float64).ravel()

    c = np.cos(angles)
    s = np.sin(angles)

    x_rot = c * V[:, 0] - s * V[:, 1]
    y_rot = s * V[:, 0] + c * V[:, 1]

    return np.column_stack([x_rot, y_rot])


# ---------------------------------------------------------------------------
# Circle construction from point pairs
# ---------------------------------------------------------------------------

EPS = 1e-12


def circle_from_pair(x_i, x_j):
    """Build the circle that has the segment ``x_i``--``x_j`` as its diameter.

    So the centre lands on the midpoint and the radius is half the distance
    between the two points. Returns ``(center, radius)``. The radius is floored
    at ``EPS`` so a degenerate (coincident) pair still yields a usable,
    non-zero circle.
    """
    x_i = np.asarray(x_i, dtype=np.float64)
    x_j = np.asarray(x_j, dtype=np.float64)
    center = 0.5 * (x_i + x_j)
    radius = 0.5 * np.linalg.norm(x_i - x_j)
    return center, max(radius, EPS)


# ---------------------------------------------------------------------------
# Points-in-circle test
# ---------------------------------------------------------------------------

def points_in_circle(X, center, radius):
    """Boolean mask: which rows of ``X`` fall within ``radius`` of ``center``?

    Despite the name it isn't limited to 2-D -- "circle" here is just a ball in
    whatever dimension ``X`` lives in. A point exactly on the boundary counts
    as inside.
    """
    dists = np.linalg.norm(X - np.asarray(center, dtype=np.float64), axis=1)
    return dists <= radius


# ---------------------------------------------------------------------------
# Von Mises sampling inside a disk
# ---------------------------------------------------------------------------

def vonmises_in_disk(rng, center, radius, mu, kappa, n_samples):
    """Sample a 2-D disk, but with a preferred direction.

    Same disk sampling as :func:`uniform_in_disk_vec` for the radius (the
    ``sqrt(U)`` area correction still applies), except the angle is no longer
    flat: it comes from a Von Mises distribution centred on ``mu``. Larger
    ``kappa`` tightens the spread around ``mu``; ``kappa = 0`` recovers the
    plain uniform disk.

    Parameters
    ----------
    mu : float
        Preferred angle, in radians.
    kappa : float
        Concentration -- 0 is uniform, large values concentrate near ``mu``.
    """
    center = np.asarray(center, dtype=np.float64)
    # Biased angles, uniform-area radii, then the usual polar -> Cartesian.
    theta = rng.vonmises(mu, kappa, n_samples)
    u = rng.random(n_samples)
    r = radius * np.sqrt(u)
    points = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    return points + center


# ---------------------------------------------------------------------------
# Voronoi-style region assignment (by nearest centroid)
# ---------------------------------------------------------------------------

def assign_voronoi(X, centroids):
    """Label each point with the index of its nearest centroid.

    That's exactly the Voronoi partition: every point belongs to whichever
    centroid it's closest to. The broadcast below builds the full (n, k)
    distance matrix in one go, then argmin picks the winner per row.
    """
    dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    return np.argmin(dists, axis=1)


def sample_in_voronoi_cell(rng, all_centroids, target_idx, center, radius,
                           n_samples, max_rejection_iters=500):
    """Sample uniformly from the part of a ball that lies in one Voronoi cell.

    There's no neat closed form for that intersection, so we do it by rejection:
    scatter candidate points uniformly through the whole ball, keep only the
    ones that land in the target cell (``target_idx``), and repeat until we have
    enough. Works in any dimension -- 2-D takes the faster disk path, higher d
    goes through the general ball sampler.

    Two safety valves keep this from running forever or returning too few
    points: we cap the number of rejection rounds at ``max_rejection_iters``,
    and if we still come up short (a very thin cell can starve the sampler) we
    top up the rest with a small Gaussian blob around the cell's centroid.
    """
    if n_samples <= 0:
        return np.empty((0, all_centroids.shape[1]), dtype=np.float64)

    center = np.asarray(center, dtype=np.float64)
    d = center.shape[0]
    collected = []
    remaining = n_samples

    for _ in range(max_rejection_iters):
        # Over-draw (4x the shortfall, min 64) since most candidates will be
        # rejected -- generating a few extra beats looping more often.
        batch = max(remaining * 4, 64)
        c_tile = np.tile(center, (batch, 1))
        r_fill = np.full(batch, radius)
        if d == 2:
            candidates = uniform_in_disk_vec(rng, c_tile, r_fill)
        else:
            candidates = uniform_in_ball_batch(rng, c_tile, r_fill)
        # Keep only the candidates whose nearest centroid is the target one.
        labels = assign_voronoi(candidates, all_centroids)
        accept = labels == target_idx
        if accept.any():
            collected.append(candidates[accept])
            remaining -= int(accept.sum())
        if remaining <= 0:
            break

    if len(collected) == 0:
        # Never landed a single point in the cell -- fall back entirely to a
        # tight jitter around the centroid so the caller still gets its count.
        return all_centroids[target_idx] + rng.normal(
            0, radius * 0.05, (n_samples, d)
        )

    result = np.concatenate(collected, axis=0)[:n_samples]
    if len(result) < n_samples:
        # Got some, but not all: pad the remainder the same way.
        shortfall = n_samples - len(result)
        filler = all_centroids[target_idx] + rng.normal(
            0, radius * 0.05, (shortfall, d)
        )
        result = np.concatenate([result, filler], axis=0)
    return result


# ---------------------------------------------------------------------------
# Von Mises-Fisher (vMF) directional sampling -- d-dimensional generalisation
# ---------------------------------------------------------------------------

def sample_vmf(rng, mu, kappa, n_samples):
    """Draw unit vectors from the von Mises-Fisher distribution on the sphere.

    vMF is the sphere's answer to a Gaussian: samples cluster around a mean
    direction ``mu``, with ``kappa`` playing the role of inverse spread (0 is
    uniform over the whole sphere, large values hug ``mu``). We special-case
    the two easy situations and use the workhorse algorithm for the rest:

    * ``mu`` effectively zero -> no preferred direction, so just sample
      uniformly on the sphere;
    * d == 2 -> the sphere is a circle, and this collapses to ordinary Von
      Mises on the angle;
    * d >= 3 -> Wood's (1994) acceptance-rejection scheme.

    References
    ----------
    Wood, A. T. A. (1994). Simulation of the von Mises Fisher distribution.
    Communications in Statistics - Simulation and Computation, 23(1), 157-164.
    """
    mu = np.asarray(mu, dtype=np.float64)
    d = len(mu)
    norm = np.linalg.norm(mu)
    if norm < 1e-30:
        # No usable mean direction: fall back to a uniform sphere sample.
        z = rng.standard_normal((n_samples, d))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        return z
    mu = mu / norm

    if d == 2:
        # On the circle, vMF *is* the 1-D Von Mises on the polar angle.
        mu_angle = np.arctan2(mu[1], mu[0])
        angles = rng.vonmises(mu_angle, kappa, n_samples)
        return np.column_stack([np.cos(angles), np.sin(angles)])

    # --- Wood (1994) algorithm for d >= 3 ---------------------------------
    # The trick is to sample the coordinate w = <x, mu> along the mean
    # direction, draw the rest uniformly on the orthogonal sub-sphere, then
    # rotate the whole thing so the mean lines up with the real mu.
    #
    # Step 1: precompute the tuning constants b, x0, c that the acceptance
    # test depends on.
    b = _vmf_wood_b(kappa, d)
    x0 = (1.0 - b) / (1.0 + b)
    c = kappa * x0 + (d - 1) * np.log(1.0 - x0 ** 2)

    # Sample w by rejection, filling the buffer in vectorised passes.
    w_samples = np.empty(n_samples)
    accepted = 0
    while accepted < n_samples:
        # Ask for noticeably more than we still need so a single pass usually
        # finishes the job even after rejections.
        needed = (n_samples - accepted) * 3 + 64
        # Candidate w via a Beta draw (Wood's reparameterisation).
        z = rng.beta((d - 1) / 2.0, (d - 1) / 2.0, size=needed)
        w = (1.0 - (1.0 + b) * z) / (1.0 - (1.0 - b) * z)
        # Accept in log-space to stay numerically stable for large kappa.
        u = rng.uniform(size=needed)
        log_accept = kappa * w + (d - 1) * np.log(1.0 - x0 * w) - c
        mask = np.log(u) < log_accept
        good = w[mask]
        take = min(len(good), n_samples - accepted)
        w_samples[accepted: accepted + take] = good[:take]
        accepted += take

    # Step 2: the part orthogonal to the mean is uniform on the (d-1)-sphere.
    v = rng.standard_normal((n_samples, d - 1))
    v_norm = np.linalg.norm(v, axis=1, keepdims=True)
    v_norm = np.maximum(v_norm, 1e-30)
    v = v / v_norm  # uniform on S^{d-2}

    # Assemble each sample as (sqrt(1 - w^2) * v, w): the tangential part
    # scaled to sit on the sphere, with w as the coordinate along e_d.
    w = w_samples[:, np.newaxis]                       # (n, 1)
    x = np.concatenate(
        [np.sqrt(1.0 - w ** 2) * v, w], axis=1       # (n, d)
    )

    # Step 3: right now everything is built around the pole e_d; rotate so
    # that pole becomes the requested mu.
    return _vmf_rotate(x, mu)


def _vmf_wood_b(kappa, d):
    """The ``b`` constant from Wood (1994) that shapes the proposal Beta."""
    dm1 = d - 1
    sqrt_term = np.sqrt(4.0 * kappa ** 2 + dm1 ** 2)
    b = dm1 / (2.0 * kappa + sqrt_term - 2.0 * kappa)
    return b


def _vmf_rotate(x, mu):
    """Rotate samples so the pole ``e_d`` is carried onto ``mu``.

    :func:`sample_vmf` builds its samples around the last basis vector e_d, so
    this is the final "aim it at mu" step. A single Householder reflection
    ``H = I - 2 v v^T`` (with ``v`` the normalised ``e_d - mu``) does the job
    and is cheaper than assembling a full rotation matrix. If ``mu`` already
    equals ``e_d`` there's nothing to rotate.
    """
    d = len(mu)
    e_d = np.zeros(d)
    e_d[-1] = 1.0

    diff = e_d - mu
    diff_norm = np.linalg.norm(diff)
    if diff_norm < 1e-10:
        return x  # mu already coincides with e_d -- leave x untouched
    v = diff / diff_norm

    # Apply the reflection as H x = x - 2 v (v^T x), avoiding the explicit
    # (d, d) matrix.
    vTx = x @ v        # (n,)
    return x - 2.0 * vTx[:, np.newaxis] * v[np.newaxis, :]


def perturb_directions_nd(V, ang_std, rng):
    """Jitter unit direction vectors by a small amount, in any dimension.

    Rather than construct a rotation per dimension, we just add isotropic
    Gaussian noise (std ``ang_std``) to each vector and re-normalise. It's a
    cheap, dimension-agnostic stand-in for a small random rotation. In 2-D it
    works out to be the same as rotating by an angle drawn from
    ``N(0, ang_std^2)``. The inputs don't have to be perfectly unit length --
    they're re-normalised on the way out anyway.
    """
    V = np.asarray(V, dtype=np.float64)
    noise = rng.normal(0.0, ang_std, size=V.shape)
    V_perturbed = V + noise
    norms = np.linalg.norm(V_perturbed, axis=1, keepdims=True)
    # Floor the norms so re-normalisation can't blow up on a near-zero vector.
    norms = np.maximum(norms, 1e-30)
    return V_perturbed / norms


def sample_radial_nd(rng, r_inner, r_outer, dim, n):
    """Volume-uniform radii inside a d-dimensional spherical shell.

    Generalises the disk's ``sqrt(U)`` rule to an annulus/shell between
    ``r_inner`` and ``r_outer``: interpolate uniformly in *volume* (i.e. in
    ``r**dim``) and take the ``dim``-th root. Set ``r_inner = 0`` and you're
    back to sampling a solid ball. ``r_inner`` and ``r_outer`` are per-sample
    arrays, so different samples can use different shells.
    """
    u = rng.random(n)
    # Interpolate between the two radii in volume space, then undo the power.
    r_in_d = r_inner ** dim
    r_out_d = r_outer ** dim
    return (u * (r_out_d - r_in_d) + r_in_d) ** (1.0 / dim)


def vmf_in_ball(rng, center, radius, mu, kappa, n_samples):
    """Ball sampling with a directional bias -- the d-D analogue of
    :func:`vonmises_in_disk`.

    Directions come from vMF(mu, kappa) so points lean towards ``mu``, while
    the radius stays volume-uniform (``r ~ R * U^{1/d}``, same as the unbiased
    ball). Together that fills the ball but skews the density towards the
    preferred direction.
    """
    center = np.asarray(center, dtype=np.float64)
    d = len(center)
    # Biased directions from vMF, then volume-uniform radii to place them.
    directions = sample_vmf(rng, mu, kappa, n_samples)   # (n, d), unit vectors
    u = rng.uniform(size=n_samples)
    r = radius * (u ** (1.0 / d))
    return center + r[:, np.newaxis] * directions
