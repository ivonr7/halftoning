from scipy import ndimage
import array_api_compat as aapi
import array_api_compat.numpy as np


def intensity_to_circle(
    intensity: float | np.ndarray, patch_size: int, max_r_pct: float = 0.5
):
    """Generate a single boolean circle mask for one intensity value.

    The circle is centered in a ``patch_size x patch_size`` grid. Its radius
    is proportional to ``intensity`` — a value of 1.0 fills the entire
    grid (up to ``max_rad_pct`` of the patch), while 0.0 yields an empty mask.

    Parameters
    ----------
    intensity : float
        Pixel intensity in [0, 1]. Maps linearly to circle area.
    patch_size : int
        Side length of the square output mask in pixels.
    max_rad_pct : float, optional
        Maximum circle radius as a fraction of ``patch_size`` (default 0.5).
    out : np.ndarray, optional
        Unused (kept for API compatibility).

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(patch_size, patch_size)`` where ``True``
        marks pixels inside the circle.
    """
    if type(intensity) is float:
        intensity = np.asarray(intensity)
    xp = aapi.array_namespace(intensity)
    c = patch_size // 2
    max_r2 = (patch_size * max_r_pct) ** 2

    y, x = xp.ogrid[:patch_size, :patch_size]
    dist2 = (y - c) ** 2 + (x - c) ** 2
    r2 = intensity * max_r2

    if intensity.ndim == 0:
        return dist2 <= r2
    return dist2 <= r2[..., xp.newaxis, xp.newaxis]


def intensity_to_ellipse(
    intensity: float | np.ndarray,
    angle: float | np.ndarray,
    patch_size: int,
    max_rad_pct: float = 0.5,
):
    """Generate boolean elliptical masks for one or more intensity/angle pairs.

    Each ellipse is centered in a ``patch_size x patch_size`` grid. The
    semi-axes of the ellipse are derived from the intensity (which sets the
    overall radius) and the angle (which controls the orientation and
    eccentricity). The x semi-axis is ``cos(angle) * r`` and the y semi-axis
    is ``sin(angle) * r``, where ``r = intensity * max_rad_pct * patch_size``.
    An intensity of 1.0 fills the grid up to ``max_rad_pct``, while 0.0
    yields an empty mask.

    When ``intensity`` and ``angle`` are arrays, they must be broadcastable
    to the same shape. The result contains one elliptical mask per element,
    with the mask dimensions prepended to the intensity array's shape.

    Parameters
    ----------
    intensity : float or np.ndarray
        Pixel intensity in [0, 1]. Maps linearly to the ellipse radius.
    angle : float or np.ndarray
        Orientation angle in radians, controlling how the radius is split
        between the x and y semi-axes. Typically derived from the local
        image gradient direction (e.g. via ``np.arctan2(sobel_v, sobel_h)``).
    patch_size : int
        Side length of the square output mask in pixels.
    max_rad_pct : float, optional
        Maximum ellipse radius as a fraction of ``patch_size`` (default 0.5).

    Returns
    -------
    np.ndarray
        Boolean array where ``True`` marks pixels inside the ellipse(s).
        For scalar inputs the shape is ``(patch_size, patch_size)``; for
        array inputs of shape ``S`` the shape is
        ``(patch_size, patch_size, *S)``.
    """
    if type(intensity) is float:
        intensity = np.asarray(intensity)
    xp = aapi.array_namespace(intensity)
    c = patch_size // 2
    max_r = patch_size * max_rad_pct
    r = intensity * max_r

    y, x = xp.ogrid[:patch_size, :patch_size]
    wx = xp.cos(angle) * r
    wy = xp.sin(angle) * r
    dist2 = ((y[..., xp.newaxis, xp.newaxis] - c) / wy) ** 2 + (
        (x[..., xp.newaxis, xp.newaxis] - c) / wx
    ) ** 2

    if intensity.ndim == 0:
        return dist2 <= 1

    return dist2 <= 1


def gray2halftone(
    img: np.ndarray,
    *args,
    tile_side: int = 7,
    max_ratio: float = 0.5,
    anisotropic: bool = False,
    **kwargs,
):
    """
    Halftoning Workflow:
    - greyscale image of arbitrary size
    -tile_side: side length of patches for circles
    - max_ratio: maximum circle radius as percentage of tile_side (0.5 means circles touch at edges)
    """

    xp = aapi.array_namespace(img)
    # Crop Image to nearest multiple of tile_size
    patch_h = img.shape[0] // tile_side * tile_side
    patch_w = img.shape[1] // tile_side * tile_side
    img = img[:patch_h, :patch_w]

    # Resize image with antialiasing to get patching intensity
    blurred = ndimage.gaussian_filter(
        img, sigma=(np.sqrt(tile_side), np.sqrt(tile_side)), *args, **kwargs
    )
    patches = blurred[::tile_side, ::tile_side]
    # Transform Intesity values to patches filled with dots or ellipses
    if anisotropic:
        patch_angle = xp.atan2(
            ndimage.sobel(patches, axis=1), ndimage.sobel(patches, axis=0)
        )
        tiles = intensity_to_ellipse(
            patches, patch_angle, tile_side, max_ratio
        ).transpose(2, 0, 3, 1)
    else:
        # Generate Dots
        tiles = intensity_to_circle(patches, tile_side, max_ratio).transpose(0, 2, 1, 3)
    return tiles.reshape(img.shape)


def rgb2halftone(img: np.ndarray, *args, angle: float = 3, **kwargs):
    """
    Color Halftoning Workflow
    works by applying gray level haltoning to each color channel and then rotating each image
    slightly relative to each other.
    """
    return np.stack(
        [
            ndimage.rotate(
                gray2halftone(img[..., i], *args, **kwargs), a, reshape=False
            )
            for i, a in zip(range(img.shape[-1]), [-angle, 0, angle])
        ],
        axis=-1,
    )
