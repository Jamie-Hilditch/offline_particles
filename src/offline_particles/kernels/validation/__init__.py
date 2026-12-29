"""Validation kernels for offline particles."""

import functools

from ...spatial_arrays import BBox
from .._kernels import BoundKernel
from ._domain_bounds import construct_domain_bounds_kernel
from ._finite_indices import finite_indices_kernel

__all__ = [
    "construct_domain_bounds_kernel",
    "construct_validation_kernel",
    "construct_validation_kernel_from_bbox",
    "finite_indices_kernel",
]


@functools.cache
def construct_validation_kernel(
    zmin: float,
    zmax: float,
    ymin: float,
    ymax: float,
    xmin: float,
    xmax: float,
) -> BoundKernel:
    """Construct a bound kernel that checks that particles have finite indices and remain in the domain.

    Parameters
    ----------
    zmin : float
        Minimum z index of the domain.
    zmax : float
        Maximum z index of the domain.
    ymin : float
        Minimum y index of the domain.
    ymax : float
        Maximum y index of the domain.
    xmin : float
        Minimum x index of the domain.
    xmax : float
        Maximum x index of the domain.

    Returns
    -------
    BoundKernel
        A bound kernel that checks that particles have finite indices and remain in the domain.

    Raises
    ------
    ValueError
        If the minimum index on any axis exceeds the corresponding maximum.

    Notes
    -----
    Both ends of each interval are inclusive. The kernel updates the particle
    status in place, skipping inactive particles. It checks for nonfinite
    indices first. For finite indices, a horizontal violation takes precedence
    over a vertical one.

    Examples
    --------
    Validate four particles. The first is on the boundary, the second has a
    nonfinite index, the third is outside both the vertical and horizontal
    bounds, and the last is already inactive.

    >>> import numpy as np
    >>> from offline_particles.kernels.status import Status
    >>> from offline_particles.kernels.validation import construct_validation_kernel
    >>> check = construct_validation_kernel(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    >>> status = np.array([Status.NORMAL, Status.NORMAL, Status.NORMAL, Status.INACTIVE], dtype=np.uint8)
    >>> properties = {
    ...     "status": status,
    ...     "zidx": np.array([1.0, np.nan, -0.5, np.nan]),
    ...     "yidx": np.zeros(4),
    ...     "xidx": np.array([0.0, 0.5, 1.5, 0.0]),
    ... }
    >>> check.kernel(properties, {}, {})
    >>> [Status(value).name for value in status]
    ['NORMAL', 'NONFINITE', 'OUT_OF_DOMAIN', 'INACTIVE']
    """
    domain_bounds_kernel = construct_domain_bounds_kernel(zmin, zmax, ymin, ymax, xmin, xmax)
    return BoundKernel.chain(finite_indices_kernel, domain_bounds_kernel)


@functools.cache
def construct_validation_kernel_from_bbox(bbox: BBox) -> BoundKernel:
    """Construct a bound kernel that checks that particles have finite indices and remain in the domain.

    Parameters
    ----------
    bbox : BBox
        The bounding box defining the domain.

    Returns
    -------
    BoundKernel
        A bound kernel that checks that particles have finite indices and remain in the domain.
    """
    return construct_validation_kernel(
        zmin=bbox.zmin,
        zmax=bbox.zmax,
        ymin=bbox.ymin,
        ymax=bbox.ymax,
        xmin=bbox.xmin,
        xmax=bbox.xmax,
    )
