"""Geometry of straight line and axis-aligned rectangular elements."""

import numpy as np


# The (xi, eta) corner pairs correspond to the rows of the physical rectangle.
REFERENCE_RECTANGLE_CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))


def geometry_line_2d(xa, xb):
    """Return the length and direction cosines from endpoints a and b.

    xa: (2,) global endpoint coordinates [x, z] of node a
    xb: (2,) global endpoint coordinates [x, z] of node b

    Returns (L, c, s), where L is the line length and c, s are the direction
    cosines from a to b.
    """
    xa = np.asarray(xa, dtype=float)
    xb = np.asarray(xb, dtype=float)
    if xa.shape != (2,) or xb.shape != (2,):
        raise ValueError("xa and xb must each contain two coordinates: [x, z].")
    if not np.isfinite(xa).all() or not np.isfinite(xb).all():
        raise ValueError("Endpoint coordinates must be finite.")

    dx, dz = xb - xa
    L = np.hypot(dx, dz)
    if L == 0:
        raise ValueError("The two endpoints of a line must not coincide.")

    return L, dx / L, dz / L


def geometry_rectangle_2d(xy):
    """Return the positive edge lengths (Lx, Ly) of an axis-aligned rectangle.

    xy is a (4, 2) array of [x, y] coordinates in this order:
    (xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax).
    The map from the reference square [-1, 1]^2 to this rectangle has the
    constant Jacobian determinant Lx*Ly/4.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (4, 2) or not np.isfinite(xy).all():
        raise ValueError("xy must contain four finite [x, y] pairs.")

    offsets = xy - xy[0]
    Lx, Ly = offsets[2]
    if Lx <= 0 or Ly <= 0:
        raise ValueError("Rectangle edge lengths Lx and Ly must be positive.")
    expected_offsets = np.array([[0., 0.], [Lx, 0.], [Lx, Ly], [0., Ly]])
    if not np.allclose(offsets, expected_offsets, rtol=0, atol=1e-10 * np.array([Lx, Ly])):
        raise ValueError("Use an axis-aligned rectangle in the documented corner order.")

    return Lx, Ly
