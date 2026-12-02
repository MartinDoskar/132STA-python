"""Bilinear four-node rectangular elements for 2D linear elasticity.

Coordinates are [x, y], with x to the right and y upward in the course example.
Use the corner order in geometry_rectangle_2d and the displacement order
[u_1, v_1, ..., u_4, v_4]. Strains use engineering shear gamma_xy.
Use a consistent system of units for all inputs and outputs.
"""

import numpy as np

from .geometry import REFERENCE_RECTANGLE_CORNERS, geometry_rectangle_2d


# Two Gauss points along each reference axis, each with a weight of one.
GAUSS_POINTS_2X2 = tuple(
    (xi / np.sqrt(3), eta / np.sqrt(3)) for xi, eta in REFERENCE_RECTANGLE_CORNERS
)


def constitutive_matrix_plane_elasticity(E, nu, plane_model="stress"):
    """Return D (3x3) for isotropic plane stress or plane strain.

    E is Young's modulus, nu is Poisson's ratio, and plane_model is 'stress' or
    'strain'. D maps [epsilon_x, epsilon_y, gamma_xy] to [sigma_x, sigma_y,
    tau_xy].
    """
    if not np.isfinite([E, nu]).all() or E <= 0 or not -1 < nu < 0.5:
        raise ValueError("Use E > 0 and -1 < nu < 0.5 for isotropic elasticity.")
    if plane_model == "stress":
        return E / (1 - nu**2) * np.array([
            [1., nu, 0.],
            [nu, 1., 0.],
            [0., 0., (1 - nu) / 2],
        ])
    if plane_model == "strain":
        return E / ((1 + nu) * (1 - 2*nu)) * np.array([
            [1 - nu, nu, 0.],
            [nu, 1 - nu, 0.],
            [0., 0., (1 - 2*nu) / 2],
        ])
    raise ValueError("plane_model must be 'stress' or 'strain'.")


def strain_displacement_matrix_rectangle(xy, xi_eta):
    """Return B (3x8) at natural coordinates (xi, eta) in the reference square.

    xy is the (4, 2) array of physical corner coordinates in element order.
    B @ de gives [epsilon_x, epsilon_y, gamma_xy], where de contains the
    two displacement components of each corner in element order.
    """
    Lx, Ly = geometry_rectangle_2d(xy)
    xi_eta = np.asarray(xi_eta, dtype=float)
    if xi_eta.shape != (2,) or not np.isfinite(xi_eta).all():
        raise ValueError("xi_eta must contain two finite natural coordinates.")
    xi, eta = xi_eta
    xi_nodes, eta_nodes = np.asarray(REFERENCE_RECTANGLE_CORNERS).T

    # Differentiate N_i = (1 + xi_i*xi)*(1 + eta_i*eta)/4 and apply the map.
    dN_dx = xi_nodes * (1 + eta_nodes * eta) / (2 * Lx)
    dN_dy = eta_nodes * (1 + xi_nodes * xi) / (2 * Ly)

    B = np.zeros((3, 8))
    B[0, 0::2] = dN_dx
    B[1, 1::2] = dN_dy
    B[2, 0::2] = dN_dy
    B[2, 1::2] = dN_dx
    return B


def stiffness_matrix_elasticity(D, xy, t):
    """Integrate B.T @ D @ B over an axis-aligned rectangle with thickness t.

    Returns the 8x8 element stiffness matrix Ke in [u_1, v_1, ..., u_4, v_4]
    order. The 2x2 Gauss rule integrates the stiffness exactly for constant
    D and t on an axis-aligned rectangle.
    """
    D = _as_constitutive_matrix(D)
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Thickness t must be finite and positive.")
    Lx, Ly = geometry_rectangle_2d(xy)
    jacobian_det = Lx * Ly / 4

    Ke = np.zeros((8, 8))
    for gauss_point in GAUSS_POINTS_2X2:
        B = strain_displacement_matrix_rectangle(xy, gauss_point)
        Ke += B.T @ D @ B  # The four reference weights are all one.
    return t * jacobian_det * Ke


def stress_components_elasticity(D, xy, de, xi_eta=(0., 0.)):
    """Return in-plane [sigma_x, sigma_y, tau_xy] at the given natural point.

    The center (0, 0) is the default. D is the plane constitutive matrix and
    de contains the eight element displacement components.
    """
    D = _as_constitutive_matrix(D)
    de = np.asarray(de, dtype=float)
    if de.shape != (8,) or not np.isfinite(de).all():
        raise ValueError("de must contain eight finite element displacements.")
    B = strain_displacement_matrix_rectangle(xy, xi_eta)
    strain = B @ de
    return D @ strain


def _as_constitutive_matrix(D):
    D = np.asarray(D, dtype=float)
    if D.shape != (3, 3) or not np.isfinite(D).all():
        raise ValueError("D must be a finite 3x3 constitutive matrix.")
    return D
