"""Code numbers and the partitioned equilibrium equations for 132STA."""

import numpy as np


def code_numbers_from_nodes(node_numbers, dofs_per_node):
    """Return the full code numbers for an ordered list of nodes.

    node_numbers:  (n_nodes,) one-based node numbers in the desired order
    dofs_per_node: number of displacement components per node, such as 2 for
                   a truss or plane elasticity and 3 for a frame

    Returns a 1D integer array of one-based full code numbers.
    For nodes [3, 1] with three components per node, the result is
    [7, 8, 9, 1, 2, 3]. Subtract 1 when forming Python array indices.
    """
    if not isinstance(dofs_per_node, (int, np.integer)) or dofs_per_node <= 0:
        raise ValueError("dofs_per_node must be a positive integer.")

    node_numbers = np.asarray(node_numbers)
    if node_numbers.ndim != 1:
        raise ValueError("node_numbers must be a 1D list of node numbers.")
    if node_numbers.size == 0:
        return np.array([], dtype=int)
    if (not np.issubdtype(node_numbers.dtype, np.integer)
        or np.any(node_numbers < 1)):
        raise ValueError("node_numbers must be positive integers starting at 1.")

    node_numbers = node_numbers.astype(int, copy=False)
    node_offsets = dofs_per_node * (node_numbers - 1)
    local_code_numbers = np.arange(1, dofs_per_node + 1)

    return (node_offsets[:, None] + local_code_numbers).ravel()


def solve_partitioned_system(K, d, f, free_indices, prescribed_indices):
    """Return free displacements d_U and reactions R_C at prescribed DOFs.

    K is the full (n, n) stiffness matrix. d is a length-n displacement vector
    with the prescribed values at C, and f is the full applied nodal load vector.
    The two index arrays form a zero-based partition of all n DOFs. Convert
    one-based code numbers to indices before calling this function.

    Each returned vector follows the order of its index array. Insert d_U at U
    to form the full solution d. Then R_C equals (K @ d - f)[C].
    """
    K = np.asarray(K, dtype=float)
    d = np.asarray(d, dtype=float)
    f = np.asarray(f, dtype=float)
    if f.ndim != 1 or d.shape != f.shape or K.shape != (f.size, f.size):
        raise ValueError("Use a square K and matching one-dimensional d and f.")

    U = np.asarray(free_indices)
    C = np.asarray(prescribed_indices)
    for indices in (U, C):
        if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
            raise ValueError("Use one-dimensional arrays of integer DOF indices.")
    U = U.astype(int)
    C = C.astype(int)
    if not np.array_equal(np.sort(np.concatenate((U, C))), np.arange(f.size)):
        raise ValueError("Free and prescribed indices must partition the degrees of freedom.")

    K_UU = K[np.ix_(U, U)]
    K_UC = K[np.ix_(U, C)]
    K_CU = K[np.ix_(C, U)]
    K_CC = K[np.ix_(C, C)]

    d_C = d[C]
    d_U = np.linalg.solve(K_UU, f[U] - K_UC @ d_C)
    R_C = K_CU @ d_U + K_CC @ d_C - f[C]
    return d_U, R_C
