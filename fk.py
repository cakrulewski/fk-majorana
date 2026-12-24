import torch
from itertools import combinations


def majoranas(n):
    """Return n Hermitian Majorana matrices as a (n, d, d) complex128 tensor."""
    
    "setting up the Pauli matrices"
    I = torch.eye(2, dtype=torch.complex128)
    X = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    Y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
    Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)

    "constructing Majoranas using the JW formula"
    num_qubits = (n + 1) // 2  # n / 2, rounded up
    gammas = []
    for q in range(num_qubits):
        for pauli in (X, Y):
            # one 2x2 factor per qubit: Z before site q, the Pauli at site q, and identity after
            factors = [Z] * q + [pauli] + [I] * (num_qubits - q - 1)
            gamma = factors[0]
            for factor in factors[1:]:
                gamma = torch.kron(gamma, factor)
            gammas.append(gamma)

    return torch.stack(gammas[:n])  # for odd n, this drops the extra one


def quartic_terms(gammas):
    """Return all products of four different Majoranas g_i g_j g_k g_l with i < j < k < l (to avoid repetition)

    gammas:   tensor of shape (number of copies, d, d); gammas[j-1] is gamma^(j)
    supports: list of index tuples (j1, j2, j3, j4), counted from 0
    terms:    tensor of shape (number of supports, d, d)
    """
    supports = list(combinations(range(len(gammas)), 4))
    terms = torch.stack([gammas[j1] @ gammas[j2] @ gammas[j3] @ gammas[j4]  # multiply the Majorana ops together
                         for j1, j2, j3, j4 in supports])
    return supports, terms


def hamiltonian(couplings, terms):
    """Return the sum of couplings[m] * terms[m]"""
    return torch.einsum("m,mab->ab", couplings.to(terms.dtype), terms) 
    # Einstein summation over m, with ab the remaining matrix indices
    # (a faster version of H = sum(couplings[m] * terms[m] for m in range(len(terms))) )


def spectral_gap(H):
    """Return E1 - E0, counting degeneracy (a degenerate ground state has gap 0)."""
    energies = torch.linalg.eigvalsh(H)
    return energies[1] - energies[0]


W_SIGNS = {
    "1234": +1, "1256": +1, "1278": +1, "3456": +1, "3478": +1,
    "5678": +1, "1357": +1, "1368": -1, "1458": -1, "1467": -1,
    "2358": -1, "2367": -1, "2457": -1, "2468": +1,
}

def W_couplings(supports):
    """Return the vector of couplings that gives W."""
    couplings = torch.zeros(len(supports), dtype=torch.float64)
    for label, sign in W_SIGNS.items():
        support = tuple(int(digit) - 1 for digit in label)
        couplings[supports.index(support)] = sign
    return couplings