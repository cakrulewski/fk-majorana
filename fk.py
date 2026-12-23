import torch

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