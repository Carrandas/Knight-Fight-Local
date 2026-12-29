import numpy as np
def vnormals(P, F):
    a = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]); N = np.zeros_like(P); [np.add.at(N, F[:, i], a) for i in range(4)]; return N / np.maximum(1e-12, np.linalg.norm(N, axis=1, keepdims=True))
def relax(P, F, it):
    """Evens out toes and small forms"""
    E = np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]); E = np.concatenate([E, E[:, ::-1]]); c = np.bincount(E[:, 0], minlength=len(P))[:, None]
    for _ in range(it): S = np.zeros_like(P); np.add.at(S, E[:, 0], P[E[:, 1]]); P = .5 * P + .5 * S / np.maximum(c, 1)
    return P
