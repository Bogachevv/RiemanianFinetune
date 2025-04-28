import torch
from torch.optim import Optimizer
import torch.nn as nn


class FixedRank:
    def __init__(self, r: int):
        self.r = r

        # point = A @ B ~ (A, B) 
        # A \in St(m, r), left orthogonalization
        #
        # vec = A_l @ dot_B + dot_A @ B_r
        # A_l \in St(m, r), B_r \in St(n, r) 

    def retraction(self, point, tangent_vec):
        # REWRITE
        # A, B = point
        # dot_A, dot_B = tangent_vec

        # Z = A @ dot_B + dot_A @ B
        Z = self.embedding(point, tangent_vec)
        U, S, Vt = torch.linalg.svd(Z, full_matrices=False)

        new_A = U[:, :self.r]
        new_B = (torch.diag(S) @ Vt)[:self.r, :]
        return [new_A, new_B]

    def embedding(self, point: list, vec: list) -> torch.Tensor: 
        U_l, _ = point
        _, Vt_r = self.to_right(point)

        return U_l @ vec[1] + vec[0] @ Vt_r

    def to_right(self, point: list):
        A, B = point 
        # A \in St(m, r)

        Q, R = torch.linalg.qr(B.T)
        B = Q.T
        A = A @ R.T

        return [A, B]

    def euclidian_to_reimanian(self, point: list, vec: list) -> list:
        A, B = point
        dot_A, dot_B = vec

        # project dot_A on orhogonal complement to span(A)
        dot_A -= A @ (A.T @ dot_A)

        # process to left-right orhogonalization
        Q, R = torch.linalg.qr(B.T)
        dot_A = dot_A @ R.T

        return dot_A, dot_B

    def transport(self, point_X: list, point_Y: list, vec_X: list):
        U_l, _ = point_Y
        _, Vt_r = self.to_right(point_Y)

        assert torch.allclose(U_l.T @ U_l, torch.eye(self.r, dtype=U_l.dtype), atol=1e-6)
        assert torch.allclose(Vt_r @ Vt_r.T, torch.eye(self.r, dtype=Vt_r.dtype), atol=1e-6)

        Z = self.embedding(point_X, vec_X) # REWRITE IT
        dot_U = (Z - U_l @ (U_l.T @ Z)) @ Vt_r.T
        dot_V = U_l.T @ Z
        return [dot_U, dot_V]


class RiemannLora(Optimizer):
    def __init__(self,param_groups, **defaults):
        
        lr = defaults.get('lr', 0.001)
        beta = defaults.get('beta', 0.99)
        super().__init__(param_groups, {'lr' : lr, 'beta': beta})
    
        self.manifold = FixedRank(r=25)

        # REWRITE
        self.momentum = [None] * len(self.param_groups)
        self.prev_point = [None] * len(self.param_groups)

    @torch.no_grad()
    def get_deltas(self, A, B) -> list:
        dot_A = A.grad.T
        dot_B = B.grad.T

        return self.manifold.euclidian_to_reimanian(
            point=[A.T, B.T],
            vec=[dot_A, dot_B]
        )

    @torch.no_grad()
    def apply_momentum(self, point: list, vec: list, group_idx: int, beta: float) -> list:
        
        if self.momentum[group_idx] is None:
            self.momentum[group_idx] = vec
            self.prev_point[group_idx] = point
            
            return vec
        
        m_vec = self.manifold.transport(
            point_X=self.prev_point[group_idx], # source tangent space
            point_Y=point,                      # destination tangent space
            vec_X=self.momentum[group_idx]      # momentum vector from source tangent space
        )
        dot_A = beta * m_vec[0] + (1 - beta) * vec[0]
        dot_B = beta * m_vec[1] + (1 - beta) * vec[1]

        self.prev_point[group_idx] = point
        self.momentum[group_idx] = [dot_A, dot_B]

        return dot_A, dot_B

    @torch.no_grad()
    def step(self):
        for group_idx, group in enumerate(self.param_groups):
            A_idx = group['param_names'].index('lora_A.weight')
            B_idx = group['param_names'].index('lora_B.weight')
            
            A = group['params'][A_idx]  ## is orhogonal
            B = group['params'][B_idx]
            r = A.shape[0]

            lr = group['lr']
            beta = group['beta']
            
            dot_A, dot_B = self.get_deltas(A, B)

            A = A.T
            B = B.T

            dot_A, dot_B = self.apply_momentum(
                point=[A, B], vec=[dot_A, dot_B],
                group_idx=group_idx, beta=beta
            )

            new_A, new_B = self.manifold.retraction(
                point=[A, B],
                tangent_vec=[-lr * dot_A, B - lr * dot_B]
            )

            group['params'][A_idx].copy_(new_A.T)
            group['params'][B_idx].copy_(new_B.T)
