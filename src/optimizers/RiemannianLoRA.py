import math

import torch
from torch.optim import Optimizer
import torch.nn as nn


class FixedRank:
    def __init__(self, r: int, svd_driver: str = None):
        self.r = r
        self.svd_driver = svd_driver

        # point = A @ B ~ (A, B), with A in St(m, r) (left
        # orthogonalization). A tangent vector is represented as
        # A_l @ dot_B + dot_A @ B_r, where A_l and B_r have orthonormal
        # columns/rows respectively.
        
    def norm2(self, point, vec):
        dot_A, dot_B = vec
        _, B = point 
        return [torch.norm(dot_A)**2, torch.norm(dot_B)**2]

    def retraction(self, point, tangent_vec):
        A_part, B_part = self.embedding(point, tangent_vec, ambient=False)
        Q_l, R_l = torch.linalg.qr(A_part)
        Q_r, R_r = torch.linalg.qr(B_part.T)
        T = R_l @ R_r.T # (r, r)

        U, S, Vt = torch.linalg.svd(T, driver=self.svd_driver)
        U = U[:, :self.r]
        S = S[:self.r]
        Vt = Vt[:self.r, :]
        
        new_A = Q_l @ U
        new_B = torch.diag(S) @ Vt @ Q_r.T
        return [new_A, new_B]

    def embedding(self, point: list, vec: list, ambient: bool = True) -> torch.Tensor: 
        U_l, _ = point
        _, Vt_r = self.to_right(point)

        # return (m, n) matrix
        if ambient:
            return U_l @ vec[1] + vec[0] @ Vt_r
        
        left  = torch.cat([U_l, vec[0]],  dim=1)
        right = torch.cat([vec[1], Vt_r], dim=0)
        return [left, right]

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

        return dot_A, dot_B

    def transport(self, point_X: list, point_Y: list, vec_X: list):
        U_l, _ = point_Y
        _, Vt_r = self.to_right(point_Y)

        A_part, B_part = self.embedding(point_X, vec_X, ambient=False)
        # Z = A_part @ B_part
        dot_U = (A_part - U_l @ (U_l.T @ A_part)) @ (B_part @ Vt_r.T)
        dot_V = (U_l.T @ A_part) @ B_part
        return [dot_U, dot_V]


class RiemannianLora(Optimizer):
    def __init__(self, params, **defaults):
        
        lr = defaults.get('lr', 0.001)
        betas = defaults.get('betas', [0.9, 0.999])
        super().__init__(params, {'lr' : lr, 'betas': betas})
    
    @torch.no_grad()
    def apply_second_momentum(self, point: list, grad_vec: list, momentum_vec: list, state: dict, beta: list, manifold:FixedRank):
        # bias_factor1 = (1 - beta[0] ** (state['step'] + 1))
        # bias_factor2 = (1 - beta[1] ** (state['step'] + 1))
        
        norm = manifold.norm2(point=point, vec=grad_vec)
        
        if 'second_momentum' not in state:
            state['second_momentum'] = [norm[0] * (1-beta[1]), norm[1] * (1-beta[1])]
            
            addm = [1 / (torch.sqrt(state['second_momentum'][0]) + 1e-8), 1 / (torch.sqrt(state['second_momentum'][1]) + 1e-8)]
            dot_A, dot_B = momentum_vec[0] * addm[0], momentum_vec[1] * addm[1]
            
            return dot_A, dot_B
        
        state['second_momentum'] = [beta[1] * state['second_momentum'][0] + (1-beta[1]) * norm[0], beta[1] * state['second_momentum'][1] + (1-beta[1]) * norm[1]]

        addm = [1 / (torch.sqrt(state['second_momentum'][0]) + 1e-8), 1 / (torch.sqrt(state['second_momentum'][1]) + 1e-8)]
        dot_A, dot_B = momentum_vec[0] * addm[0], momentum_vec[1] * addm[1]
        
        return dot_A, dot_B 
    
    @torch.no_grad()
    def get_deltas(self, A, B, manifold: FixedRank) -> tuple[list, list]:
        # A = (A_l, 0)
        # B = (B, B_r)
        
        dot_A = A.grad.T  # (m, 2*r)
        dot_B = B.grad.T  # (2*r, n)

        r = manifold.r
        dot_A = dot_A[:, r:]
        dot_B = dot_B[:r, :]
        
        A = A.T[:, :r]
        B = B.T[:r, :]
        point = [A, B]
        
        vec = manifold.euclidian_to_reimanian(
            point=point,
            vec=[dot_A, dot_B]
        )

        return point, vec

    @torch.no_grad()
    def apply_momentum(self, point: list, vec: list, state: dict, manifold: FixedRank, beta: float) -> list:
        
        if 'momentum' not in state:
            state['momentum'] = vec[0] * (1-beta), vec[1] * (1-beta)
            state['prev_point'] = point
            
            return vec
        
        m_vec = manifold.transport(
            point_X=state['prev_point'], # source tangent space
            point_Y=point,               # destination tangent space
            vec_X=state['momentum']      # momentum vector from source tangent space
        )
        dot_A = beta * m_vec[0] + (1 - beta) * vec[0]
        dot_B = beta * m_vec[1] + (1 - beta) * vec[1]

        state['prev_point'] = point
        state['momentum'] = [dot_A, dot_B]

        return dot_A, dot_B

    @torch.no_grad()
    def step(self, closure=None):
        for group_idx, group in enumerate(self.param_groups):
            A_idx = group['param_names'].index('lora_A.weight')
            B_idx = group['param_names'].index('lora_B.weight')
            
            A = group['params'][A_idx]  ## is orhogonal
            B = group['params'][B_idx]
            r = A.shape[0] // 2

            lr = group['lr']
            beta = group['betas']
            
            state = self.state[A]
            if len(state) == 0:
                state['step'] = 0
                state['manifold'] = FixedRank(r=r)

            manifold = state['manifold']
            point, grad_vec = self.get_deltas(A, B, manifold=manifold)

            momentum_vec = self.apply_momentum(
                point=point, vec=grad_vec,
                state=state,
                manifold=manifold,
                beta=beta[0],
            )
            
            dot_A, dot_B = self.apply_second_momentum(
                point=point,
                grad_vec=grad_vec,
                momentum_vec=momentum_vec,
                state=state,
                beta=beta,
                manifold=manifold
            )

            new_A, new_B = manifold.retraction(
                point=point,
                tangent_vec=[-lr * dot_A, point[1] - lr * dot_B]
            )

            A_zero = torch.zeros_like(new_A)
            B_orth = torch.linalg.qr(new_B.T).Q.T

            new_A = torch.cat([new_A, A_zero], dim=1)
            new_B = torch.cat([new_B, B_orth], dim=0)

            group['params'][A_idx].copy_(new_A.T)
            group['params'][B_idx].copy_(new_B.T)
            state['step'] += 1


class RiemannianSGD(RiemannianLora):
    def __init__(self, params, **defaults):
        
        lr = defaults.get('lr', 0.001)
        momentum = defaults.get('momentum', 0.0)

        betas = [momentum, 0.0]
        super().__init__(params, **{'lr' : lr, 'betas': betas})

    @torch.no_grad()
    def apply_second_momentum(self, point: list, grad_vec: list, momentum_vec: list, state: dict, beta: list, manifold: FixedRank):
        # does nothing

        return momentum_vec


class Riemannion(Optimizer):
    def __init__(self, params, **defaults):
        
        lr = defaults.get('lr', 0.001)
        momentum = defaults.get('momentum', 0.0)
        nesterov = defaults.get('nesterov', False)
        nuclear_scale = defaults.get('nuclear_scale', False)
        weight_decay = defaults.get('weight_decay', 0.0)
        super().__init__(params, {'lr' : lr, 'momentum': momentum, 'nesterov': nesterov, 'nuclear_scale': nuclear_scale, 'weight_decay': weight_decay})

        print(f"Riemannion params:\n\t{nesterov=}\n\t{nuclear_scale=}\n\t{lr=}\n\t{momentum=}\n\t{weight_decay=}")
        
        self.svd_driver = None

    @torch.no_grad()
    def get_deltas(self, A, B, manifold: FixedRank) -> tuple[list, list]:
        # A = (A_l, 0)
        # B = (B, B_r)
        
        dot_A = A.grad.T  # (m, 2*r)
        dot_B = B.grad.T  # (2*r, n)

        r = manifold.r
        dot_A = dot_A[:, r:]
        dot_B = dot_B[:r, :]
        
        A = A.T[:, :r]
        B = B.T[:r, :]
        point = [A, B]
        
        vec = manifold.euclidian_to_reimanian(
            point=point,
            vec=[dot_A, dot_B]
        )

        return point, vec

    def adjust_lr_for_muon(self, lr, m_shape: int, n_shape: int, r_shape: int, nuclear_scale: bool = False):
        if nuclear_scale:
            # scaling lr by nuclear norm of momentum in .apply_muon()
            return lr

        # We adjust the learning rate and weight decay based on the size of the parameter matrix
        # as describted in the paper

        # RMS(UV^T) = r / mn
        # scale = const * sqrt(mn / r)
        # RMS(scale * UV^T) = const ** 2

        unifying_constant = 0.2  # allows using a common lr for muon and adam
        adjusted_ratio = unifying_constant * math.sqrt(m_shape * n_shape / r_shape)
        adjusted_lr = lr * adjusted_ratio
        return adjusted_lr

    @torch.no_grad()
    def apply_momentum(self, point: list, vec: list, state: dict, manifold: FixedRank, beta: float, nesterov: bool) -> list:
        if 'momentum' not in state:
            state['momentum'] = vec[0], vec[1]
            state['prev_point'] = point
            
            return vec
        
        m_vec = manifold.transport(
            point_X=state['prev_point'], # source tangent space
            point_Y=point,               # destination tangent space
            vec_X=state['momentum']      # momentum vector from source tangent space
        )
        # dot_A = beta * m_vec[0] + (1 - beta) * vec[0]
        # dot_B = beta * m_vec[1] + (1 - beta) * vec[1]

        dot_A = beta * m_vec[0] + vec[0]
        dot_B = beta * m_vec[1] + vec[1]

        state['prev_point'] = point
        state['momentum'] = [dot_A, dot_B]

        if nesterov:
            dot_A = beta * m_vec[0] + vec[0]
            dot_B = beta * m_vec[1] + vec[1]

        return dot_A, dot_B

    def apply_muon(self, point: list, momentum: list, manifold: FixedRank, nuclear_scale: bool = False) -> list:
        # \xi = left @ right.T
        left, right = manifold.embedding(point, momentum, ambient=False)
        # print(f"{left.shape=}\t{right.shape=}", end='\t')

        Q_l, R_l = torch.linalg.qr(left)
        Q_r, R_r = torch.linalg.qr(right.T)
        T = R_l @ R_r.T # (2r, 2r)
        U, S, Vt = torch.linalg.svd(T, driver=self.svd_driver)
        
        A_part = Q_l @ U
        B_part = Vt @ Q_r.T
        # print(f"{A_part.shape=}\t{B_part.shape=}", end='\t')

        U_l, _ = point
        _, Vt_r = manifold.to_right(point)

        dot_U = (A_part - U_l @ (U_l.T @ A_part)) @ (B_part @ Vt_r.T)
        dot_V = (U_l.T @ A_part) @ B_part
        # print(f"{dot_U.shape=}\t{dot_V.shape=}", end='\n')

        if nuclear_scale:
            scale = S.sum()  # nuclear norm of momentum

            dot_U.mul_(scale)
            dot_V.mul_(scale)

        return [dot_U, dot_V]

    def apply_weight_decay(self, point: list, vec: list, weight_decay: float) -> list:
        # grad L_wd = grad L + wd * W
        # grad L = A_l B_dot.T + A_dot B_r.T
        # W = A_l B.T + 0 B_r
        # grad L_wd = A_l (B_dot + wd * B).T + A_dot B_r.T
        
        return [
            vec[0], # new dot_A
            vec[1] + weight_decay * point[1], # new dot_B
        ]

    @torch.no_grad()
    def step(self, closure=None):
        for group_idx, group in enumerate(self.param_groups):
            A_idx = group['param_names'].index('lora_A.weight')
            B_idx = group['param_names'].index('lora_B.weight')
            
            A = group['params'][A_idx]  ## is orhogonal
            B = group['params'][B_idx]
            r = A.shape[0] // 2

            lr = group['lr']
            beta = group['momentum']
            nesterov = group['nesterov']
            nuclear_scale = group['nuclear_scale']
            weight_decay = group['weight_decay']
            
            lr = self.adjust_lr_for_muon(lr, m_shape=B.shape[0], n_shape=A.shape[1], r_shape=r, nuclear_scale=nuclear_scale)

            state = self.state[A]
            if len(state) == 0:
                state['step'] = 0
                state['manifold'] = FixedRank(r=r)

            manifold = state['manifold']
            point, grad_vec = self.get_deltas(A, B, manifold=manifold)

            momentum_vec = self.apply_momentum(
                point=point, vec=grad_vec,
                state=state,
                manifold=manifold,
                beta=beta,
                nesterov=nesterov,
            )
            
            dot_A, dot_B = self.apply_muon(
                point=point, momentum=momentum_vec,
                manifold=manifold,
                nuclear_scale=nuclear_scale,
            )

            dot_A, dot_B = self.apply_weight_decay(
                point=point,
                vec=[dot_A, dot_B],
                weight_decay=weight_decay,
            )

            new_A, new_B = manifold.retraction(
                point=point,
                tangent_vec=[-lr * dot_A, point[1] - lr * dot_B]
            )

            A_zero = torch.zeros_like(new_A)
            B_orth = torch.linalg.qr(new_B.T).Q.T

            new_A = torch.cat([new_A, A_zero], dim=1)
            new_B = torch.cat([new_B, B_orth], dim=0)

            group['params'][A_idx].copy_(new_A.T)
            group['params'][B_idx].copy_(new_B.T)
            state['step'] += 1
