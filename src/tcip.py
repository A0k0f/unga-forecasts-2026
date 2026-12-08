"""TCIP: Text-Conditioned Ordinal Ideal-Point model with Bayesian few-shot updating.

Model (country c, roll call r, vote y in {0=no, 1=abstain, 2=yes}):
    eta_cr = a_c + [1, u_c] . z_r,        z_r = W^T x_r + e_r   (z_r = [b_r, v_r])
    P(y <= k) = sigmoid(theta_k - eta_cr),  theta_0 < theta_1
    priors: u_c ~ N(0, 1/lam_u), a_c ~ N(0, 1/lam_a), W ~ N(0, 1/lam_w), e_r ~ N(0, 1/lam_e)

Training = joint MAP with L-BFGS (analytic gradients). For a *new* roll call, the text gives
the prior mean mu = W^T x; votes observed from a panel S update z by Laplace/Newton MAP.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit

EPS = 1e-9


def ordinal_probs(eta, th0, th1):
    F0 = expit(th0 - eta)
    F1 = expit(th1 - eta)
    P = np.stack([F0, np.clip(F1 - F0, EPS, 1), 1 - F1], axis=-1)
    P = np.clip(P, EPS, 1)
    return P / P.sum(-1, keepdims=True)


def _dlogp_deta(y, F0, F1):
    """d log P(y) / d eta = F_k + F_{k-1} - 1 (F_2 = 1, F_{-1} = 0)."""
    Fk = np.where(y == 0, F0, np.where(y == 1, F1, 1.0))
    Fkm1 = np.where(y == 0, 0.0, np.where(y == 1, F0, F1))
    return Fk + Fkm1 - 1.0


def _d2nll_deta2(y, F0, F1):
    Fk = np.where(y == 0, F0, np.where(y == 1, F1, 1.0))
    Fkm1 = np.where(y == 0, 0.0, np.where(y == 1, F0, F1))
    return Fk * (1 - Fk) + Fkm1 * (1 - Fkm1)


def expected_fisher(eta, th0, th1):
    """E_y[-d^2 log P / d eta^2] under the model's own predictive distribution."""
    F0 = expit(th0 - eta)
    F1 = expit(th1 - eta)
    P = ordinal_probs(eta, th0, th1)
    h0 = F0 * (1 - F0)
    h1 = F0 * (1 - F0) + F1 * (1 - F1)
    h2 = F1 * (1 - F1)
    return P[..., 0] * h0 + P[..., 1] * h1 + P[..., 2] * h2


class TCIP:
    def __init__(self, d=6, lam_u=1.0, lam_a=0.1, lam_w=1.0, lam_e=1.0, maxiter=600, seed=0,
                 use_text=True, verbose=False):
        self.d, self.lam_u, self.lam_a, self.lam_w, self.lam_e = d, lam_u, lam_a, lam_w, lam_e
        self.maxiter, self.seed, self.use_text, self.verbose = maxiter, seed, use_text, verbose

    # ------------------------------------------------------------------ training
    def fit(self, ci, ri, y, X, n_countries):
        """ci, ri: int arrays of country / roll-call indices; X: (R x F) sparse features."""
        rng = np.random.default_rng(self.seed)
        C, R, F, d = n_countries, X.shape[0], X.shape[1], self.d
        D = d + 1
        N = len(y)
        Ac = sp.csr_matrix((np.ones(N), (np.arange(N), ci)), shape=(N, C))
        Ar = sp.csr_matrix((np.ones(N), (np.arange(N), ri)), shape=(N, R))
        AcT, ArT = Ac.T.tocsr(), Ar.T.tocsr()
        X = X.tocsr()
        XT = X.T.tocsr()
        lam_w = self.lam_w if self.use_text else 1e8
        n_obs_r = np.bincount(ri, minlength=R)

        sizes = [C, C * d, F * D, R * D, 2]

        def unpack(p):
            o = 0
            out = []
            for s in sizes:
                out.append(p[o:o + s]); o += s
            a, U, W, E, th = out
            return a, U.reshape(C, d), W.reshape(F, D), E.reshape(R, D), th

        def f(p):
            a, U, W, E, th = unpack(p)
            th0, th1 = th[0], th[0] + np.exp(th[1])
            Z = X @ W + E                                # R x D
            eta = a[ci] + Z[ri, 0] + np.einsum("nd,nd->n", U[ci], Z[ri, 1:])
            F0 = expit(th0 - eta); F1 = expit(th1 - eta)
            P = np.where(y == 0, F0, np.where(y == 1, F1 - F0, 1 - F1))
            nll = -np.log(np.clip(P, EPS, None)).sum()
            g = -_dlogp_deta(y, F0, F1)                 # dNLL/deta
            # theta grads
            Pc = np.clip(P, EPS, None)
            g0 = np.where(y == 0, -(1 - F0), np.where(y == 1, F0 * (1 - F0) / Pc, 0.0))
            g1 = np.where(y == 1, -F1 * (1 - F1) / Pc, np.where(y == 2, F1, 0.0))
            G0, G1 = g0.sum(), g1.sum()
            dth = np.array([G0 + G1, G1 * np.exp(th[1])])
            ga = AcT @ g
            gU = AcT @ (g[:, None] * Z[ri, 1:])
            Uplus = np.hstack([np.ones((N, 1)), U[ci]])
            gZ = ArT @ (g[:, None] * Uplus)
            gW = XT @ gZ
            gE = gZ
            reg = 0.5 * (self.lam_a * (a ** 2).sum() + self.lam_u * (U ** 2).sum()
                         + lam_w * (W ** 2).sum() + self.lam_e * (E ** 2).sum())
            ga = ga + self.lam_a * a
            gU = gU + self.lam_u * U
            gW = gW + lam_w * W
            gE = gE + self.lam_e * E
            grad = np.concatenate([ga, gU.ravel(), np.asarray(gW).ravel(), np.asarray(gE).ravel(), dth])
            return nll + reg, grad

        p0 = np.concatenate([np.zeros(C), 0.1 * rng.standard_normal(C * d), np.zeros(F * D),
                             0.1 * rng.standard_normal(R * D), np.array([-2.5, np.log(1.0)])])
        res = minimize(f, p0, jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter, "maxcor": 20})
        if self.verbose:
            print("TCIP fit:", res.message, "nll+reg=%.1f" % res.fun, "iters", res.nit)
        a, U, W, E, th = unpack(res.x)
        self.a, self.U, self.W, self.E = a, U, W, E
        self.th0, self.th1 = th[0], th[0] + np.exp(th[1])
        # Prior covariance of residual e_r, estimated from well-observed roll calls
        well = n_obs_r >= 50
        Ew = E[well]
        self.Sigma_e = np.cov(Ew.T) + 1e-3 * np.eye(D)
        self.Z_train = X @ W + E
        self.n_countries = C
        return self

    # ------------------------------------------------------------------ prediction
    def prior_mean(self, X):
        return np.asarray(X @ self.W)

    def eta(self, Z, cidx=None):
        U = self.U if cidx is None else self.U[cidx]
        a = self.a if cidx is None else self.a[cidx]
        return a[None, :] + Z[:, [0]] + Z[:, 1:] @ U.T          # R x C

    def predict_proba(self, X, Z=None):
        if Z is None:
            Z = self.prior_mean(X)
        return ordinal_probs(self.eta(Z), self.th0, self.th1)  # R x C x 3

    # ------------------------------------------------------------------ Bayesian few-shot
    def posterior(self, mu, Lam, obs_c, obs_y, iters=25):
        """MAP + Laplace for one roll call: z ~ N(mu, Lam^-1), observed (country, vote) pairs."""
        z = mu.copy()
        if len(obs_c) == 0:
            return z, Lam.copy()
        Ut = np.hstack([np.ones((len(obs_c), 1)), self.U[obs_c]])   # k x D
        a = self.a[obs_c]
        for _ in range(iters):
            eta = a + Ut @ z
            F0 = expit(self.th0 - eta); F1 = expit(self.th1 - eta)
            g = -_dlogp_deta(obs_y, F0, F1)
            h = _d2nll_deta2(obs_y, F0, F1)
            grad = Ut.T @ g + Lam @ (z - mu)
            H = (Ut * h[:, None]).T @ Ut + Lam
            step = np.linalg.solve(H, grad)
            obj = self._post_obj(z, mu, Lam, a, Ut, obs_y)
            t = 1.0
            while t > 1e-4 and self._post_obj(z - t * step, mu, Lam, a, Ut, obs_y) > obj - 1e-4 * t * (grad @ step):
                t *= 0.5
            z = z - t * step
            if np.abs(t * step).max() < 1e-6:
                break
        eta = a + Ut @ z
        F0 = expit(self.th0 - eta); F1 = expit(self.th1 - eta)
        H = (Ut * _d2nll_deta2(obs_y, F0, F1)[:, None]).T @ Ut + Lam
        return z, H

    def _post_obj(self, z, mu, Lam, a, Ut, obs_y):
        eta = a + Ut @ z
        P = ordinal_probs(eta, self.th0, self.th1)
        return -np.log(P[np.arange(len(obs_y)), obs_y]).sum() + 0.5 * (z - mu) @ Lam @ (z - mu)

    def moderated(self, z, H):
        """Posterior predictive with the probit (MacKay) approximation:
        E[sigmoid(theta - eta)] ~= sigmoid((theta - m) / sqrt(1 + pi s^2 / 8)), eta ~ N(m, s^2)."""
        Ut = np.hstack([np.ones((self.U.shape[0], 1)), self.U])
        m = self.a + Ut @ z
        s2 = np.einsum("cd,de,ce->c", Ut, np.linalg.inv(H), Ut)
        kappa = 1.0 / np.sqrt(1.0 + np.pi * s2 / 8.0)
        F0 = expit((self.th0 - m) * kappa); F1 = expit((self.th1 - m) * kappa)
        P = np.stack([F0, np.clip(F1 - F0, EPS, 1), 1 - F1], -1)
        P = np.clip(P, EPS, 1)
        return P / P.sum(-1, keepdims=True)

    def predictive(self, z, H, n_samples=-1, rng=None):
        """n_samples=-1: moderated (default); 0: plug-in MAP; >0: Monte Carlo."""
        if n_samples < 0:
            return self.moderated(z, H)
        """Plug-in (n_samples=0) or Monte-Carlo posterior predictive over all countries."""
        if n_samples <= 0:
            return ordinal_probs(self.eta(z[None, :])[0], self.th0, self.th1)
        rng = rng or np.random.default_rng(0)
        cov = np.linalg.inv(H)
        Zs = rng.multivariate_normal(z, cov, size=n_samples)
        return ordinal_probs(self.eta(Zs), self.th0, self.th1).mean(0)


# ====================================================================== memory-augmented prior
class MixturePosterior:
    """Memory-augmented prior for a new roll call r.

    p(z_r) = pi_0 N(W^T x_r, s0*Sigma_e) + sum_j pi_j N(z_j, s1*Sigma_e),
    where j ranges over the K text-nearest past roll calls (z_j = their fitted latent positions)
    and pi_j ~ sim(r, j)^p. Observing panel votes updates each component by Laplace/Newton and
    re-weights components by their (Laplace) marginal likelihood, i.e. the model *infers which
    past resolution the new one behaves like*.
    """

    def __init__(self, model: TCIP, K=10, p=2.0, w_text=0.05, s0=1.0, s1=0.3):
        self.m, self.K, self.p, self.w_text, self.s0, self.s1 = model, K, p, w_text, s0, s1
        D = model.Sigma_e.shape[0]
        self.Lam0 = np.linalg.inv(s0 * model.Sigma_e)
        self.Lam1 = np.linalg.inv(s1 * model.Sigma_e)
        self.logdet0 = np.linalg.slogdet(self.Lam0)[1]
        self.logdet1 = np.linalg.slogdet(self.Lam1)[1]

    def components(self, sim_row, mu_text):
        nn = np.argsort(-sim_row)[: self.K]
        w = np.clip(sim_row[nn], 0, None) ** self.p + 1e-8
        w = w / w.sum() * (1 - self.w_text)
        mus = np.vstack([mu_text[None, :], self.m.Z_train[nn]])
        pis = np.concatenate([[self.w_text], w])
        lams = [self.Lam0] + [self.Lam1] * len(nn)
        logdets = [self.logdet0] + [self.logdet1] * len(nn)
        return mus, pis, lams, logdets

    def _loglik(self, z, obs_c, obs_y):
        eta = self.m.a[obs_c] + z[0] + self.m.U[obs_c] @ z[1:]
        P = ordinal_probs(eta, self.m.th0, self.m.th1)
        return np.log(P[np.arange(len(obs_y)), obs_y]).sum()

    def update(self, comps, obs_c, obs_y):
        mus, pis, lams, logdets = comps
        zs, Hs, logw = [], [], []
        for mu, pi, Lam, ld in zip(mus, pis, lams, logdets):
            z, H = self.m.posterior(mu, Lam, obs_c, obs_y)
            if len(obs_c):
                lml = (self._loglik(z, obs_c, obs_y) - 0.5 * (z - mu) @ Lam @ (z - mu)
                       + 0.5 * ld - 0.5 * np.linalg.slogdet(H)[1])
            else:
                lml = 0.0
            zs.append(z); Hs.append(H); logw.append(np.log(pi) + lml)
        logw = np.array(logw)
        w = np.exp(logw - logw.max()); w /= w.sum()
        return np.array(zs), Hs, w

    def predictive(self, zs, w, Hs=None):
        """Mixture posterior predictive; with Hs, each component is moderated by its uncertainty."""
        if Hs is None:
            P = ordinal_probs(self.m.eta(zs), self.m.th0, self.m.th1)   # J x C x 3
        else:
            keep = np.where(w > 1e-4)[0]
            P = np.stack([self.m.moderated(zs[j], Hs[j]) for j in keep])
            ww = w[keep] / w[keep].sum()
            return np.einsum("j,jck->ck", ww, P)
        return np.einsum("j,jck->ck", w, P)

    def moment_precision(self, zs, Hs, w):
        """Precision of the moment-matched Gaussian (used by adaptive bellwether selection)."""
        mean = (w[:, None] * zs).sum(0)
        cov = sum(wi * (np.linalg.inv(H) + np.outer(z - mean, z - mean)) for wi, z, H in zip(w, zs, Hs))
        return mean, np.linalg.inv(cov + 1e-6 * np.eye(len(mean)))
