"""Inference shared by the IRT models: MAP + Laplace (default) and SVI.

A model declares its latents (name, size, prior) and a log-likelihood over
them. Both inference methods run on that one definition, so they fit the same
posterior:

    hierarchical latent:  z_i | mu, u ~ Normal(mu, 1 / u),
                          mu ~ Normal(0, 1e6),  u ~ Gamma(1, 1)
    plain latent:         z_i ~ Normal(0, 1)

MAP maximises the log posterior jointly over the latents and (mu, u). Laplace
then reads each latent's uncertainty off the curvature at the optimum: the
Hessian is exactly diagonal across abilities and block diagonal across items
(one K x K block per item over its K parameters), with (mu, u) held at their
MAP values. SVI fits a mean-field Normal posterior by stochastic gradients.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.distributions as D
from torch import nn

from drive_irt._data import Matrix

log = logging.getLogger("drive_irt")

Model = Literal["1pl", "2pl"]
Inference = Literal["map", "svi"]
Latents = dict[str, torch.Tensor]  # name -> [P, size]

# Elementwise gradient clip applied every step.
_GRAD_CLIP = 10.0
# Fraction of lr left at the last epoch when lr_decay is None.
_FINAL_LR_FRACTION = 0.01
# Smallest curvature kept when inverting a Laplace block.
_MIN_CURVATURE = 1e-3
_DEFAULT_EPOCHS = {"map": 1000, "svi": 4000}


@dataclass(frozen=True)
class Latent:
    """One latent vector of a model.

    Attributes:
        name: Key in the latent dict passed to the log-likelihood.
        on: "subjects" or "items", the axis it indexes.
        hierarchical: Normal-Gamma hierarchical prior; else Normal(0, 1).
        svi_scale: Initial posterior std of the SVI guide.
    """

    name: str
    on: Literal["subjects", "items"]
    hierarchical: bool = False
    svi_scale: float = 0.1


# --- priors -------------------------------------------------------------------


def _hier_log_prior(z: torch.Tensor, mu: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """log p(z, mu, u) per particle; z [P, size], mu and u [P]."""
    zero, one = torch.zeros_like(mu), torch.ones_like(mu)
    return (
        D.Normal(zero, zero + 1e6).log_prob(mu)
        + D.Gamma(one, one).log_prob(u)
        + D.Normal(mu[:, None], (1.0 / u)[:, None]).log_prob(z).sum(-1)
    )


def _normal_log_prior(z: torch.Tensor) -> torch.Tensor:
    return D.Normal(torch.zeros_like(z), 1.0).log_prob(z).sum(-1)


# --- SVI ----------------------------------------------------------------------


class _SVIGuide(nn.Module):
    """Mean-field Normal q(z); hierarchical latents add q(mu) Normal, q(u) Gamma."""

    def __init__(self, latents: list[Latent], sizes: dict[str, int], device):
        super().__init__()
        self.latents = latents
        self.loc = nn.ParameterDict()
        self.log_scale = nn.ParameterDict()
        self.hyper = nn.ParameterDict()
        for lat in latents:
            n = sizes[lat.on]
            scale = 1.0 if lat.hierarchical else lat.svi_scale
            self.loc[lat.name] = nn.Parameter(torch.zeros(n, device=device))
            self.log_scale[lat.name] = nn.Parameter(
                torch.full((n,), math.log(scale), device=device)
            )
            if lat.hierarchical:
                for k, v in (("mu", 0.0), ("log_scale_mu", math.log(1e2))):
                    self.hyper[f"{lat.name}_{k}"] = nn.Parameter(
                        torch.tensor(v, device=device)
                    )
                for k in ("log_conc", "log_rate"):
                    self.hyper[f"{lat.name}_{k}"] = nn.Parameter(
                        torch.zeros((), device=device)
                    )

    def sample(self, n: int) -> tuple[Latents, torch.Tensor]:
        """n draws of every latent, and log p - log q per draw [n]."""
        z, reg = {}, 0.0
        for lat in self.latents:
            q = D.Normal(self.loc[lat.name], self.log_scale[lat.name].exp())
            z[lat.name] = q.rsample((n,))
            log_q = q.log_prob(z[lat.name]).sum(-1)
            if lat.hierarchical:
                h = lambda k, name=lat.name: self.hyper[f"{name}_{k}"]  # noqa: E731
                q_mu = D.Normal(h("mu"), h("log_scale_mu").exp())
                q_u = D.Gamma(h("log_conc").exp(), h("log_rate").exp())
                mu, u = q_mu.rsample((n,)), q_u.rsample((n,))
                log_q = log_q + q_mu.log_prob(mu) + q_u.log_prob(u)
                log_p = _hier_log_prior(z[lat.name], mu, u)
            else:
                log_p = _normal_log_prior(z[lat.name])
            reg = reg + log_p - log_q
        return z, reg

    def readout(self) -> dict[str, torch.Tensor]:
        out = {}
        for lat in self.latents:
            out[lat.name] = self.loc[lat.name]
            out[f"{lat.name}_std"] = self.log_scale[lat.name].exp()
        return out


# --- MAP ----------------------------------------------------------------------


class _MAPPoint(nn.Module):
    """Point values of every latent plus (mu, log u) of the hierarchical ones."""

    def __init__(self, latents: list[Latent], sizes: dict[str, int], device):
        super().__init__()
        self.latents = latents
        self.loc = nn.ParameterDict(
            {
                lat.name: nn.Parameter(torch.zeros(sizes[lat.on], device=device))
                for lat in latents
            }
        )
        self.hyper = nn.ParameterDict()
        for lat in latents:
            if lat.hierarchical:
                for k in ("mu", "log_u"):
                    self.hyper[f"{lat.name}_{k}"] = nn.Parameter(
                        torch.zeros((), device=device)
                    )

    def latent_dict(self) -> Latents:
        return {k: v.unsqueeze(0) for k, v in self.loc.items()}

    def log_prior(self, z: Latents) -> torch.Tensor:
        total = 0.0
        for lat in self.latents:
            if lat.hierarchical:
                mu = self.hyper[f"{lat.name}_mu"].reshape(1)
                u = self.hyper[f"{lat.name}_log_u"].exp().reshape(1)
                total = total + _hier_log_prior(z[lat.name], mu, u)
            else:
                total = total + _normal_log_prior(z[lat.name])
        return total

    def readout(self) -> dict[str, torch.Tensor]:
        return {**dict(self.loc), **{f"_{k}": v for k, v in self.hyper.items()}}


# --- posterior summary ----------------------------------------------------------


@dataclass
class Posterior:
    """Gaussian posterior approximation handed to a model's result builder.

    Attributes:
        mean: Latent name -> posterior mean (MAP point or SVI mean).
        theta_std: Posterior std of the abilities.
        item_names: Item latents, in the order of item_cov's last two axes.
        item_cov: [N, K, K] per-item covariance of the item latents.
        loss: Negative log-likelihood of the data at mean.
    """

    mean: dict[str, np.ndarray]
    theta_std: np.ndarray
    item_names: list[str]
    item_cov: np.ndarray
    loss: float

    def item_draws(self, n: int, seed: int) -> dict[str, np.ndarray]:
        """Row 0 = mean, rows 1..n = Gaussian draws; each value [n + 1, N]."""
        rng = np.random.default_rng(seed)
        mean = np.stack([self.mean[k] for k in self.item_names], -1).astype(np.float64)
        K = len(self.item_names)
        chol = np.linalg.cholesky(self.item_cov + 1e-12 * np.eye(K))
        eps = rng.standard_normal((n, mean.shape[0], K))
        draws = np.concatenate(
            [mean[None], mean[None] + np.einsum("nij,snj->sni", chol, eps)]
        )
        return {k: draws[..., i] for i, k in enumerate(self.item_names)}


# --- model base -----------------------------------------------------------------


class IRTModel(ABC):
    """Shared configuration and fit pipeline of the IRT models."""

    def __init__(
        self,
        model: Model,
        *,
        inference: Inference = "svi",
        epochs: int | None = None,
        lr: float = 0.1,
        lr_decay: float | None = None,
        num_particles: int = 64,
        tail_average: float | None = 0.1,
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        """Configure the model and its inference.

        The defaults converge: on the NavHard and PAI boards, two seeds rank
        subjects within 3 places of each other.

        Args:
            model: "1pl" holds every item's discrimination at 1; "2pl" learns one
                discrimination per item.
            inference: "svi" (mean-field variational posterior) or "map"
                (posterior mode with Laplace stds). MAP is deterministic and 5-40x
                faster, and matches SVI for 1pl; for 2pl it ranks differently
                and its stds are too small, so use it only for 1pl.
            epochs: Optimizer steps; None means 1000 for MAP and 4000 for SVI.
            lr: Initial Adam learning rate.
            lr_decay: Per-step learning-rate decay. None decays so the last step
                runs at 1% of lr; a faster decay stops learning early.
            num_particles: SVI only: Monte Carlo draws per ELBO estimate.
            tail_average: Average the parameters over this final fraction of the
                steps; None keeps the lowest-loss step instead.
            seed: Seed for this fit's random draws (SVI samples, std draws). The
                global torch RNG state is restored afterwards.
            device: Torch device, e.g. "cpu" or "cuda"; "auto" picks CUDA when
                available.
        """
        if model not in ("1pl", "2pl"):
            raise ValueError(f'model must be "1pl" or "2pl", got {model!r}')
        if inference not in ("map", "svi"):
            raise ValueError(f'inference must be "map" or "svi", got {inference!r}')
        if epochs is not None and epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if num_particles < 1:
            raise ValueError(f"num_particles must be >= 1, got {num_particles}")
        if lr_decay is not None and not 0.0 < lr_decay <= 1.0:
            raise ValueError(f"lr_decay must be in (0, 1] or None, got {lr_decay}")
        if tail_average is not None and not 0.0 < tail_average <= 1.0:
            raise ValueError(
                f"tail_average must be in (0, 1] or None, got {tail_average}"
            )
        self.model = model
        self.inference = inference
        self.epochs = epochs
        self.lr = lr
        self.lr_decay = lr_decay
        self.num_particles = num_particles
        self.tail_average = tail_average
        self.seed = seed
        self.device = device

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({args})"

    # Model hooks -----------------------------------------------------------------

    @abstractmethod
    def _latents(self) -> list[Latent]:
        """The model's latents; the first is the ability "theta"."""

    @abstractmethod
    def _log_lik_fn(
        self, m: Matrix, device: torch.device
    ) -> Callable[[Latents], torch.Tensor]:
        """Log-likelihood per particle [P] of latents of shape [P, size]."""

    # Pipeline --------------------------------------------------------------------

    @property
    def _label(self) -> str:
        return f"{type(self).__name__}({self.model}, {self.inference})"

    def _posterior(self, m: Matrix) -> Posterior:
        device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if self.device == "auto"
            else self.device
        )
        latents = self._latents()
        sizes = {"subjects": len(m.subject_ids), "items": len(m.item_ids)}
        log_lik = self._log_lik_fn(m, device)
        fork_devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(self.seed)
            if self.inference == "map":
                module = _MAPPoint(latents, sizes, device)

                def objective() -> torch.Tensor:
                    z = module.latent_dict()
                    return -(log_lik(z) + module.log_prior(z)).sum()

            else:
                module = _SVIGuide(latents, sizes, device)

                def objective() -> torch.Tensor:
                    z, reg = module.sample(self.num_particles)
                    return -(log_lik(z) + reg).mean()

            final = self._optimize(module, objective, device)

        items = [lat.name for lat in latents if lat.on == "items"]
        mean = {lat.name: final[lat.name] for lat in latents}
        with torch.no_grad():
            loss = -float(log_lik({k: v.unsqueeze(0) for k, v in mean.items()}))
        if self.inference == "map":
            # Laplace curvature at the final (tail-averaged) point.
            with torch.no_grad():
                for k, p in module.loc.items():
                    p.copy_(final[k])
                for k, p in module.hyper.items():
                    p.copy_(final[f"_{k}"])
            theta_std, item_cov = _laplace(module, log_lik, items)
        else:
            theta_std = final["theta_std"].cpu().numpy()
            stds = torch.stack([final[f"{k}_std"] for k in items], -1).cpu().numpy()
            item_cov = np.einsum("nk,kj->nkj", stds**2, np.eye(len(items)))
        return Posterior(
            mean={k: v.detach().cpu().numpy() for k, v in mean.items()},
            theta_std=np.asarray(theta_std, dtype=np.float64),
            item_names=items,
            item_cov=np.asarray(item_cov, dtype=np.float64),
            loss=loss,
        )

    def _optimize(
        self, module: nn.Module, objective: Callable[[], torch.Tensor], device
    ) -> dict[str, torch.Tensor]:
        """Adam with whole-run lr decay; returns tail-averaged (or best) readout."""
        epochs = self.epochs or _DEFAULT_EPOCHS[self.inference]
        gamma = (
            self.lr_decay
            if self.lr_decay is not None
            else _FINAL_LR_FRACTION ** (1.0 / max(epochs - 1, 1))
        )
        params = list(module.parameters())
        tail_start = (
            epochs - math.ceil(epochs * self.tail_average)
            if self.tail_average is not None
            else None
        )
        # On CUDA a step is launch-bound, not compute-bound: replaying the whole
        # step as one CUDA graph halves its time again over torch.compile alone.
        # Lowest-loss mode needs a snapshot before each step, so it stays eager.
        graph = (
            _GraphStep(objective, params, self.lr, gamma, device)
            if device.type == "cuda" and tail_start is not None
            else None
        )
        if graph is None:
            optim = torch.optim.Adam(params, lr=self.lr, fused=device.type == "cuda")
            sched = torch.optim.lr_scheduler.ExponentialLR(optim, gamma=gamma)
            step_loss = torch.compile(objective) if device.type == "cuda" else objective
        best_loss, kept, tail_n = math.inf, {}, 0
        log_every = max(epochs // 10, 1)
        # Reading the loss on the host syncs the GPU, so divergence is tracked
        # on the device and read only at log points (every step in lowest-loss
        # mode, which needs the value anyway).
        finite = torch.ones((), dtype=torch.bool, device=device)
        for epoch in range(epochs):
            if graph is not None:
                loss = graph()
            else:
                optim.zero_grad(set_to_none=True)
                loss = step_loss()
            finite &= torch.isfinite(loss.detach())
            logged = epoch == 0 or (epoch + 1) % log_every == 0
            if tail_start is None or logged or epoch == epochs - 1:
                loss_val = float(loss.detach())
                if not bool(finite):
                    raise RuntimeError(
                        f"{self._label}: non-finite loss by epoch {epoch + 1}; "
                        "the fit diverged (try a lower lr)"
                    )
                if logged:
                    log.info(
                        f"{self._label} epoch {epoch + 1}/{epochs} loss {loss_val:.4f}"
                    )
                if tail_start is None and loss_val < best_loss:
                    # Snapshot before the step: these params produced loss_val.
                    best_loss = loss_val
                    kept = _snapshot(module)
            if graph is None:
                loss.backward()
                torch.nn.utils.clip_grad_value_(params, _GRAD_CLIP)
                optim.step()
                sched.step()
            if tail_start is not None and epoch >= tail_start:
                for k, v in _snapshot(module).items():
                    kept[k] = kept[k] + v if k in kept else v
                tail_n += 1
        if tail_start is not None:
            # Divide on the CPU: CUDA's reciprocal-multiply can differ in the last bit.
            kept = {k: (v.cpu() / tail_n).to(device) for k, v in kept.items()}
        return kept


class _GraphStep:
    """One training step (loss, backward, clip, Adam) replayed as a CUDA graph.

    The first calls run normally on a side stream (CUDA graphs need warmed-up
    allocations); the next one captures the step, and every call after that
    replays it. The learning rate lives in a device tensor decayed outside the
    graph, so the schedule matches ExponentialLR. Each call is one real step.
    """

    _WARMUP = 3

    def __init__(self, objective, params, lr: float, gamma: float, device) -> None:
        self.params = params
        self.gamma = gamma
        self.lr = torch.tensor(lr, device=device)
        self.optim = torch.optim.Adam(params, lr=self.lr, capturable=True)
        self.objective = torch.compile(objective)
        self.loss = torch.zeros((), device=device)
        self.stream = torch.cuda.Stream(device)
        # None = not captured yet, False = capture failed.
        self.graph: torch.cuda.CUDAGraph | None | bool = None
        self.calls = 0

    def _body(self) -> None:
        self.optim.zero_grad(set_to_none=False)
        loss = self.objective()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.params, _GRAD_CLIP)
        self.optim.step()
        self.loss.copy_(loss.detach())

    def __call__(self) -> torch.Tensor:
        if self.calls < self._WARMUP:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                self._body()
            torch.cuda.current_stream().wait_stream(self.stream)
        elif self.graph is False:
            self._body()  # capture failed earlier: plain steps
        else:
            if self.graph is None:
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self._body()
                    self.graph = graph
                except RuntimeError as e:
                    # e.g. a graph break leaves an uncapturable op; the capture
                    # ran nothing, so take this step without a graph.
                    log.debug(f"CUDA graph capture failed, stepping without: {e}")
                    self.graph = False
                    self._body()
                    self.lr.mul_(self.gamma)
                    self.calls += 1
                    return self.loss
            self.graph.replay()
        self.lr.mul_(self.gamma)
        self.calls += 1
        return self.loss


def _snapshot(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.readout().items()}


def _laplace(
    point: _MAPPoint,
    log_lik: Callable[[Latents], torch.Tensor],
    items: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Laplace stds of the abilities and [N, K, K] covariance per item.

    Cells couple one ability with one item's parameters, so the Hessian of the
    negative log posterior is diagonal across abilities and, apart from the
    shared (mu, u) held fixed here, block diagonal across items. Summing a
    gradient over items and differentiating again therefore yields exactly
    the per-item diagonal entries of each block.
    """
    z = point.latent_dict()
    loss = -(log_lik(z) + point.log_prior(z)).sum()
    names = ["theta", *items]
    grads = dict(
        zip(
            names,
            torch.autograd.grad(loss, [point.loc[k] for k in names], create_graph=True),
        )
    )
    theta_h = torch.autograd.grad(
        grads["theta"].sum(), point.loc["theta"], retain_graph=True
    )[0]
    K, N = len(items), point.loc[items[0]].shape[0]
    block = torch.zeros(N, K, K, dtype=torch.float64, device=theta_h.device)
    for i, a in enumerate(items):
        for j, b in enumerate(items[i:], start=i):
            h = torch.autograd.grad(
                grads[a].sum(), point.loc[b], retain_graph=True, allow_unused=True
            )[0]
            if h is not None:
                block[:, i, j] = block[:, j, i] = h.double()
    eigval, eigvec = torch.linalg.eigh(block)
    cov = (
        eigvec
        @ torch.diag_embed(1.0 / eigval.clamp(min=_MIN_CURVATURE))
        @ eigvec.transpose(-1, -2)
    )
    theta_std = (1.0 / theta_h.double().clamp(min=_MIN_CURVATURE)).sqrt()
    return theta_std.detach().cpu().numpy(), cov.detach().cpu().numpy()


def subjects_frame(ids: list[str], loc: np.ndarray, scale: np.ndarray) -> pd.DataFrame:
    """Subject table sorted best-first."""
    df = pd.DataFrame(
        {"score": loc.astype(np.float32), "score_std": scale.astype(np.float32)},
        index=pd.Index(ids, name="subject_id"),
    )
    return df.sort_values("score", ascending=False, kind="stable")
