"""
RegretNet — Optimal Auctions through Deep Learning (Dütting et al., ICML 2019).

A self-contained PyTorch implementation of the RegretNet architecture for the
revenue-maximizing multi-item auction design problem, configured for the
canonical benchmark of:

    * n = 2 bidders, m = 2 items,
    * additive valuations with each item value drawn i.i.d. from U[0, 1].

This is the paper's "Setting III", whose near-optimal (revenue-maximizing,
incentive-compatible) revenue is approximately 0.878.

The mechanism is encoded as two neural networks (an allocation network and a
payment network) and trained to maximize expected revenue subject to an
(approximate) dominant-strategy incentive compatibility (DSIC) constraint.
DSIC is relaxed into the requirement that the *expected ex-post regret* be
zero, and this constraint is enforced softly with the augmented Lagrangian
method. Individual Rationality (IR) is guaran~teed by construction.

Key design points (see the paper, Sections 2-4):

  Allocation network g_w : R^{n*m} -> [0,1]^{n*m}
      For every item j, a softmax over the n bidders PLUS one "dummy"
      auctioneer slot ensures sum_i z_ij <= 1 (an item is never over-allocated
      and may remain unsold).

  Payment network p_w : R^{n*m} -> R^n_{>=0}
      Outputs a fractional payment factor p~_i in (0, 1) via a sigmoid, and the
      actual payment is  p_i = p~_i * sum_j z_ij * v_ij. Because a bidder is
      charged at most her own value for what she receives, the auction is
      individually rational by construction.

  Regret (the IC constraint)
      For each bidder i, rgt_i = E[ max_{v'_i} u_i(v_i; (v'_i, v_-i))
                                        - u_i(v_i; (v_i, v_-i)) ].
      The inner max over misreports v'_i is solved with gradient ascent.

  Augmented Lagrangian objective
      L = -mean_revenue + sum_i lambda_i * rgt_i + (rho/2) * sum_i rgt_i^2.

Usage:
    python regretnet.py            # fast demo (~4k steps, a few minutes on CPU)
    python regretnet.py --full     # faithful run (~70k steps) -> revenue ~0.878
    python regretnet.py --smoke    # ~50-step sanity check
    python regretnet.py --seed 7   # set the RNG seed

Reference: P. Dütting, Z. Feng, H. Narasimhan, D. C. Parkes, S. S. Ravindranath,
"Optimal Auctions through Deep Learning", ICML 2019.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import sys
import time
import traceback
from dataclasses import dataclass, field

import torch
import torch.nn as nn

# Matplotlib uses a non-interactive backend so the script runs cleanly on a
# headless machine; we still attempt an interactive show() at the very end.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Problem size. The implementation is written for general (n, m); the defaults
# reproduce the 2-bidder, 2-item additive benchmark from the paper.
N_BIDDERS = 2
N_ITEMS = 2
HIDDEN = (100, 100)  # hidden layer widths for both allocation and payment nets
FULL_RUN_LOG_PATH = "full_run.log"


class Tee:
    """Write stream output to several destinations."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


@contextmanager
def tee_output(log_path: str):
    """Mirror stdout/stderr to a log file while preserving console output."""
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(log_path, "w", encoding="utf-8", buffering=1) as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)
        try:
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


@dataclass
class Config:
    """All training hyper-parameters in one place."""

    # --- problem ---
    n: int = N_BIDDERS
    m: int = N_ITEMS
    hidden: tuple[int, ...] = HIDDEN

    # --- outer (mechanism) optimization ---
    batch_size: int = 1024
    total_steps: int = 4000
    outer_lr: float = 1e-3

    # --- inner (misreport) optimization ---
    inner_steps: int = 25       # R: gradient-ascent steps to find the best misreport
    inner_lr: float = 0.1

    # --- augmented Lagrangian ---
    rho_init: float = 1.0       # quadratic-penalty weight
    rho_increment: float = 1.0  # additive increase applied on the rho schedule
    rho_step_every: int = 1000  # increase rho every this many outer steps
    rho_max: float = 10.0       # cap on rho
    lambda_update_every: int = 100  # Q: update Lagrange multipliers every Q steps

    # --- logging / evaluation ---
    log_every: int = 200
    val_batch_size: int = 10000
    eval_restarts: int = 5      # random restarts for the honest eval-regret search
    eval_steps: int = 1000      # gradient-ascent steps per restart at evaluation
    eval_lr: float = 0.1

    # --- bookkeeping ---
    seed: int = 0
    plot_path: str = "training_curves.png"
    history: list = field(default_factory=list)  # filled during training


def demo_config(seed: int = 0) -> Config:
    """Fast configuration: trends are clearly visible within a few minutes."""
    return Config(seed=seed)


def full_config(seed: int = 0) -> Config:
    """Faithful configuration: reproduces revenue ~0.878 / regret ~1e-3."""
    return Config(
        batch_size=2048,
        total_steps=70000,
        rho_step_every=5000,
        log_every=1000,
        eval_restarts=10,
        eval_steps=2000,
        seed=seed,
    )


def smoke_config(seed: int = 0) -> Config:
    """Tiny configuration: only checks that the script executes end-to-end."""
    return Config(
        batch_size=256,
        total_steps=50,
        rho_step_every=20,
        lambda_update_every=10,
        log_every=10,
        val_batch_size=1024,
        eval_restarts=2,
        eval_steps=100,
        seed=seed,
    )


# --------------------------------------------------------------------------- #
# Architecture
# --------------------------------------------------------------------------- #

def _make_mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    """A fully-connected MLP with tanh activations on the hidden layers.

    The output layer is linear; the caller applies the appropriate final
    activation (softmax for allocations, sigmoid for payment factors).
    """
    layers: list[nn.Module] = []
    prev = in_dim
    for width in hidden:
        layers.append(nn.Linear(prev, width))
        layers.append(nn.Tanh())
        prev = width
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class RegretNet(nn.Module):
    """Allocation + payment networks for additive bidders.

    forward(v) maps a batch of valuation profiles to a randomized, feasible,
    individually-rational mechanism outcome.

    Args:
        n: number of bidders.
        m: number of items.
        hidden: hidden layer widths shared by both sub-networks.
    """

    def __init__(self, n: int = N_BIDDERS, m: int = N_ITEMS,
                 hidden: tuple[int, ...] = HIDDEN) -> None:
        super().__init__()
        self.n = n
        self.m = m
        in_dim = n * m

        # Allocation network: one logit per (item, bidder-or-dummy) pair.
        # We reshape the flat output to (B, m, n + 1) and softmax over the last
        # axis so that, for each item, the probabilities over {n bidders + dummy}
        # sum to 1 (=> sum over real bidders <= 1).
        self.alloc_net = _make_mlp(in_dim, hidden, m * (n + 1))

        # Payment network: one fractional factor per bidder, squashed to (0, 1).
        self.pay_net = _make_mlp(in_dim, hidden, n)

    def forward(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the (randomized) allocation and payments.

        Args:
            v: valuation/report profiles, shape (B, n, m).

        Returns:
            z: allocation probabilities, shape (B, n, m), with
               sum_i z[:, i, j] <= 1 for every item j.
            p: payments, shape (B, n), with 0 <= p_i <= sum_j z_ij * v_ij
               (individual rationality).
        """
        B = v.shape[0]
        x = v.reshape(B, self.n * self.m)

        # --- allocation ---
        alloc_logits = self.alloc_net(x).reshape(B, self.m, self.n + 1)
        # Softmax over {bidders + dummy} for each item, then drop the dummy slot.
        alloc_full = torch.softmax(alloc_logits, dim=-1)        # (B, m, n+1)
        z = alloc_full[..., : self.n]                            # (B, m, n)
        # Reorder (B, m, n) -> (B, n, m). This is a transpose, NOT a reshape.
        z = z.permute(0, 2, 1).contiguous()                      # (B, n, m)

        # --- payment ---
        pay_frac = torch.sigmoid(self.pay_net(x))                # (B, n) in (0, 1)
        # Expected value each bidder derives from her allocation under report v.
        allocated_value = (z * v).sum(dim=-1)                    # (B, n)
        p = pay_frac * allocated_value                           # (B, n), IR by design
        return z, p


# --------------------------------------------------------------------------- #
# Utilities, revenue and regret
# --------------------------------------------------------------------------- #

def truthful_outcome(net: RegretNet, v: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Outcome when every bidder reports truthfully.

    Returns:
        u_truth: each bidder's utility, shape (B, n).
        rev: mean total revenue over the batch (scalar).
        p: payments, shape (B, n).
    """
    z, p = net(v)
    u_truth = (v * z).sum(dim=-1) - p          # (B, n)
    rev = p.sum(dim=1).mean()                  # mean over batch of total payment
    return u_truth, rev, p


def misreport_utilities(net: RegretNet, v: torch.Tensor,
                        misreports: torch.Tensor) -> torch.Tensor:
    """Utility each bidder obtains by unilaterally misreporting.

    For every bidder i we build the profile in which bidder i submits
    ``misreports[:, i]`` while all other bidders report their true values, then
    evaluate bidder i's utility on the diagonal slot. All n profiles are
    processed in a single network forward pass.

    The value term uses the bidder's TRUE valuation ``v`` (her taste does not
    change); only the report fed to the mechanism changes.

    Args:
        net: the mechanism.
        v: true valuations, shape (B, n, m).
        misreports: candidate misreports, shape (B, n, m).

    Returns:
        u_mis: shape (B, n), utility of bidder i when she alone misreports.
    """
    B, n, m = v.shape
    device = v.device

    # diag[i, k] = 1 iff the deviator i occupies profile slot k.
    diag = torch.eye(n, device=device).view(1, n, n, 1)          # (1, n, n, 1)
    mis_b = misreports.unsqueeze(2)                              # (B, n, 1, m)
    true_b = v.unsqueeze(1)                                      # (B, 1, n, m)
    # combined[b, i, k] = misreports[b, i] if k == i else v[b, k]
    combined = diag * mis_b + (1.0 - diag) * true_b             # (B, n, n, m)

    z_all, p_all = net(combined.reshape(B * n, n, m))
    z_all = z_all.reshape(B, n, n, m)                            # [b, deviator, slot, item]
    p_all = p_all.reshape(B, n, n)                               # [b, deviator, slot]

    idx = torch.arange(n, device=device)
    z_dev = z_all[:, idx, idx, :]                                # (B, n, m) diagonal slot
    p_dev = p_all[:, idx, idx]                                   # (B, n)
    u_mis = (v * z_dev).sum(dim=-1) - p_dev                      # (B, n)
    return u_mis


def inner_optimize_misreports(net: RegretNet, v: torch.Tensor,
                              steps: int, lr: float) -> torch.Tensor:
    """Find (approximately) optimal misreports by gradient ascent.

    The network is frozen "by exclusion": the inner optimizer is constructed
    with ``[misreports]`` as its only parameter, so ``step()`` can never modify
    the network weights — yet gradients still flow through the network to the
    misreports, which is exactly what we need. We deliberately do NOT wrap the
    network in ``torch.no_grad()`` here (that would sever the gradient path).

    Args:
        net: the (current) mechanism.
        v: true valuations, shape (B, n, m).
        steps: number of gradient-ascent steps (R).
        lr: inner learning rate.

    Returns:
        The optimized misreports, detached, shape (B, n, m).
    """
    # Warm-start at the truthful report (always a feasible candidate).
    misreports = v.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([misreports], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        u_mis = misreport_utilities(net, v, misreports)         # (B, n)
        # Maximize the total misreport utility => minimize its negative.
        loss = -(u_mis.sum(dim=1).mean())
        loss.backward()
        opt.step()
        with torch.no_grad():
            misreports.clamp_(0.0, 1.0)                          # keep within support

    return misreports.detach()


def compute_regret(net: RegretNet, v: torch.Tensor, misreports: torch.Tensor,
                   u_truth: torch.Tensor) -> torch.Tensor:
    """Empirical ex-post regret per bidder (paper eq. 1).

    Per profile and bidder we take the (relu-clamped) utility gain from the best
    found misreport, then average over the batch. The relu guards against a
    finite-step inner optimizer returning a slightly negative "gain"; in exact
    arithmetic the gain is non-negative because truthful reporting is feasible.

    Returns:
        regret: shape (n,), one value per bidder.
    """
    u_mis = misreport_utilities(net, v, misreports)             # (B, n)
    regret = torch.relu(u_mis - u_truth).mean(dim=0)            # (n,)
    return regret


# --------------------------------------------------------------------------- #
# Training (augmented Lagrangian method)
# --------------------------------------------------------------------------- #

def sample_valuations(batch_size: int, cfg: Config, device: torch.device
                      ) -> torch.Tensor:
    """Draw a batch of additive valuation profiles ~ U[0, 1]^{n*m}."""
    return torch.rand(batch_size, cfg.n, cfg.m, device=device)


def train(net: RegretNet, cfg: Config, device: torch.device) -> Config:
    """Train the mechanism with the augmented Lagrangian method.

    The history of (step, revenue, mean_regret) is recorded in ``cfg.history``
    for plotting. Returns the (same) config for convenience.
    """
    opt_net = torch.optim.Adam(net.parameters(), lr=cfg.outer_lr)

    # Lagrange multipliers (one per bidder) and the quadratic-penalty weight.
    lam = torch.zeros(cfg.n, device=device)
    rho = cfg.rho_init

    print(f"\nTraining on {device} | steps={cfg.total_steps} "
          f"batch={cfg.batch_size} rho0={rho} Q={cfg.lambda_update_every}\n"
          + "-" * 72)
    start = time.time()

    for step in range(1, cfg.total_steps + 1):
        v = sample_valuations(cfg.batch_size, cfg, device)

        # (1) Inner loop: best response misreports for the frozen mechanism.
        mis_star = inner_optimize_misreports(net, v, cfg.inner_steps, cfg.inner_lr)

        # (2) Outer loop: one gradient step on the mechanism parameters.
        #     Clear any .grad accumulated on the network during the inner loop.
        opt_net.zero_grad()
        u_truth, rev, _ = truthful_outcome(net, v)
        regret = compute_regret(net, v, mis_star, u_truth)      # (n,)

        loss = -rev + (lam * regret).sum() + 0.5 * rho * (regret ** 2).sum()
        loss.backward()
        opt_net.step()

        # (3) Augmented Lagrangian bookkeeping.
        if step % cfg.lambda_update_every == 0:
            with torch.no_grad():
                lam = lam + rho * regret.detach()
        if step % cfg.rho_step_every == 0:
            rho = min(rho + cfg.rho_increment, cfg.rho_max)

        # (4) Logging.
        mean_regret = regret.mean().item()
        cfg.history.append((step, rev.item(), mean_regret))
        if step % cfg.log_every == 0 or step == 1:
            per_bidder = ", ".join(f"{r:.4f}" for r in regret.tolist())
            print(f"step {step:6d} | rev {rev.item():.4f} | "
                  f"regret(mean) {mean_regret:.5f} | per-bidder [{per_bidder}] | "
                  f"rho {rho:.1f} | lambda [{', '.join(f'{l:.3f}' for l in lam.tolist())}]")

    print("-" * 72)
    print(f"Training finished in {time.time() - start:.1f}s")
    return cfg


# --------------------------------------------------------------------------- #
# Honest evaluation regret (stronger misreport search, net frozen)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def _truthful_utility_only(net: RegretNet, v: torch.Tensor) -> torch.Tensor:
    z, p = net(v)
    return (v * z).sum(dim=-1) - p


def eval_regret(net: RegretNet, v_val: torch.Tensor, cfg: Config) -> torch.Tensor:
    """An honest estimate of incentive-compatibility violation.

    Training-time regret uses a single warm start and few steps, which can
    understate the true regret. Here we run several random restarts with more
    gradient-ascent steps and keep, per profile/bidder, the maximum gain found.

    Returns:
        per-bidder evaluation regret, shape (n,).
    """
    u_truth = _truthful_utility_only(net, v_val)                # (B, n)
    best_gain = torch.zeros_like(u_truth)

    for r in range(cfg.eval_restarts):
        if r == 0:
            mis = v_val.clone()                                 # warm start: truthful
        else:
            mis = torch.rand_like(v_val)                        # random restart
        mis = mis.detach().requires_grad_(True)
        opt = torch.optim.Adam([mis], lr=cfg.eval_lr)

        for _ in range(cfg.eval_steps):
            opt.zero_grad()
            u_mis = misreport_utilities(net, v_val, mis)
            (-(u_mis.sum())).backward()
            opt.step()
            with torch.no_grad():
                mis.clamp_(0.0, 1.0)

        with torch.no_grad():
            gain = misreport_utilities(net, v_val, mis) - u_truth
            best_gain = torch.maximum(best_gain, gain)

    return torch.relu(best_gain).mean(dim=0)                    # (n,)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #

def plot_curves(cfg: Config) -> None:
    """Plot revenue and mean regret over training steps and save to PNG."""
    steps = [h[0] for h in cfg.history]
    revenue = [h[1] for h in cfg.history]
    regret = [h[2] for h in cfg.history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(steps, revenue, color="tab:blue", lw=1.5)
    ax1.axhline(0.878, color="tab:green", ls="--", lw=1.0,
                label="paper ~0.878")
    ax1.set_xlabel("training step")
    ax1.set_ylabel("total auction revenue")
    ax1.set_title("Revenue")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(steps, regret, color="tab:red", lw=1.5)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("mean bidder regret")
    ax2.set_title("Regret")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("RegretNet — 2 bidders, 2 items, additive U[0,1]")
    fig.tight_layout()
    fig.savefig(cfg.plot_path, dpi=130)
    print(f"\nSaved training curves to {cfg.plot_path}")
    # Only attempt an interactive display when a GUI backend is in use; the
    # default Agg backend (chosen above for headless safety) cannot show().
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "ps", "svg", "cairo"):
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="RegretNet (2x2 additive U[0,1]).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true",
                      help="faithful ~70k-step run (reproduces revenue ~0.878).")
    mode.add_argument("--smoke", action="store_true",
                      help="tiny ~50-step sanity check.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed.")
    args = parser.parse_args()

    if args.full:
        cfg = full_config(args.seed)
        mode_name = "FULL"
    elif args.smoke:
        cfg = smoke_config(args.seed)
        mode_name = "SMOKE"
    else:
        cfg = demo_config(args.seed)
        mode_name = "DEMO"

    def run_experiment() -> None:
        torch.manual_seed(cfg.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"RegretNet [{mode_name}] | n={cfg.n} m={cfg.m} hidden={cfg.hidden} "
              f"| device={device} | seed={cfg.seed}")

        net = RegretNet(cfg.n, cfg.m, cfg.hidden).to(device)
        train(net, cfg, device)

        # Honest evaluation on a fixed held-out validation set.
        torch.manual_seed(cfg.seed + 12345)  # distinct draw from training
        v_val = sample_valuations(cfg.val_batch_size, cfg, device)
        _, val_rev, _ = truthful_outcome(net, v_val)
        rgt = eval_regret(net, v_val, cfg)

        print("\n" + "=" * 72)
        print("VALIDATION (held-out set)")
        print(f"  revenue            : {val_rev.item():.4f}   (paper optimal ~0.878)")
        print(f"  eval regret (mean) : {rgt.mean().item():.5f}")
        print(f"  eval regret/bidder : [{', '.join(f'{r:.5f}' for r in rgt.tolist())}]")
        print("=" * 72)

        plot_curves(cfg)

    if args.full:
        with tee_output(FULL_RUN_LOG_PATH):
            print(f"Writing full run log to {FULL_RUN_LOG_PATH}")
            try:
                run_experiment()
            except Exception:
                traceback.print_exc()
                raise SystemExit(1)
    else:
        run_experiment()


if __name__ == "__main__":
    main()
