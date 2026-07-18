# Game-Theory-Optimal-Auctions-through-Deep-Learning

# Command for launching the auction: 
# py -3.10 regretnet.py --full 
# Or
# python regretnet.py --full //for CUDA instead if CPU.

Optimal Auctions through Deep Learning, Gane Theory Academic Project Dr Raz Lin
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