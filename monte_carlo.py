"""
CyberQuant - Monte Carlo cyber-risk quantification.

Converts vulnerability inputs (CVE / CVSS) into a distribution of annual
financial loss, then reports:
  * Expected Annual Loss (EAL)  - mean of the simulated annual loss
  * VaR95                       - 95th percentile annual loss
  * VaR99 and loss-exceedance probabilities

Model (per vulnerability)
-------------------------
Loss Event Frequency (LEF): the CVSS base score is mapped to an annual
probability of a successful loss event, scaled by asset exposure.
Loss Magnitude (LM): modelled as a lognormal distribution whose median
scales with the asset value at risk and the CVSS impact.
Annual loss per simulated year = sum over vulnerabilities of
Bernoulli(LEF) x Lognormal(LM), sampled with NumPy.

The bundled sample portfolio is SYNTHETIC / DEMO data for illustration.
Replace it with your own CVE list, CVSS scores and asset values.

Run:  python monte_carlo.py [--iterations 100000] [--seed 42]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

LAKH = 100_000  # 1 lakh = 100,000 rupees


@dataclass
class Vulnerability:
    cve_id: str
    cvss: float          # CVSS base score, 0.0 - 10.0
    asset_value: float   # value at risk for the affected asset (INR)
    exposure: float = 1.0  # 0.0 (isolated) .. 1.0 (internet-facing)


# --- Synthetic demo portfolio (illustrative only, not real CVEs) ----------
DEMO_PORTFOLIO = [
    Vulnerability("CVE-DEMO-0001", cvss=9.8, asset_value=180 * LAKH, exposure=1.0),
    Vulnerability("CVE-DEMO-0002", cvss=8.6, asset_value=150 * LAKH, exposure=0.9),
    Vulnerability("CVE-DEMO-0003", cvss=7.5, asset_value=120 * LAKH, exposure=0.8),
    Vulnerability("CVE-DEMO-0004", cvss=6.4, asset_value=90 * LAKH, exposure=0.7),
    Vulnerability("CVE-DEMO-0005", cvss=5.3, asset_value=60 * LAKH, exposure=0.6),
]


def annual_loss_probability(vuln: Vulnerability) -> float:
    """Map a CVSS score to an annual loss-event probability.

    A quadratic mapping makes critical scores dominate the risk, which
    matches how exploit likelihood rises steeply with severity.
    """
    severity = min(max(vuln.cvss, 0.0), 10.0) / 10.0
    return float(0.55 * severity ** 2 * vuln.exposure)


def loss_magnitude_params(vuln: Vulnerability) -> tuple[float, float]:
    """Lognormal (mu, sigma) for a single loss event, in INR.

    The median loss is a CVSS-scaled fraction of the asset value;
    sigma = 0.9 gives the heavy right tail typical of breach costs.
    """
    severity = min(max(vuln.cvss, 0.0), 10.0) / 10.0
    median_loss = vuln.asset_value * (0.10 + 0.35 * severity)
    return float(np.log(median_loss)), 0.9


def simulate(
    portfolio: list[Vulnerability],
    iterations: int = 100_000,
    seed: int = 42,
) -> np.ndarray:
    """Return an array of simulated total annual losses (INR)."""
    rng = np.random.default_rng(seed)
    annual_loss = np.zeros(iterations)
    for vuln in portfolio:
        p_event = annual_loss_probability(vuln)
        mu, sigma = loss_magnitude_params(vuln)
        events = rng.random(iterations) < p_event
        magnitudes = rng.lognormal(mean=mu, sigma=sigma, size=iterations)
        annual_loss += events * magnitudes
    return annual_loss


def summarise(annual_loss: np.ndarray) -> dict[str, float]:
    return {
        "eal": float(np.mean(annual_loss)),
        "median": float(np.median(annual_loss)),
        "var95": float(np.percentile(annual_loss, 95)),
        "var99": float(np.percentile(annual_loss, 99)),
        "prob_zero_loss": float(np.mean(annual_loss == 0)),
        "prob_over_1cr": float(np.mean(annual_loss > 100 * LAKH)),
    }


def in_lakh(amount: float) -> str:
    return f"Rs {amount / LAKH:,.1f} lakh"


def main() -> None:
    parser = argparse.ArgumentParser(description="CyberQuant Monte Carlo demo")
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("CyberQuant - Monte Carlo cyber-risk quantification (DEMO)")
    print("Sample portfolio is synthetic; figures are illustrative.\n")
    for vuln in DEMO_PORTFOLIO:
        p = annual_loss_probability(vuln)
        print(f"  {vuln.cve_id}  CVSS {vuln.cvss:4.1f}  "
              f"asset {in_lakh(vuln.asset_value):>14}  "
              f"P(loss event/year) = {p:.1%}")

    losses = simulate(DEMO_PORTFOLIO, args.iterations, args.seed)
    stats = summarise(losses)

    print(f"\nSimulated years: {args.iterations:,} (seed {args.seed})")
    print(f"  Expected Annual Loss (mean) : {in_lakh(stats['eal'])}")
    print(f"  Median annual loss          : {in_lakh(stats['median'])}")
    print(f"  VaR95 (95th percentile)     : {in_lakh(stats['var95'])}")
    print(f"  VaR99 (99th percentile)     : {in_lakh(stats['var99'])}")
    print(f"  P(no loss in a year)        : {stats['prob_zero_loss']:.1%}")
    print(f"  P(loss over Rs 1 crore)     : {stats['prob_over_1cr']:.1%}")


if __name__ == "__main__":
    main()
