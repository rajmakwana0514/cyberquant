# CyberQuant

Monte Carlo cyber-risk quantification: turn vulnerability data (CVE / CVSS) into a distribution of annual financial loss — **Expected Annual Loss (EAL)** and **95% Value at Risk (VaR95)** — so security risk can be discussed in rupees, not just severity scores.

Built for **Smart India Hackathon (SIH) 2026**.

📄 Published paper: [DOI 10.5281/zenodo.24376941](https://doi.org/10.5281/zenodo.24376941)

## How it works

For each vulnerability in the portfolio:

1. **Loss Event Frequency** — the CVSS base score is mapped to an annual probability of a successful loss event (quadratic in severity, scaled by asset exposure).
2. **Loss Magnitude** — modelled as a lognormal distribution whose median scales with the asset value at risk and CVSS impact, giving the heavy right tail typical of breach costs.
3. **Monte Carlo simulation** — 100,000 simulated years (NumPy, seeded for reproducibility); each year sums `Bernoulli(LEF) × Lognormal(LM)` across the portfolio.
4. **Outputs** — mean annual loss (EAL), median, VaR95, VaR99, and loss-exceedance probabilities.

## Demo run (synthetic data)

The bundled sample portfolio is **synthetic/demo data** (5 illustrative vulnerabilities, CVSS 5.3–9.8). The verified demo run (seed 42) gives:

| Metric | Demo value |
| --- | --- |
| Expected Annual Loss (mean) | Rs 121.9 lakh |
| VaR95 (95th percentile) | Rs 389.8 lakh |

These are illustrative demo figures from synthetic inputs, not measurements of any real organisation.

## Architecture

- **Core model:** Python + NumPy (`monte_carlo.py` in this repo)
- **Planned/full stack:** FastAPI backend · React frontend · PostgreSQL storage for CVE portfolios and simulation runs

## Run it

```bash
pip install -r requirements.txt
python monte_carlo.py                 # 100,000 iterations, seed 42
python monte_carlo.py --iterations 50000 --seed 7
```

To model your own portfolio, edit `DEMO_PORTFOLIO` in `monte_carlo.py` with your CVE IDs, CVSS scores, asset values (INR), and exposure factors.

## Author

Raj Kamesh Makwana — final-year B.Sc. Computer Science, SPPU.
[GitHub](https://github.com/rajmakwana0514) · [LinkedIn](https://www.linkedin.com/in/raj-makwana-48ab0a314)
