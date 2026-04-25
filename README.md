# Crypto Market Regime Detection and Stress Propagation Engine

A quantitative research project that models volatility regimes, constructs a systemic crypto stress index, and analyzes cross-asset contagion using network theory.

---

## Problem Statement

Crypto markets exhibit regime-dependent behavior, high volatility, and rapid systemic shocks. Traditional indicators are insufficient to:

* Detect latent volatility regimes
* Quantify system-wide stress in real time
* Capture how shocks propagate across assets

This project develops a data-driven framework addressing all three.

---

## Methodology

### Volatility Estimation

* Implemented the Garman-Klass estimator using OHLC data
* Improves efficiency over close-to-close volatility by incorporating intraday price movement

### Regime Detection

* Trained a Hidden Markov Model (HMM) on volatility time series

* Identified latent regimes:

  * Low volatility
  * Moderate volatility
  * High volatility
  * Crisis

* Extracted regime probabilities and transition behavior

### Crypto Stress Index (CSI)

* Constructed a composite stress metric using:

  * Rolling volatility
  * Z-score normalization
* Aggregated across assets and normalized to a 0–1 scale

Interpretation:

* Values near 0 indicate stable conditions
* Values near 1 indicate systemic stress

### Network-Based Contagion Modeling

* Built correlation networks:

  * Nodes represent assets
  * Edges represent correlations above a threshold

* Analyzed structure to understand stress propagation

### Centrality Analysis

* Identified systemically important assets using:

  * Degree centrality
  * Betweenness centrality

---

## Key Results

* Detected distinct volatility regimes aligned with major market movements
* Crypto Stress Index captured periods of elevated systemic risk
* Network structure showed increased connectivity during crisis periods
* Identified assets that consistently act as central nodes in stress transmission

---

## Visual Outputs

* Regime timelines combining price, volatility, and hidden states
* Cross-asset volatility heatmaps
* Crypto Stress Index time series
* Correlation network graphs
* Centrality rankings

---

## Tech Stack

* Python
* pandas, numpy
* hmmlearn
* networkx
* scipy, scikit-learn
* matplotlib, seaborn, plotly
* yfinance

---

## Why This Project Is Relevant

This project demonstrates:

* Understanding of stochastic modeling and latent variable methods
* Ability to design end-to-end quantitative pipelines
* Application of network theory to financial systems
* Integration of data processing, modeling, and interpretation

---

## Applications

* Regime-aware trading strategies
* Portfolio risk management
* Systemic risk monitoring
* Crypto market research

---

## Limitations

* HMM assumes Gaussian emissions
* Correlation-based networks do not capture nonlinear dependencies
* Static thresholds may oversimplify dynamic relationships

---

## Future Work

* Implement GARCH or EGARCH models for volatility forecasting
* Use DCC-GARCH for dynamic correlation estimation
* Incorporate causality methods such as Granger causality or transfer entropy
* Integrate on-chain and macroeconomic data
* Deploy a real-time dashboard using Streamlit

---

## Installation

```bash
pip install yfinance hmmlearn networkx plotly scipy scikit-learn seaborn
```

---

## Usage

```bash
jupyter notebook crypto_volatility_lab.ipynb
```

---

## Resume Bullet

Crypto Market Regime Detection and Stress Propagation Engine

* Built a Hidden Markov Model to detect latent volatility regimes in crypto markets
* Developed a normalized Crypto Stress Index to quantify systemic risk
* Modeled cross-asset contagion using correlation networks and centrality metrics
* Identified key assets driving systemic shocks through graph-based analysis

---

## Author

Aditya Nadar
BML Munjal University
Finance and Quantitative Research Enthusiast


