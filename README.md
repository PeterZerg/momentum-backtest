# 20-Day Momentum Backtest (Rust)

An end-to-end quant pipeline: real daily prices → a 20-day momentum long/flat
strategy backtested in Rust (pure, unit-tested math) → a shareable HTML report
with an embedded SVG equity-curve chart, deployed to a live URL.

## 📊 Live shareable report

**👉 https://PeterZerg.github.io/momentum-backtest/**

The same report is also a self-contained file at [`docs/index.html`](docs/index.html)
and the standalone chart at [`docs/equity_curve.svg`](docs/equity_curve.svg) — open
either directly in a browser, or send the file to anyone.

## Results

Backtest of SPY (S&P 500 ETF), 500 trading days (2024-06-24 → 2026-06-22),
20-day momentum, long/flat, no transaction costs:

| Metric | Momentum | Buy & Hold |
|---|---:|---:|
| **CAGR** | **11.31%** | 18.69% |
| **Annualized Sharpe** (√252) | **1.15** | 1.10 |
| **Max Drawdown** | **6.34%** | 18.76% |

The momentum overlay trades return for a materially smaller drawdown (≈6% vs
≈19%) and a marginally higher risk-adjusted return over this sample. The exact
numbers regenerate from data when you run the binary (see below); the canonical
machine-readable copy is in [`result.json`](result.json).

## 1. Data source path used

**Path: real market data (network was available).** Daily *adjusted* close prices
for **SPY** were fetched from the public Yahoo Finance chart API:

```
https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=2y&interval=1d
```

(A `User-Agent` header is required; the response was parsed into
[`data/spy.csv`](data/spy.csv) as `date,close`.)

**Fallback:** if `data/spy.csv` is missing or has < 250 rows, the binary
automatically generates a deterministic synthetic **geometric-Brownian-motion**
series (~8% drift, ~18% vol, seeded LCG → reproducible) so the pipeline always
produces an artifact even with no network. The README header and the report state
which path was used at run time.

## 2. Signal + backtest (Rust)

- **Signal:** each day, go long (100%) if today's close > the close 20 trading
  days ago, otherwise flat (0%, cash).
- **No look-ahead:** the position decided at the close of day *t* is applied to the
  return realised from *t* → *t+1*.
- **Metrics:** CAGR, annualized Sharpe (`mean/std × √252`, sample std), and max
  drawdown (peak-to-trough).

The math lives in pure functions in [`src/lib.rs`](src/lib.rs)
(`momentum_signal`, `daily_returns`, `strategy_returns`, `equity_curve`, `cagr`,
`sharpe`, `max_drawdown`) and is covered by 18 unit tests.

```bash
cargo test     # runs the backtest-math unit tests (must pass)
cargo run      # runs the backtest, prints metrics, regenerates docs/ + result.json
```

`cargo run -- <csv_path> <out_dir>` overrides the input CSV and output directory.

## 3. Shareable artifact

`cargo run` writes a **self-contained HTML report** (`docs/index.html`, with the
SVG chart inlined — no external assets) plus a standalone `docs/equity_curve.svg`.
The report is published via **GitHub Pages** from the `docs/` folder, giving the
live URL above that you can share with anyone.

To re-view locally: open `docs/index.html` in any browser. To re-deploy after a
data refresh: commit the regenerated `docs/` and push — GitHub Pages updates
automatically.

## Project layout

```
src/lib.rs     pure, unit-tested backtest math (cargo test)
src/main.rs    data loading, GBM fallback, SVG + HTML report generation
data/spy.csv   daily adjusted-close prices (date,close)
docs/          published report: index.html + equity_curve.svg (GitHub Pages root)
result.json    machine-readable metrics summary
```

> Educational use only. Past performance does not guarantee future results.
