//! Pure, unit-tested backtest math for a 20-day momentum long/flat strategy.
//!
//! All functions here are side-effect free so they can be tested in isolation.
//! Index/alignment convention (no look-ahead):
//!   - `prices[t]`      : close on day t,  t = 0..n
//!   - `returns[t]`     : P[t+1]/P[t] - 1, t = 0..n-1  (return realised *over* day t -> t+1)
//!   - `signal[t]`      : position decided at close of day t using info up to day t
//!   - strategy return over interval t uses `signal[t]` (decided strictly before the
//!     return is realised), so there is no look-ahead bias.

pub const TRADING_DAYS: f64 = 252.0;
pub const MOMENTUM_LOOKBACK: usize = 20;

/// 20-day (configurable) momentum signal: 1.0 (long) if today's price is above the
/// price `lookback` days ago, otherwise 0.0 (flat). The first `lookback` entries are
/// flat because there is not yet enough history to form the signal.
///
/// Returns a vector the same length as `prices`.
pub fn momentum_signal(prices: &[f64], lookback: usize) -> Vec<f64> {
    let mut sig = vec![0.0; prices.len()];
    for t in lookback..prices.len() {
        sig[t] = if prices[t] > prices[t - lookback] { 1.0 } else { 0.0 };
    }
    sig
}

/// Simple daily returns. Output length is `prices.len() - 1` (empty if < 2 prices).
pub fn daily_returns(prices: &[f64]) -> Vec<f64> {
    if prices.len() < 2 {
        return Vec::new();
    }
    prices
        .windows(2)
        .map(|w| w[1] / w[0] - 1.0)
        .collect()
}

/// Strategy returns with no look-ahead: the position held over return interval `t`
/// is `signal[t]` (the signal decided at the close of day t, before the return is
/// realised). Requires `signal.len() == returns.len() + 1`.
pub fn strategy_returns(signal: &[f64], returns: &[f64]) -> Vec<f64> {
    assert_eq!(
        signal.len(),
        returns.len() + 1,
        "signal must have exactly one more element than returns"
    );
    (0..returns.len()).map(|t| signal[t] * returns[t]).collect()
}

/// Equity curve from a return series, starting at 1.0. Output length is
/// `returns.len() + 1`.
pub fn equity_curve(returns: &[f64]) -> Vec<f64> {
    let mut eq = Vec::with_capacity(returns.len() + 1);
    let mut v = 1.0;
    eq.push(v);
    for r in returns {
        v *= 1.0 + r;
        eq.push(v);
    }
    eq
}

/// Compound Annual Growth Rate from an equity curve sampled once per period.
/// `periods_per_year` is e.g. 252 for daily data. Returns 0.0 for degenerate input.
pub fn cagr(equity: &[f64], periods_per_year: f64) -> f64 {
    if equity.len() < 2 {
        return 0.0;
    }
    let total = equity[equity.len() - 1] / equity[0];
    if total <= 0.0 {
        return -1.0;
    }
    let years = (equity.len() - 1) as f64 / periods_per_year;
    total.powf(1.0 / years) - 1.0
}

/// Annualised Sharpe ratio (risk-free rate assumed 0), using the sample standard
/// deviation (n-1) and a `sqrt(periods_per_year)` annualisation factor.
/// Returns 0.0 when volatility is zero or there are too few observations.
pub fn sharpe(returns: &[f64], periods_per_year: f64) -> f64 {
    let n = returns.len();
    if n < 2 {
        return 0.0;
    }
    let mean = returns.iter().sum::<f64>() / n as f64;
    let var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
    let sd = var.sqrt();
    if sd == 0.0 {
        return 0.0;
    }
    (mean / sd) * periods_per_year.sqrt()
}

/// Maximum drawdown of an equity curve, returned as a positive fraction
/// (e.g. 0.25 means a 25% peak-to-trough decline). 0.0 if never below peak.
pub fn max_drawdown(equity: &[f64]) -> f64 {
    let mut peak = f64::NEG_INFINITY;
    let mut max_dd = 0.0;
    for &v in equity {
        if v > peak {
            peak = v;
        }
        if peak > 0.0 {
            let dd = (peak - v) / peak;
            if dd > max_dd {
                max_dd = dd;
            }
        }
    }
    max_dd
}

/// Convenience bundle of the three headline metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metrics {
    pub cagr: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
}

/// Run the full pure pipeline on a price series and return the headline metrics
/// plus the strategy equity curve (for plotting).
pub fn backtest(prices: &[f64], lookback: usize) -> (Metrics, Vec<f64>) {
    let sig = momentum_signal(prices, lookback);
    let rets = daily_returns(prices);
    // signal aligned to returns: signal has len == prices.len() == rets.len()+1.
    let strat = strategy_returns(&sig, &rets);
    let equity = equity_curve(&strat);
    let m = Metrics {
        cagr: cagr(&equity, TRADING_DAYS),
        sharpe: sharpe(&strat, TRADING_DAYS),
        max_drawdown: max_drawdown(&equity),
    };
    (m, equity)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn signal_long_when_above_lookback() {
        let prices = [1.0, 2.0, 3.0, 4.0];
        let sig = momentum_signal(&prices, 2);
        // first `lookback` flat, then long because rising
        assert_eq!(sig, vec![0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn signal_flat_when_below_lookback() {
        let prices = [4.0, 3.0, 2.0, 1.0];
        let sig = momentum_signal(&prices, 2);
        assert_eq!(sig, vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn signal_strictly_greater_is_flat_on_equal() {
        // equal price 20 days later => not strictly greater => flat
        let prices = [5.0, 9.0, 5.0];
        let sig = momentum_signal(&prices, 2);
        assert_eq!(sig[2], 0.0);
    }

    #[test]
    fn daily_returns_basic() {
        let r = daily_returns(&[100.0, 110.0, 99.0]);
        assert!(approx(r[0], 0.1, 1e-12));
        assert!(approx(r[1], -0.1, 1e-12));
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn daily_returns_too_short() {
        assert!(daily_returns(&[42.0]).is_empty());
        assert!(daily_returns(&[]).is_empty());
    }

    #[test]
    fn strategy_returns_applies_prior_signal() {
        // signal len must be returns len + 1
        let signal = [1.0, 0.0, 1.0]; // decisions at t=0,1,2
        let returns = [0.10, -0.20]; // intervals 0->1, 1->2
        let strat = strategy_returns(&signal, &returns);
        // interval 0 uses signal[0]=1 -> 0.10 ; interval 1 uses signal[1]=0 -> 0.0
        assert!(approx(strat[0], 0.10, 1e-12));
        assert!(approx(strat[1], 0.0, 1e-12));
    }

    #[test]
    #[should_panic]
    fn strategy_returns_length_mismatch_panics() {
        let _ = strategy_returns(&[1.0, 1.0], &[0.1, 0.1]);
    }

    #[test]
    fn equity_curve_compounds() {
        let eq = equity_curve(&[0.1, -0.1]);
        assert!(approx(eq[0], 1.0, 1e-12));
        assert!(approx(eq[1], 1.1, 1e-12));
        assert!(approx(eq[2], 0.99, 1e-12));
    }

    #[test]
    fn cagr_doubling_in_one_year() {
        // equity doubles over exactly 1 year (1 period, periods_per_year = 1)
        let eq = [1.0, 2.0];
        assert!(approx(cagr(&eq, 1.0), 1.0, 1e-12));
    }

    #[test]
    fn cagr_quadruple_over_two_years() {
        // 4x over 2 years => 100% CAGR
        let eq = [1.0, 4.0];
        assert!(approx(cagr(&eq, 0.5), 1.0, 1e-12));
    }

    #[test]
    fn cagr_degenerate() {
        assert_eq!(cagr(&[1.0], 252.0), 0.0);
    }

    #[test]
    fn sharpe_zero_when_mean_zero() {
        let r = [0.01, -0.01, 0.01, -0.01];
        assert!(approx(sharpe(&r, 252.0), 0.0, 1e-12));
    }

    #[test]
    fn sharpe_zero_vol_is_zero() {
        let r = [0.01, 0.01, 0.01];
        assert_eq!(sharpe(&r, 252.0), 0.0);
    }

    #[test]
    fn sharpe_known_value() {
        // returns with mean 0.01, sample sd computed by hand
        let r = [0.02, 0.0, 0.02, 0.0];
        // mean = 0.01 ; deviations = +/-0.01 ; var = (4*0.0001)/3 ; sd = sqrt(0.0001333..)
        let mean = 0.01;
        let sd = ((4.0 * 0.0001) / 3.0_f64).sqrt();
        let expected = (mean / sd) * (252.0_f64).sqrt();
        assert!(approx(sharpe(&r, 252.0), expected, 1e-9));
    }

    #[test]
    fn max_drawdown_basic() {
        // peak 1.2 -> trough 0.6 => 50% drawdown
        let eq = [1.0, 1.2, 0.6, 0.9];
        assert!(approx(max_drawdown(&eq), 0.5, 1e-12));
    }

    #[test]
    fn max_drawdown_monotone_up_is_zero() {
        let eq = [1.0, 1.1, 1.2, 1.3];
        assert_eq!(max_drawdown(&eq), 0.0);
    }

    #[test]
    fn backtest_pipeline_alignment() {
        // strictly rising series: after lookback the strategy is always long,
        // so strategy CAGR should be positive and drawdown 0.
        let prices: Vec<f64> = (0..60).map(|i| 100.0 * 1.01_f64.powi(i)).collect();
        let (m, eq) = backtest(&prices, MOMENTUM_LOOKBACK);
        assert_eq!(eq.len(), prices.len()); // returns len = n-1, equity = n
        assert!(m.cagr > 0.0);
        assert!(m.max_drawdown >= 0.0);
        assert!(m.sharpe > 0.0);
    }

    #[test]
    fn backtest_flat_strategy_has_no_drawdown() {
        // strictly falling series: signal is always flat -> equity stays at 1.0.
        let prices: Vec<f64> = (0..60).map(|i| 100.0 * 0.99_f64.powi(i)).collect();
        let (m, eq) = backtest(&prices, MOMENTUM_LOOKBACK);
        assert!(approx(*eq.last().unwrap(), 1.0, 1e-9));
        assert_eq!(m.max_drawdown, 0.0);
        assert_eq!(m.cagr, 0.0);
    }
}
