//! Driver: load prices, run the (unit-tested) backtest, emit a shareable
//! self-contained HTML report with an embedded SVG equity-curve chart.
//!
//! Usage:
//!   momentum-backtest [data/spy.csv] [out_dir]
//! If the CSV is missing it falls back to a deterministic synthetic GBM series so
//! the pipeline always produces an artifact even with no network/data.

use momentum_backtest::{
    backtest, daily_returns, equity_curve, max_drawdown, Metrics, MOMENTUM_LOOKBACK, TRADING_DAYS,
};
use std::fs;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let csv_path = args.get(1).map(|s| s.as_str()).unwrap_or("data/spy.csv");
    let out_dir = args.get(2).map(|s| s.as_str()).unwrap_or("docs");

    let (dates, prices, source) = match load_csv(csv_path) {
        Ok((d, p)) if p.len() >= 250 => (d, p, format!("Real market data: {csv_path}")),
        _ => {
            let (d, p) = synthetic_gbm(504);
            (
                d,
                p,
                "Synthetic geometric-Brownian-motion series (network/CSV unavailable)".to_string(),
            )
        }
    };

    let (m, strat_equity) = backtest(&prices, MOMENTUM_LOOKBACK);

    // Buy & hold benchmark for context on the chart.
    let bh_equity = equity_curve(&daily_returns(&prices));
    let bh = Metrics {
        cagr: momentum_backtest::cagr(&bh_equity, TRADING_DAYS),
        sharpe: momentum_backtest::sharpe(&daily_returns(&prices), TRADING_DAYS),
        max_drawdown: max_drawdown(&bh_equity),
    };

    println!("Data source : {source}");
    println!("Days        : {}", prices.len());
    println!("Lookback    : {MOMENTUM_LOOKBACK} days");
    println!("--- Momentum (long/flat) ---");
    println!("CAGR        : {:.2}%", m.cagr * 100.0);
    println!("Sharpe (252): {:.3}", m.sharpe);
    println!("Max DD      : {:.2}%", m.max_drawdown * 100.0);
    println!("--- Buy & Hold ---");
    println!("CAGR        : {:.2}%", bh.cagr * 100.0);
    println!("Sharpe (252): {:.3}", bh.sharpe);
    println!("Max DD      : {:.2}%", bh.max_drawdown * 100.0);

    fs::create_dir_all(out_dir).expect("create out dir");

    let svg = render_svg(&dates, &strat_equity, &bh_equity);
    let svg_path = format!("{out_dir}/equity_curve.svg");
    fs::write(&svg_path, &svg).expect("write svg");

    let html = render_html(&source, prices.len(), &m, &bh, &svg, &dates);
    let html_path = format!("{out_dir}/index.html");
    fs::write(&html_path, html).expect("write html");

    // Machine-readable summary alongside the run.
    let json = format!(
        "{{\n  \"data_source\": \"{}\",\n  \"days\": {},\n  \"lookback\": {},\n  \"momentum\": {{ \"cagr\": {:.6}, \"sharpe\": {:.6}, \"max_drawdown\": {:.6} }},\n  \"buy_and_hold\": {{ \"cagr\": {:.6}, \"sharpe\": {:.6}, \"max_drawdown\": {:.6} }}\n}}\n",
        source.replace('"', "'"),
        prices.len(),
        MOMENTUM_LOOKBACK,
        m.cagr, m.sharpe, m.max_drawdown,
        bh.cagr, bh.sharpe, bh.max_drawdown,
    );
    fs::write("result.json", json).expect("write result.json");

    println!("\nWrote {svg_path}");
    println!("Wrote {html_path}");
    println!("Wrote result.json");
}

/// Parse a `date,close` CSV (header required). Returns (dates, closes).
fn load_csv<P: AsRef<Path>>(path: P) -> std::io::Result<(Vec<String>, Vec<f64>)> {
    let text = fs::read_to_string(path)?;
    let mut dates = Vec::new();
    let mut prices = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 || line.trim().is_empty() {
            continue; // header / blank
        }
        let mut it = line.split(',');
        let date = it.next().unwrap_or("").to_string();
        if let Some(Ok(px)) = it.next().map(|s| s.trim().parse::<f64>()) {
            if px > 0.0 {
                dates.push(date);
                prices.push(px);
            }
        }
    }
    Ok((dates, prices))
}

/// Deterministic synthetic GBM (no RNG crate, no network). Seeded LCG so results
/// are reproducible across runs.
fn synthetic_gbm(n: usize) -> (Vec<String>, Vec<f64>) {
    let mu = 0.08 / TRADING_DAYS; // ~8% annual drift
    let sigma = 0.18 / TRADING_DAYS.sqrt(); // ~18% annual vol
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut next_norm = || {
        // Box-Muller from two LCG uniforms.
        let mut u = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (u1, u2) = (u().max(1e-12), u());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    let mut price = 100.0;
    let mut prices = Vec::with_capacity(n);
    let mut dates = Vec::with_capacity(n);
    for i in 0..n {
        let z = next_norm();
        price *= (mu - 0.5 * sigma * sigma + sigma * z).exp();
        prices.push(price);
        dates.push(format!("D{i:04}"));
    }
    (dates, prices)
}

/// Hand-rolled SVG line chart (no plotting crate) of strategy vs buy & hold,
/// both normalised to start at 1.0.
fn render_svg(dates: &[String], strat: &[f64], bh: &[f64]) -> String {
    let w = 960.0;
    let h = 480.0;
    let (ml, mr, mt, mb) = (64.0, 24.0, 40.0, 48.0);
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let n = strat.len().max(bh.len());
    let all = strat.iter().chain(bh.iter());
    let ymin = all.clone().cloned().fold(f64::INFINITY, f64::min).min(1.0);
    let ymax = strat
        .iter()
        .chain(bh.iter())
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(1.0);
    let ypad = (ymax - ymin) * 0.06 + 1e-9;
    let (ymin, ymax) = (ymin - ypad, ymax + ypad);

    let x = |i: usize| ml + pw * (i as f64) / ((n - 1).max(1) as f64);
    let y = |v: f64| mt + ph * (1.0 - (v - ymin) / (ymax - ymin));

    let path = |series: &[f64]| -> String {
        let mut d = String::new();
        for (i, &v) in series.iter().enumerate() {
            d.push_str(&format!(
                "{}{:.2},{:.2} ",
                if i == 0 { "M" } else { "L" },
                x(i),
                y(v)
            ));
        }
        d
    };

    // y gridlines / labels
    let mut grid = String::new();
    let ticks = 5;
    for k in 0..=ticks {
        let v = ymin + (ymax - ymin) * (k as f64) / (ticks as f64);
        let yy = y(v);
        grid.push_str(&format!(
            "<line x1='{ml:.1}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}' stroke='#e6e6e6'/>\n<text x='{:.1}' y='{:.1}' font-size='12' fill='#666' text-anchor='end'>{:.2}x</text>\n",
            ml + pw, ml - 8.0, yy + 4.0, v
        ));
    }
    // x labels (first / mid / last date)
    let mut xlab = String::new();
    if !dates.is_empty() {
        for &i in &[0usize, n / 2, n.saturating_sub(1)] {
            let di = i.min(dates.len() - 1);
            xlab.push_str(&format!(
                "<text x='{:.1}' y='{:.1}' font-size='12' fill='#666' text-anchor='middle'>{}</text>\n",
                x(i.min(n - 1)),
                mt + ph + 28.0,
                dates[di]
            ));
        }
    }

    format!(
        "<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' font-family='system-ui,Segoe UI,Helvetica,Arial,sans-serif'>\n\
<rect width='{w}' height='{h}' fill='white'/>\n\
<text x='{ml}' y='24' font-size='16' font-weight='600' fill='#111'>Equity curve — 20-day momentum (long/flat) vs buy &amp; hold</text>\n\
{grid}\
<path d='{strat_path}' fill='none' stroke='#1f77b4' stroke-width='2'/>\n\
<path d='{bh_path}' fill='none' stroke='#aaaaaa' stroke-width='1.5' stroke-dasharray='5,4'/>\n\
<rect x='{lx:.1}' y='{ly:.1}' width='210' height='44' fill='white' stroke='#ddd'/>\n\
<line x1='{l1:.1}' y1='{ly1:.1}' x2='{l2:.1}' y2='{ly1:.1}' stroke='#1f77b4' stroke-width='2'/>\n\
<text x='{lt:.1}' y='{ly1b:.1}' font-size='12' fill='#333'>Momentum strategy</text>\n\
<line x1='{l1:.1}' y1='{ly2:.1}' x2='{l2:.1}' y2='{ly2:.1}' stroke='#aaaaaa' stroke-width='1.5' stroke-dasharray='5,4'/>\n\
<text x='{lt:.1}' y='{ly2b:.1}' font-size='12' fill='#333'>Buy &amp; hold</text>\n\
{xlab}</svg>\n",
        strat_path = path(strat),
        bh_path = path(bh),
        lx = ml + 12.0, ly = mt + 12.0,
        l1 = ml + 22.0, l2 = ml + 50.0,
        ly1 = mt + 26.0, ly1b = mt + 30.0,
        ly2 = mt + 44.0, ly2b = mt + 48.0,
        lt = ml + 58.0,
    )
}

fn render_html(
    source: &str,
    days: usize,
    m: &Metrics,
    bh: &Metrics,
    svg: &str,
    dates: &[String],
) -> String {
    let span = if dates.len() >= 2 {
        format!("{} → {}", dates[0], dates[dates.len() - 1])
    } else {
        "n/a".into()
    };
    format!(
        "<!doctype html>\n<html lang='en'><head><meta charset='utf-8'>\n\
<meta name='viewport' content='width=device-width, initial-scale=1'>\n\
<title>20-Day Momentum Backtest</title>\n\
<style>\n\
:root{{color-scheme:light}}\
body{{font-family:system-ui,Segoe UI,Helvetica,Arial,sans-serif;max-width:1000px;margin:32px auto;padding:0 16px;color:#1a1a1a;line-height:1.5}}\n\
h1{{font-size:1.6rem;margin-bottom:.2rem}} .sub{{color:#666;margin-top:0}}\n\
.cards{{display:flex;gap:16px;flex-wrap:wrap;margin:20px 0}}\n\
.card{{flex:1;min-width:160px;border:1px solid #e6e6e6;border-radius:10px;padding:14px 16px;background:#fafafa}}\n\
.card .k{{color:#666;font-size:.8rem;text-transform:uppercase;letter-spacing:.04em}}\n\
.card .v{{font-size:1.5rem;font-weight:700;margin-top:4px}}\n\
table{{border-collapse:collapse;margin:8px 0 24px}} td,th{{border:1px solid #e6e6e6;padding:6px 14px;text-align:right}} th:first-child,td:first-child{{text-align:left}}\n\
.chart{{border:1px solid #eee;border-radius:10px;overflow:hidden}} img,svg{{max-width:100%;height:auto;display:block}}\n\
footer{{color:#888;font-size:.85rem;margin-top:28px}}\n\
</style></head><body>\n\
<h1>20-Day Momentum — Long/Flat Backtest</h1>\n\
<p class='sub'>{source} &middot; {days} trading days ({span}) &middot; Sharpe annualised by √252</p>\n\
<div class='cards'>\n\
<div class='card'><div class='k'>CAGR</div><div class='v'>{cagr:.2}%</div></div>\n\
<div class='card'><div class='k'>Sharpe (252)</div><div class='v'>{sharpe:.2}</div></div>\n\
<div class='card'><div class='k'>Max Drawdown</div><div class='v'>{dd:.2}%</div></div>\n\
</div>\n\
<div class='chart'>{svg}</div>\n\
<h2>Strategy vs Buy &amp; Hold</h2>\n\
<table>\n<tr><th>Metric</th><th>Momentum</th><th>Buy &amp; Hold</th></tr>\n\
<tr><td>CAGR</td><td>{cagr:.2}%</td><td>{bhc:.2}%</td></tr>\n\
<tr><td>Sharpe (252)</td><td>{sharpe:.2}</td><td>{bhs:.2}</td></tr>\n\
<tr><td>Max Drawdown</td><td>{dd:.2}%</td><td>{bhd:.2}%</td></tr>\n\
</table>\n\
<p><b>Rules.</b> Each day, go long (100%) if the close is above the close 20 trading days\n\
ago, otherwise stay flat (0%, in cash). The position decided at day <i>t</i>'s close is\n\
applied to the return realised from <i>t</i> to <i>t+1</i>, so there is no look-ahead bias.\n\
Returns assume no transaction costs.</p>\n\
<footer>Generated by a Rust backtest (pure, unit-tested math). Past performance does not guarantee future results — educational use only.</footer>\n\
</body></html>\n",
        cagr = m.cagr * 100.0,
        sharpe = m.sharpe,
        dd = m.max_drawdown * 100.0,
        bhc = bh.cagr * 100.0,
        bhs = bh.sharpe,
        bhd = bh.max_drawdown * 100.0,
    )
}
