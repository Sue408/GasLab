use gaslab::gpu::profiler::FrameTimingsMs;

#[derive(Debug, Clone, Copy)]
pub struct Dist {
    pub median: f64,
    pub mean: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub cv_pct: f64,
}

pub fn dist(values: &mut [f64]) -> Dist {
    if values.is_empty() {
        return Dist {
            median: 0.0,
            mean: 0.0,
            p95: 0.0,
            p99: 0.0,
            max: 0.0,
            cv_pct: 0.0,
        };
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let var = values
        .iter()
        .map(|v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let std = var.sqrt();
    let median = if n.is_multiple_of(2) {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    } else {
        values[n / 2]
    };
    let percentile = |p: f64| -> f64 {
        let idx = ((n - 1) as f64 * p).round() as usize;
        values[idx.min(n - 1)]
    };
    Dist {
        median,
        mean,
        p95: percentile(0.95),
        p99: percentile(0.99),
        max: values[n - 1],
        cv_pct: if mean.abs() > 1e-12 {
            100.0 * std / mean.abs()
        } else {
            0.0
        },
    }
}

pub fn collect(samples: &[FrameTimingsMs], f: impl Fn(&FrameTimingsMs) -> f64) -> Dist {
    let mut vals: Vec<f64> = samples.iter().map(f).collect();
    dist(&mut vals)
}

pub fn target_budget_fit(samples: &[FrameTimingsMs]) -> String {
    let budgets: [(u32, f64); 5] = [
        (30, 1000.0 / 30.0),
        (60, 1000.0 / 60.0),
        (120, 1000.0 / 120.0),
        (144, 1000.0 / 144.0),
        (165, 1000.0 / 165.0),
    ];
    let mut parts = Vec::new();
    for (fps, budget) in budgets {
        let within = samples.iter().filter(|t| t.frame_total <= budget).count();
        let pct = 100.0 * within as f64 / samples.len().max(1) as f64;
        parts.push(format!("{fps}fps({budget:.2}ms):{pct:.1}%"));
    }
    parts.join("  ")
}
