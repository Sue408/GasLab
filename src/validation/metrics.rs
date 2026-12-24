//! Error norms and discrete field diagnostics for validation cases.

#[derive(Debug, Clone, Copy, Default)]
pub struct Norms {
    pub rel_l2: f64,
    pub linf: f64,
}

pub fn norms(err: &[f64], reference: &[f64]) -> Norms {
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut linf = 0.0_f64;
    for (&e, &r) in err.iter().zip(reference.iter()) {
        err_sq += e * e;
        ref_sq += r * r;
        linf = linf.max(e.abs());
    }
    Norms {
        rel_l2: (err_sq / ref_sq.max(1e-30)).sqrt(),
        linf,
    }
}

pub fn order(prev_error: f64, error: f64, ratio: f64) -> f64 {
    (prev_error / error.max(1e-30)).log(ratio)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DivStats {
    pub max: f32,
    pub rms: f64,
}

pub fn face_divergence(u: &[f32], v: &[f32], n: usize) -> DivStats {
    let dx = 1.0_f64 / n as f64;
    let mut max = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                + (v[(j + 1) * n + i] - v[j * n + i]))
                / dx as f32;
            max = max.max(d.abs());
            sum_sq += f64::from(d) * f64::from(d);
        }
    }
    DivStats {
        max,
        rms: (sum_sq / (n * n) as f64).sqrt(),
    }
}
