struct SimParams {
    vel_n: u32,
    tracer_n: u32,
    dt: f32,
    dx: f32,
    vorticity_eps: f32,
    buoyancy: f32,
    temp_relax: f32,
    temp_max: f32,
    vel_blocks: u32,
    tracer_blocks: u32,
    viscosity: f32,
    fuel_max: f32,
    burn_expansion: f32,
    full_solid: f32,
    probe_uv: vec2<f32>,
    thermal_diff: f32,
    fuel_diff: f32,
    solver_mode: u32,
    diff_substeps: u32,
};

struct VelPartialBlock {
    max_speed: f32,
    min_p: f32,
    max_p: f32,
    sum_p: f32,
    max_vort: f32,
    min_temp: f32,
    max_temp: f32,
    fluid_count: f32,
    max_velocity: f32,
};

struct SimStats {
    max_speed: f32,
    max_pressure: f32,
    mean_p: f32,
    max_vort: f32,
    min_temp: f32,
    max_temp: f32,
    max_smoke: f32,
    probe_valid: f32,
    probe_u: f32,
    probe_v: f32,
    probe_p: f32,
    probe_vort: f32,
    probe_temp: f32,
    probe_aux1: f32,
    probe_aux2: f32,
    probe_solid: f32,
    euler_rho_clamps: f32,
    euler_pressure_clamps: f32,
    euler_velocity_clamps: f32,
    max_velocity: f32,
    pressure_min: f32,
    pressure_max: f32,
};


@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> u_field: array<f32>;
@group(0) @binding(2) var<storage, read> v_field: array<f32>;
@group(0) @binding(3) var<storage, read> p_field: array<f32>;
@group(0) @binding(4) var<storage, read> omega_field: array<f32>;
@group(0) @binding(5) var<storage, read> temp_field: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> vel_partials: array<VelPartialBlock>;
@group(0) @binding(7) var<storage, read> solid_fraction: array<f32>;

// __TRACER_REDUCE_DECL__
@group(1) @binding(1) var<storage, read_write> tracer_partials: array<f32>;

@group(2) @binding(0) var<storage, read> vel_partials_ro: array<VelPartialBlock>;
@group(2) @binding(1) var<storage, read> tracer_partials_ro: array<f32>;
@group(2) @binding(2) var<storage, read_write> stats_out: SimStats;
@group(2) @binding(3) var<storage, read> clamp_counts_ro: array<u32>;

var<workgroup> sh_speed: array<f32, 256>;
var<workgroup> sh_vel: array<f32, 256>;
var<workgroup> sh_min_p: array<f32, 256>;
var<workgroup> sh_max_p: array<f32, 256>;
var<workgroup> sh_sum_p: array<f32, 256>;
var<workgroup> sh_vort: array<f32, 256>;
var<workgroup> sh_min_t: array<f32, 256>;
var<workgroup> sh_max_t: array<f32, 256>;
var<workgroup> sh_smoke: array<f32, 256>;
var<workgroup> sh_fluid: array<f32, 256>;

@compute @workgroup_size(256)
fn reduce_vel_pass1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let n = params.vel_n;
    let total = n * n;
    let idx = gid.x;
    let l = lid.x;

    if idx < total && solid_fraction[idx] < params.full_solid {
        let j = idx / n;
        let i = idx - j * n;
        let u_stride = n + 1u;
        let uc = 0.5 * (u_field[j * u_stride + i] + u_field[j * u_stride + i + 1u]);
        let vc = 0.5 * (v_field[j * n + i] + v_field[(j + 1u) * n + i]);
        let cell_speed = length(vec2<f32>(uc, vc));
        sh_speed[l] = select(cell_speed, temp_field[idx].z, params.solver_mode == 1u);
        sh_vel[l] = cell_speed;

        let pv = p_field[idx];
        sh_min_p[l] = pv;
        sh_max_p[l] = pv;
        sh_sum_p[l] = pv;
        let im = select(i, i - 1u, i > 0u);
        let ip = min(i + 1u, n - 1u);
        let jm = select(j, j - 1u, j > 0u);
        let jp = min(j + 1u, n - 1u);
        let yl = temp_field[j * n + im].y;
        let yr = temp_field[j * n + ip].y;
        let yu = temp_field[jm * n + i].y;
        let yd = temp_field[jp * n + i].y;
        let grad_rho = length(vec2<f32>((yr - yl), (yd - yu)) * 0.5 * f32(n));
        sh_vort[l] = select(abs(omega_field[idx]), grad_rho, params.solver_mode == 1u);

        let tv = temp_field[idx].x;
        sh_min_t[l] = tv;
        sh_max_t[l] = tv;
        sh_fluid[l] = 1.0;
    } else {
        sh_speed[l] = 0.0;
        sh_vel[l] = 0.0;
        sh_min_p[l] = 1e30;
        sh_max_p[l] = -1e30;
        sh_sum_p[l] = 0.0;
        sh_vort[l] = 0.0;
        sh_min_t[l] = 1e30;
        sh_max_t[l] = -1e30;
        sh_fluid[l] = 0.0;
    }

    workgroupBarrier();
    var stride = 128u;
    while stride > 0u {
        if l < stride {
            sh_speed[l] = max(sh_speed[l], sh_speed[l + stride]);
            sh_vel[l] = max(sh_vel[l], sh_vel[l + stride]);
            sh_min_p[l] = min(sh_min_p[l], sh_min_p[l + stride]);
            sh_max_p[l] = max(sh_max_p[l], sh_max_p[l + stride]);
            sh_sum_p[l] += sh_sum_p[l + stride];
            sh_vort[l] = max(sh_vort[l], sh_vort[l + stride]);
            sh_min_t[l] = min(sh_min_t[l], sh_min_t[l + stride]);
            sh_max_t[l] = max(sh_max_t[l], sh_max_t[l + stride]);
            sh_fluid[l] += sh_fluid[l + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }

    if l == 0u {
        vel_partials[wgid.x] = VelPartialBlock(
            sh_speed[0],
            sh_min_p[0],
            sh_max_p[0],
            sh_sum_p[0],
            sh_vort[0],
            sh_min_t[0],
            sh_max_t[0],
            sh_fluid[0],
            sh_vel[0],
        );
    }

    // Thread 0 samples the live cursor probe cell into the extra tail slot (vel_partials[vel_blocks]).
    if idx == 0u {
        let puv = params.probe_uv;
        if puv.x >= 0.0 && puv.x <= 1.0 && puv.y >= 0.0 && puv.y <= 1.0 {
            let fn_ = f32(n);
            let pi = min(u32(floor(clamp(puv.x * fn_, 0.0, fn_ - 1.0))), n - 1u);
            let pj = min(u32(floor(clamp(puv.y * fn_, 0.0, fn_ - 1.0))), n - 1u);
            let pidx = pj * n + pi;
            let u_stride = n + 1u;
            let pu = 0.5 * (u_field[pj * u_stride + pi] + u_field[pj * u_stride + pi + 1u]);
            let pv = 0.5 * (v_field[pj * n + pi] + v_field[(pj + 1u) * n + pi]);
            let th = temp_field[pidx];
            vel_partials[params.vel_blocks] = VelPartialBlock(
                pu,
                pv,
                p_field[pidx],
                omega_field[pidx],
                th.x,
                th.y,
                select(th.w, th.z, params.solver_mode == 1u),
                solid_fraction[pidx],
                0.0,
            );
        } else {
            vel_partials[params.vel_blocks] = VelPartialBlock(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0);
        }
    }
}

@compute @workgroup_size(256)
fn reduce_tracer_pass1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let total = params.tracer_n * params.tracer_n;
    let idx = gid.x;
    let l = lid.x;

    sh_smoke[l] = select(0.0, tr_reduce_smoke(idx), idx < total);
    workgroupBarrier();

    var stride = 128u;
    while stride > 0u {
        if l < stride {
            sh_smoke[l] = max(sh_smoke[l], sh_smoke[l + stride]);
        }
        workgroupBarrier();
        stride >>= 1u;
    }

    if l == 0u {
        tracer_partials[wgid.x] = sh_smoke[0];
    }
}

@compute @workgroup_size(256)
fn reduce_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
    let l = lid.x;

    var max_speed = 0.0;
    var max_velocity = 0.0;
    var min_p = 1e30;
    var max_p = -1e30;
    var sum_p = 0.0;
    var max_vort = 0.0;
    var min_t = 1e30;
    var max_t = -1e30;
    var fluid_cnt = 0.0;

    var idx = l;
    while idx < params.vel_blocks {
        let blk = vel_partials_ro[idx];
        max_speed = max(max_speed, blk.max_speed);
        max_velocity = max(max_velocity, blk.max_velocity);
        min_p = min(min_p, blk.min_p);
        max_p = max(max_p, blk.max_p);
        sum_p += blk.sum_p;
        max_vort = max(max_vort, blk.max_vort);
        min_t = min(min_t, blk.min_temp);
        max_t = max(max_t, blk.max_temp);
        fluid_cnt += blk.fluid_count;
        idx += 256u;
    }

    var max_smoke = 0.0;
    var tidx = l;
    while tidx < params.tracer_blocks {
        max_smoke = max(max_smoke, tracer_partials_ro[tidx]);
        tidx += 256u;
    }

    sh_speed[l] = max_speed;
    sh_vel[l] = max_velocity;
    sh_min_p[l] = min_p;
    sh_max_p[l] = max_p;
    sh_sum_p[l] = sum_p;
    sh_vort[l] = max_vort;
    sh_min_t[l] = min_t;
    sh_max_t[l] = max_t;
    sh_smoke[l] = max_smoke;
    sh_fluid[l] = fluid_cnt;

    workgroupBarrier();
    var stride = 128u;
    while stride > 0u {
        if l < stride {
            sh_speed[l] = max(sh_speed[l], sh_speed[l + stride]);
            sh_vel[l] = max(sh_vel[l], sh_vel[l + stride]);
            sh_min_p[l] = min(sh_min_p[l], sh_min_p[l + stride]);
            sh_max_p[l] = max(sh_max_p[l], sh_max_p[l + stride]);
            sh_sum_p[l] += sh_sum_p[l + stride];
            sh_vort[l] = max(sh_vort[l], sh_vort[l + stride]);
            sh_min_t[l] = min(sh_min_t[l], sh_min_t[l + stride]);
            sh_max_t[l] = max(sh_max_t[l], sh_max_t[l + stride]);
            sh_smoke[l] = max(sh_smoke[l], sh_smoke[l + stride]);
            sh_fluid[l] += sh_fluid[l + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }

    if l == 0u {
        let cells = max(sh_fluid[0], 1.0);
        let mean_p = sh_sum_p[0] / cells;
        let has_fluid = sh_fluid[0] > 0.5;
        let comp = params.solver_mode == 1u;
        let pressure_min = select(0.0, select(sh_min_p[0] - mean_p, sh_min_p[0], comp), has_fluid);
        let pressure_max = select(0.0, select(sh_max_p[0] - mean_p, sh_max_p[0], comp), has_fluid);
        let max_pressure = select(0.0, max(abs(pressure_min), abs(pressure_max)), has_fluid);
        let clean_min_t = select(0.0, sh_min_t[0], sh_min_t[0] < 1e20);
        let clean_max_t = select(0.0, sh_max_t[0], sh_max_t[0] > -1e20);
        let pr = vel_partials_ro[params.vel_blocks];
        let valid = select(0.0, 1.0, pr.fluid_count >= -0.5);
        stats_out = SimStats(
            sh_speed[0],
            max_pressure,
            mean_p,
            sh_vort[0],
            clean_min_t,
            clean_max_t,
            sh_smoke[0],
            valid,
            pr.max_speed,
            pr.min_p,
            pr.max_p - select(mean_p, 0.0, params.solver_mode == 1u),
            pr.sum_p,
            pr.max_vort,
            pr.min_temp,
            pr.max_temp,
            max(pr.fluid_count, 0.0),
            f32(clamp_counts_ro[0]),
            f32(clamp_counts_ro[1]),
            f32(clamp_counts_ro[2]),
            sh_vel[0],
            pressure_min,
            pressure_max,
        );
    }
}
