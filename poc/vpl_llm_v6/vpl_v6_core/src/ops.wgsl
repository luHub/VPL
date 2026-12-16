struct OpParams {
    u0: u32, // d_model or n_heads or len
    u1: u32, // n_kv_heads or head_dim
    u2: u32, // head_dim or pos
    u32_3: u32, // start_t or use_yarn or has_sinks
    f0: f32, // rms_eps or rope_theta or attn_scale
    f1: f32, // extra scalar
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> op: OpParams;
@group(0) @binding(1) var<storage, read_write> buf_a: array<f32>; // h_curr or q_buf
@group(0) @binding(2) var<storage, read_write> buf_b: array<f32>; // norm_buf or k_buf or out_buf
@group(0) @binding(3) var<storage, read> buf_c: array<f32>;       // weight or v_buf or sinks
@group(0) @binding(4) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<f32>;

var<workgroup> wg_scratch: array<f32, 256>;

// 1. RMSNorm: buf_b[i] = buf_a[i] * rsqrt(mean(buf_a^2) + op.f0) * buf_c[i]
@compute @workgroup_size(256, 1, 1)
fn rms_norm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let d_model = op.u0;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < d_model; i += 256u) {
        let v = buf_a[i];
        ss += v * v;
    }
    wg_scratch[tid] = ss;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            wg_scratch[tid] += wg_scratch[tid + s];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt((wg_scratch[0] / f32(d_model)) + op.f0);
    for (var i: u32 = tid; i < d_model; i += 256u) {
        buf_b[i] = buf_a[i] * inv_rms * buf_c[i];
    }
}

// 2. RoPE (supports standard & YaRN) + writes K & V into VRAM KV-cache at pos = op.u2
@compute @workgroup_size(64, 1, 1)
fn rope_and_kv_store(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let n_heads = op.u0;
    let n_kv_heads = op.u1;
    let head_dim = op.u2;
    let pos = op.u32_3;
    let theta = op.f0;
    let use_yarn = op.f1 > 0.5;
    let half_dim = head_dim / 2u;

    let total_q_pairs = n_heads * half_dim;
    if (idx < total_q_pairs) {
        let h = idx / half_dim;
        let i = idx % half_dim;
        let base_freq = 1.0 / pow(theta, f32(2u * i) / f32(head_dim));
        var freq = base_freq;
        if (use_yarn) {
            let low = floor(f32(half_dim) * log(4096.0 / (32.0 * 6.2831853)) / log(theta));
            let high = ceil(f32(half_dim) * log(4096.0 / (1.0 * 6.2831853)) / log(theta));
            let ramp = clamp((f32(i) - low) / max(high - low, 1e-5), 0.0, 1.0);
            freq = (1.0 - ramp) * base_freq + ramp * (base_freq / 32.0);
        }
        let angle = f32(pos) * freq;
        let c = cos(angle);
        let s = sin(angle);
        let base = h * head_dim;
        let x0 = buf_a[base + i];
        let x1 = buf_a[base + i + half_dim];
        buf_a[base + i] = x0 * c - x1 * s;
        buf_a[base + i + half_dim] = x0 * s + x1 * c;
    }

    let total_kv_pairs = n_kv_heads * half_dim;
    if (idx < total_kv_pairs) {
        let h = idx / half_dim;
        let i = idx % half_dim;
        let base_freq = 1.0 / pow(theta, f32(2u * i) / f32(head_dim));
        var freq = base_freq;
        if (use_yarn) {
            let low = floor(f32(half_dim) * log(4096.0 / (32.0 * 6.2831853)) / log(theta));
            let high = ceil(f32(half_dim) * log(4096.0 / (1.0 * 6.2831853)) / log(theta));
            let ramp = clamp((f32(i) - low) / max(high - low, 1e-5), 0.0, 1.0);
            freq = (1.0 - ramp) * base_freq + ramp * (base_freq / 32.0);
        }
        let angle = f32(pos) * freq;
        let c = cos(angle);
        let s = sin(angle);
        let kv_dim = n_kv_heads * head_dim;
        let head_off = h * head_dim;
        let x0 = buf_b[head_off + i];
        let x1 = buf_b[head_off + i + half_dim];
        let k0 = x0 * c - x1 * s;
        let k1 = x0 * s + x1 * c;
        buf_b[head_off + i] = k0;
        buf_b[head_off + i + half_dim] = k1;

        let cache_base = pos * kv_dim + head_off;
        k_cache[cache_base + i] = k0;
        k_cache[cache_base + i + half_dim] = k1;
        v_cache[cache_base + i] = buf_c[head_off + i];
        v_cache[cache_base + i + half_dim] = buf_c[head_off + i + half_dim];
    }
}

// 3. Resident VRAM GQA Attention (1 workgroup per Q-head, online numerically stable softmax)
// op: u0=n_heads, u1=n_kv_heads, u2=head_dim, u32_3=pos, f0=scale, f1=start_t (as f32), pad0=has_sinks
@compute @workgroup_size(64, 1, 1)
fn gqa_attention(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg_id.x;
    let n_heads = op.u0;
    if (h >= n_heads) {
        return;
    }

    let tid = lid.x;
    let n_kv_heads = op.u1;
    let head_dim = op.u2;
    let pos = op.u32_3;
    let scale = op.f0;
    let start_t = u32(op.f1);
    let has_sinks = op.pad0 != 0u;

    let groups = n_heads / n_kv_heads;
    let kv_h = h / groups;
    let kv_dim = n_kv_heads * head_dim;
    let q_base = h * head_dim;

    // Online softmax accumulation per head
    var m_val: f32 = -1e30;
    var l_val: f32 = 0.0;
    if (has_sinks) {
        m_val = buf_c[h];
        l_val = 1.0;
    }

    // Store per-lane output accumulator in registers (head_dim <= 128 -> max 2 dims per lane)
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;

    for (var t: u32 = start_t; t <= pos; t += 1u) {
        let k_base = t * kv_dim + kv_h * head_dim;
        var partial: f32 = 0.0;
        for (var d: u32 = tid; d < head_dim; d += 64u) {
            partial += buf_a[q_base + d] * k_cache[k_base + d];
        }
        wg_scratch[tid] = partial;
        workgroupBarrier();

        for (var s: u32 = 32u; s > 0u; s >>= 1u) {
            if (tid < s) {
                wg_scratch[tid] += wg_scratch[tid + s];
            }
            workgroupBarrier();
        }

        let score = wg_scratch[0] * scale;
        let m_new = max(m_val, score);
        let alpha = exp(m_val - m_new);
        let p = exp(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        if (tid < head_dim) {
            acc0 = acc0 * alpha + p * v_cache[k_base + tid];
        }
        if (tid + 64u < head_dim) {
            acc1 = acc1 * alpha + p * v_cache[k_base + tid + 64u];
        }
        workgroupBarrier();
    }

    let inv_l = 1.0 / max(l_val, 1e-12);
    if (tid < head_dim) {
        buf_b[q_base + tid] = acc0 * inv_l;
    }
    if (tid + 64u < head_dim) {
        buf_b[q_base + tid + 64u] = acc1 * inv_l;
    }
}

// 4. Residual Vector Add: buf_a[i] += buf_b[i]
@compute @workgroup_size(256, 1, 1)
fn vec_add_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < op.u0) {
        buf_a[i] += buf_b[i];
    }
}

