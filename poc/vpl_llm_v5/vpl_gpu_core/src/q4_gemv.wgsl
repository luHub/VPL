struct Params {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    has_bias: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> matrix_q4: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read> bias_vec: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vec: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let r = wg_id.x;
    if (r >= params.rows) {
        return;
    }

    let tid = local_id.x;
    let row_base = r * params.blocks_per_row * 5u;
    var acc: f32 = 0.0;

    for (var b: u32 = tid; b < params.blocks_per_row; b += 64u) {
        let off = row_base + b * 5u;
        let d = unpack2x16float(matrix_q4[off]).x;
        let x_base = b * 32u;
        var b_sum: f32 = 0.0;

        for (var w_idx: u32 = 0u; w_idx < 4u; w_idx += 1u) {
            let word = matrix_q4[off + 1u + w_idx];
            let byte_off = w_idx * 4u;

            for (var k: u32 = 0u; k < 4u; k += 1u) {
                let byte_val = (word >> (k * 8u)) & 0xFFu;
                let w0 = f32(i32(byte_val & 0x0Fu) - 8);
                let w1 = f32(i32(byte_val >> 4u) - 8);
                let idx0 = x_base + byte_off + k;
                b_sum += w0 * x_vec[idx0] + w1 * x_vec[idx0 + 16u];
            }
        }
        acc += b_sum * d;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        var res = shared_sum[0];
        if (params.has_bias != 0u) {
            res += bias_vec[r];
        }
        out_vec[r] = res;
    }
}

// Fuses SiLU(out_vec[i]) * x_vec[i] in VRAM so Gate+Up+SwiGLU+Down needs zero CPU round-trips
@compute @workgroup_size(256, 1, 1)
fn swiglu_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.rows) {
        return;
    }
    let g = out_vec[i];
    let silu = g / (1.0 + exp(-g));
    out_vec[i] = silu * x_vec[i];
}

