struct Params {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    has_bias: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> matrix_q4: array<u32>; // 5 u32s per 32-element block
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read> bias_vec: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vec: array<f32>;

// 32 blocks * 32 floats = 1024 floats (4 KB shared memory per workgroup)
var<workgroup> shared_x: array<f32, 1024>;
// 4 warps * 32 lanes = 128 floats for warp tree reduction
var<workgroup> warp_sum: array<f32, 128>;

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;         // 0..31 (one thread per Q4 block in a 32-block tile)
    let warp_id = lid.y;      // 0..3  (4 output rows computed per workgroup)
    let flat_tid = warp_id * 32u + lane; // 0..127
    let r = wg_id.x * 4u + warp_id;
    let valid_row = r < params.rows;
    let row_base = r * params.blocks_per_row * 5u;

    var acc: f32 = 0.0;

    // Tile across blocks in chunks of 32 blocks (1,024 elements)
    for (var b_tile: u32 = 0u; b_tile < params.blocks_per_row; b_tile += 32u) {
        let tile_blocks = min(32u, params.blocks_per_row - b_tile);
        let tile_elems = tile_blocks * 32u;
        let x_tile_base = b_tile * 32u;

        // Cooperatively cache x_vec tile into fast workgroup shared memory (128 threads)
        for (var i: u32 = flat_tid; i < tile_elems; i += 128u) {
            shared_x[i] = x_vec[x_tile_base + i];
        }
        workgroupBarrier();

        if (valid_row && lane < tile_blocks) {
            let b = b_tile + lane;
            let off = row_base + b * 5u;
            let d = unpack2x16float(matrix_q4[off]).x;
            let sx_base = lane * 32u;
            var b_sum: f32 = 0.0;

            for (var w_idx: u32 = 0u; w_idx < 4u; w_idx += 1u) {
                let word = matrix_q4[off + 1u + w_idx];
                let byte_off = w_idx * 4u;

                let b0 = word & 0xFFu;
                let b1 = (word >> 8u) & 0xFFu;
                let b2 = (word >> 16u) & 0xFFu;
                let b3 = (word >> 24u) & 0xFFu;

                let idx0 = sx_base + byte_off;
                b_sum += f32(i32(b0 & 0x0Fu) - 8) * shared_x[idx0 + 0u]
                       + f32(i32(b0 >> 4u) - 8)   * shared_x[idx0 + 16u]
                       + f32(i32(b1 & 0x0Fu) - 8) * shared_x[idx0 + 1u]
                       + f32(i32(b1 >> 4u) - 8)   * shared_x[idx0 + 17u]
                       + f32(i32(b2 & 0x0Fu) - 8) * shared_x[idx0 + 2u]
                       + f32(i32(b2 >> 4u) - 8)   * shared_x[idx0 + 18u]
                       + f32(i32(b3 & 0x0Fu) - 8) * shared_x[idx0 + 3u]
                       + f32(i32(b3 >> 4u) - 8)   * shared_x[idx0 + 19u];
            }
            acc += b_sum * d;
        }
        workgroupBarrier();
    }

    // Intra-warp reduction across the 32 lanes for each of the 4 rows
    warp_sum[flat_tid] = acc;
    workgroupBarrier();

    let w_base = warp_id * 32u;
    for (var stride: u32 = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            warp_sum[w_base + lane] += warp_sum[w_base + lane + stride];
        }
        workgroupBarrier();
    }

    if (valid_row && lane == 0u) {
        var res = warp_sum[w_base];
        if (params.has_bias != 0u) {
            res += bias_vec[r];
        }
        out_vec[r] = res;
    }
}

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

