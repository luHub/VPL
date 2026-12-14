use bytemuck::{Pod, Zeroable};
use half::f16;
use rayon::prelude::*;

/// 32-byte aligned Q4_0 block (32 weights per block = ~0.56 bytes/param)
/// Optimal for Intel i7 AVX2 cache lines today and GPU storage buffers later.
#[repr(C, align(32))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ4 {
    pub scale: u16,     // f16 stored as u16 for Pod compatibility
    pub qs: [u8; 16],   // 32 4-bit nibbles packed into 16 bytes
    pub _pad: [u8; 14], // Pads struct to exact 32-byte alignment
}

/// Hardware-agnostic VEM Backend Trait (Zero-cost static dispatch)
/// Implement `VPLGpuBackend` on this trait later without touching model logic.
pub trait VEMBackend {
    type Matrix;
    type Vector;

    fn affine_gemv(
        &self,
        m: &Self::Matrix,
        rows: usize,
        cols: usize,
        x: &Self::Vector,
        c: Option<&Self::Vector>,
        out: &mut Self::Vector,
    );

    fn rms_norm(&self, x: &Self::Vector, weight: &Self::Vector, eps: f32, out: &mut Self::Vector);
    fn swiglu(&self, gate: &Self::Vector, up: &Self::Vector, out: &mut Self::Vector);
    fn add_inplace(&self, dst: &mut Self::Vector, src: &Self::Vector);

    /// Section 2.4 C(x_t) convergence metric: ||h_curr - h_prev||_2 / ||h_curr||_2
    fn relative_diff_norm(&self, h_curr: &Self::Vector, h_prev: &Self::Vector) -> f32;
}

/// Intel i7 AVX2 + Rayon Multi-Threaded CPU Backend
pub struct CpuAvx2Backend;

impl VEMBackend for CpuAvx2Backend {
    type Matrix = Vec<BlockQ4>;
    type Vector = Vec<f32>;

    fn affine_gemv(
        &self,
        m: &Self::Matrix,
        _rows: usize,
        cols: usize,
        x: &Self::Vector,
        c: Option<&Self::Vector>,
        out: &mut Self::Vector,
    ) {
        let blocks_per_row = cols / 32;
        out.par_iter_mut().enumerate().for_each(|(r, out_val)| {
            let row_blocks = &m[r * blocks_per_row..(r + 1) * blocks_per_row];
            let mut sum = 0.0f32;

            for (b_idx, block) in row_blocks.iter().enumerate() {
                let d = f16::from_bits(block.scale).to_f32();
                let x_slice = &x[b_idx * 32..(b_idx + 1) * 32];
                let mut block_sum = 0.0f32;

                // Auto-vectorizes cleanly to AVX2 FMA instructions
                for i in 0..16 {
                    let byte = block.qs[i];
                    let w0 = ((byte & 0x0F) as i8 - 8) as f32;
                    let w1 = ((byte >> 4) as i8 - 8) as f32;
                    block_sum += w0 * x_slice[i] + w1 * x_slice[i + 16];
                }
                sum += block_sum * d;
            }
            *out_val = match c {
                Some(bias) => sum + bias[r],
                None => sum,
            };
        });
    }

    fn rms_norm(&self, x: &Self::Vector, weight: &Self::Vector, eps: f32, out: &mut Self::Vector) {
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / ((ss / x.len() as f32) + eps).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv_rms * weight[i];
        }
    }

    fn swiglu(&self, gate: &Self::Vector, up: &Self::Vector, out: &mut Self::Vector) {
        for i in 0..out.len() {
            let g = gate[i];
            let silu = g / (1.0f32 + (-g).exp());
            out[i] = silu * up[i];
        }
    }

    fn add_inplace(&self, dst: &mut Self::Vector, src: &Self::Vector) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    }

    fn relative_diff_norm(&self, h_curr: &Self::Vector, h_prev: &Self::Vector) -> f32 {
        let mut diff_sq = 0.0f32;
        let mut norm_sq = 0.0f32;
        for (&curr, &prev) in h_curr.iter().zip(h_prev.iter()) {
            let d = curr - prev;
            diff_sq += d * d;
            norm_sq += curr * curr;
        }
        diff_sq.sqrt() / (norm_sq.sqrt() + 1e-12)
    }
}

