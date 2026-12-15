use bytemuck::{Pod, Zeroable};
use half::f16;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compact 18-byte Q4_0 block (32 weights per block = 0.5625 bytes/param)
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockQ4 {
    pub scale: u16,
    pub qs: [u8; 16],
}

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
    fn relative_diff_norm(&self, h_curr: &Self::Vector, h_prev: &Self::Vector) -> f32;
}

pub struct CpuAvx2Backend;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;

    while i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }

    let hi128 = _mm256_extractf128_ps(acc, 1);
    let lo128 = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while i < len {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn axpy_f32_avx2(weight: f32, v: &[f32], out: &mut [f32]) {
    let len = out.len();
    let vw = _mm256_set1_ps(weight);
    let mut i = 0;

    while i + 8 <= len {
        let vv = _mm256_loadu_ps(v.as_ptr().add(i));
        let vo = _mm256_loadu_ps(out.as_ptr().add(i));
        let res = _mm256_fmadd_ps(vw, vv, vo);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        i += 8;
    }

    while i < len {
        out[i] += weight * v[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_row_q4_avx2(row_blocks: &[BlockQ4], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask_lo = _mm256_set1_epi32(0x0F);
    let offset_8 = _mm256_set1_epi32(8);

    for (b_idx, block) in row_blocks.iter().enumerate() {
        let scale_bits = std::ptr::addr_of!(block.scale).read_unaligned();
        let d = _mm256_set1_ps(f16::from_bits(scale_bits).to_f32());
        let x_ptr = x.as_ptr().add(b_idx * 32);

        let qs_ptr = std::ptr::addr_of!(block.qs) as *const __m128i;
        let raw_128 = _mm_loadu_si128(qs_ptr);
        let bytes_lo8 = _mm256_cvtepu8_epi32(raw_128);
        let bytes_hi8 = _mm256_cvtepu8_epi32(_mm_srli_si128(raw_128, 8));

        let w0_lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(bytes_lo8, mask_lo), offset_8));
        let w0_hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(bytes_hi8, mask_lo), offset_8));

        let w1_lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bytes_lo8, 4), offset_8));
        let w1_hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bytes_hi8, 4), offset_8));

        let mut b_acc = _mm256_mul_ps(w0_lo, _mm256_loadu_ps(x_ptr));
        b_acc = _mm256_fmadd_ps(w0_hi, _mm256_loadu_ps(x_ptr.add(8)), b_acc);
        b_acc = _mm256_fmadd_ps(w1_lo, _mm256_loadu_ps(x_ptr.add(16)), b_acc);
        b_acc = _mm256_fmadd_ps(w1_hi, _mm256_loadu_ps(x_ptr.add(24)), b_acc);

        acc = _mm256_fmadd_ps(b_acc, d, acc);
    }

    let hi128 = _mm256_extractf128_ps(acc, 1);
    let lo128 = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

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
        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_row = chunk_idx * 64;
                for (offset, out_val) in out_chunk.iter_mut().enumerate() {
                    let r = start_row + offset;
                    let row_blocks = &m[r * blocks_per_row..(r + 1) * blocks_per_row];

                    let sum = unsafe { dot_row_q4_avx2(row_blocks, x) };
                    *out_val = match c {
                        Some(bias) => sum + bias[r],
                        None => sum,
                    };
                }
            });
    }

    fn rms_norm(&self, x: &Self::Vector, weight: &Self::Vector, eps: f32, out: &mut Self::Vector) {
        let ss = unsafe { dot_f32_avx2(x, x) };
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
        unsafe { axpy_f32_avx2(1.0, src, dst) };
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

