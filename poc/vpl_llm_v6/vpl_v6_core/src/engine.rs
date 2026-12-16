use crate::backend::{axpy_f32_avx2, dot_f32_avx2, BlockQ4, CpuAvx2Backend, VEMBackend};
use crate::gpu_backend::{GpuDenseLayer, GpuResidentBackend};
use half::f16;
use rayon::prelude::*;

pub struct CpuExpertWeights {
    pub w_gate: Vec<BlockQ4>,
    pub b_gate: Option<Vec<f32>>,
    pub w_up: Vec<BlockQ4>,
    pub b_up: Option<Vec<f32>>,
    pub w_down: Vec<BlockQ4>,
    pub b_down: Option<Vec<f32>>,
}

pub enum CpuFfnBlock {
    Dense {
        w_gate: Vec<BlockQ4>,
        w_up: Vec<BlockQ4>,
        w_down: Vec<BlockQ4>,
    },
    MoE {
        w_router: Vec<BlockQ4>,
        b_router: Option<Vec<f32>>,
        experts: Vec<CpuExpertWeights>,
        top_k: usize,
        is_gpt_oss: bool,
    },
}

pub struct CpuTransformerLayer {
    pub attn_norm: Vec<f32>,
    pub w_q: Vec<BlockQ4>,
    pub b_q: Option<Vec<f32>>,
    pub w_k: Vec<BlockQ4>,
    pub b_k: Option<Vec<f32>>,
    pub w_v: Vec<BlockQ4>,
    pub b_v: Option<Vec<f32>>,
    pub w_o: Vec<BlockQ4>,
    pub b_o: Option<Vec<f32>>,
    pub attn_sinks: Option<Vec<f32>>,
    pub sliding_window: usize,

    pub ffn_norm: Vec<f32>,
    pub ffn: CpuFfnBlock,

    pub k_cache: Vec<u16>,
    pub v_cache: Vec<u16>,
}

pub struct VEMv6Engine {
    pub cpu: CpuAvx2Backend,
    pub gpu: Option<GpuResidentBackend>,
    pub gpu_layers: Vec<GpuDenseLayer>,
    pub cpu_layers: Vec<CpuTransformerLayer>,

    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub use_yarn: bool,
    pub eps_gate: f32,
    pub min_gate_layer: usize,

    pub h_curr: Vec<f32>,
    pub h_prev: Vec<f32>,
    pub norm_buf: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub scores_buf: Vec<f32>,
    pub o_proj_buf: Vec<f32>,
    pub gate_buf: Vec<f32>,
    pub up_buf: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub expert_out: Vec<f32>,
}

impl VEMv6Engine {
    fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32, use_yarn: bool) {
        let half_dim = head_dim / 2;
        for h in 0..n_heads {
            let head = &mut vec[h * head_dim..(h + 1) * head_dim];
            for i in 0..half_dim {
                let base_freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
                let freq = if use_yarn {
                    let low = (half_dim as f32 * (4096.0 / (32.0 * 2.0 * std::f32::consts::PI)).ln() / theta.ln()).floor();
                    let high = (half_dim as f32 * (4096.0 / (1.0 * 2.0 * std::f32::consts::PI)).ln() / theta.ln()).ceil();
                    let ramp = ((i as f32 - low) / (high - low).max(1e-5)).clamp(0.0, 1.0);
                    let interp = base_freq / 32.0;
                    (1.0 - ramp) * base_freq + ramp * interp
                } else {
                    base_freq
                };

                let angle = (pos as f32) * freq;
                let (sin, cos) = angle.sin_cos();
                let x0 = head[i];
                let x1 = head[i + half_dim];
                head[i] = x0 * cos - x1 * sin;
                head[i + half_dim] = x0 * sin + x1 * cos;
            }
        }
    }

    fn run_cpu_gqa(&mut self, layer_idx: usize, pos: usize) {
        let layer = &mut self.cpu_layers[layer_idx];
        let n_heads = self.n_heads;
        let head_dim = self.head_dim;
        let kv_dim = self.n_kv_heads * head_dim;
        let groups = n_heads / self.n_kv_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let cache_offset = pos * kv_dim;
        for d in 0..kv_dim {
            layer.k_cache[cache_offset + d] = f16::from_f32(self.k_buf[d]).to_bits();
            layer.v_cache[cache_offset + d] = f16::from_f32(self.v_buf[d]).to_bits();
        }

        let start_t = if layer.sliding_window > 0 {
            (pos + 1).saturating_sub(layer.sliding_window)
        } else {
            0
        };

        let max_seq = self.scores_buf.len() / n_heads;
        let q_buf = &self.q_buf;
        let k_cache = &layer.k_cache;
        let v_cache = &layer.v_cache;
        let attn_sinks = layer.attn_sinks.as_deref();

        self.attn_out
            .par_chunks_mut(head_dim)
            .zip(self.scores_buf.par_chunks_mut(max_seq))
            .enumerate()
            .for_each(|(h, (out_head, scores))| {
                out_head.fill(0.0);
                let kv_h = h / groups;
                let q_head = &q_buf[h * head_dim..(h + 1) * head_dim];

                let mut kv_head_f32 = [0.0f32; 256];
                let kv_slice = &mut kv_head_f32[..head_dim];

                let mut max_score = f32::NEG_INFINITY;
                for t in start_t..=pos {
                    let k_off = t * kv_dim + kv_h * head_dim;
                    for d in 0..head_dim {
                        kv_slice[d] = f16::from_bits(k_cache[k_off + d]).to_f32();
                    }
                    let dot = unsafe { dot_f32_avx2(q_head, kv_slice) };
                    let s = dot * scale;
                    scores[t] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                let sink_val = attn_sinks.map(|s| s[h]);
                if let Some(sv) = sink_val {
                    if sv > max_score {
                        max_score = sv;
                    }
                }

                let mut sum_exp = sink_val.map(|sv| (sv - max_score).exp()).unwrap_or(0.0);
                for t in start_t..=pos {
                    let e = (scores[t] - max_score).exp();
                    scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;

                for t in start_t..=pos {
                    let weight = scores[t] * inv_sum;
                    let v_off = t * kv_dim + kv_h * head_dim;
                    for d in 0..head_dim {
                        kv_slice[d] = f16::from_bits(v_cache[v_off + d]).to_f32();
                    }
                    unsafe { axpy_f32_avx2(weight, kv_slice, out_head) };
                }
            });
    }
    pub fn forward_token(&mut self, v_in: &[f32], pos: usize) -> usize {
        self.h_curr.copy_from_slice(v_in);
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let mut executed_layers = self.gpu_layers.len();

        // 1. Execute ALL GPU-offloaded layers resident in GTX 980M VRAM (1 single PCIe sync!)
        if let Some(g) = self.gpu.as_ref() {
            if !self.gpu_layers.is_empty() {
                g.run_resident_dense_layers(
                    &self.gpu_layers,
                    &mut self.h_curr,
                    pos,
                    self.d_model,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.d_ff,
                    self.rms_eps,
                    self.rope_theta,
                    self.use_yarn,
                );
            }
        }

        // 2. Seamlessly continue remaining layers on AVX2 + FMA CPU
        let gpu_offset = self.gpu_layers.len();
        for l in 0..self.cpu_layers.len() {
            let global_l = gpu_offset + l;
            executed_layers += 1;
            self.h_prev.copy_from_slice(&self.h_curr);

            self.cpu.rms_norm(&self.h_curr, &self.cpu_layers[l].attn_norm, self.rms_eps, &mut self.norm_buf);
            self.cpu.affine_gemv(&self.cpu_layers[l].w_q, q_dim, self.d_model, &self.norm_buf, self.cpu_layers[l].b_q.as_ref(), &mut self.q_buf);
            self.cpu.affine_gemv(&self.cpu_layers[l].w_k, kv_dim, self.d_model, &self.norm_buf, self.cpu_layers[l].b_k.as_ref(), &mut self.k_buf);
            self.cpu.affine_gemv(&self.cpu_layers[l].w_v, kv_dim, self.d_model, &self.norm_buf, self.cpu_layers[l].b_v.as_ref(), &mut self.v_buf);

            Self::apply_rope(&mut self.q_buf, self.n_heads, self.head_dim, pos, self.rope_theta, self.use_yarn);
            Self::apply_rope(&mut self.k_buf, self.n_kv_heads, self.head_dim, pos, self.rope_theta, self.use_yarn);

            self.run_cpu_gqa(l, pos);

            self.cpu.affine_gemv(&self.cpu_layers[l].w_o, self.d_model, q_dim, &self.attn_out, self.cpu_layers[l].b_o.as_ref(), &mut self.o_proj_buf);
            self.cpu.add_inplace(&mut self.h_curr, &self.o_proj_buf);

            self.cpu.rms_norm(&self.h_curr, &self.cpu_layers[l].ffn_norm, self.rms_eps, &mut self.norm_buf);

            match &self.cpu_layers[l].ffn {
                CpuFfnBlock::Dense { w_gate, w_up, w_down } => {
                    self.cpu.affine_gemv(w_gate, self.d_ff, self.d_model, &self.norm_buf, None, &mut self.gate_buf);
                    self.cpu.affine_gemv(w_up, self.d_ff, self.d_model, &self.norm_buf, None, &mut self.up_buf);
                    self.cpu.swiglu(&self.gate_buf, &self.up_buf, &mut self.ffn_out);
                    self.cpu.affine_gemv(w_down, self.d_model, self.d_ff, &self.ffn_out, None, &mut self.o_proj_buf);
                    self.cpu.add_inplace(&mut self.h_curr, &self.o_proj_buf);
                }
                CpuFfnBlock::MoE { w_router, b_router, experts, top_k, is_gpt_oss } => {
                    let num_experts = experts.len();
                    let mut router_logits = vec![0.0f32; num_experts];
                    self.cpu.affine_gemv(w_router, num_experts, self.d_model, &self.norm_buf, b_router.as_ref(), &mut router_logits);

                    let mut indexed: Vec<(usize, f32)> = router_logits.into_iter().enumerate().collect();
                    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    let top = &indexed[..(*top_k).min(num_experts)];

                    let max_l = top[0].1;
                    let exps: Vec<f32> = top.iter().map(|&(_, l_val)| (l_val - max_l).exp()).collect();
                    let sum_exp: f32 = exps.iter().sum();

                    self.o_proj_buf.fill(0.0);
                    for (&(exp_idx, _), &e_val) in top.iter().zip(exps.iter()) {
                        let weight = e_val / sum_exp;
                        let exp_w = &experts[exp_idx];
                        self.cpu.affine_gemv(&exp_w.w_gate, self.d_ff, self.d_model, &self.norm_buf, exp_w.b_gate.as_ref(), &mut self.gate_buf);
                        self.cpu.affine_gemv(&exp_w.w_up, self.d_ff, self.d_model, &self.norm_buf, exp_w.b_up.as_ref(), &mut self.up_buf);

                        if *is_gpt_oss {
                            for d in 0..self.d_ff {
                                let g = self.gate_buf[d].min(7.0);
                                let u = self.up_buf[d].clamp(-7.0, 7.0);
                                let silu = g / (1.0f32 + (-1.702 * g).exp());
                                self.ffn_out[d] = silu * (u + 1.0);
                            }
                        } else {
                            self.cpu.swiglu(&self.gate_buf, &self.up_buf, &mut self.ffn_out);
                        }

                        self.cpu.affine_gemv(&exp_w.w_down, self.d_model, self.d_ff, &self.ffn_out, exp_w.b_down.as_ref(), &mut self.expert_out);
                        unsafe { axpy_f32_avx2(weight, &self.expert_out, &mut self.o_proj_buf) };
                    }
                    self.cpu.add_inplace(&mut self.h_curr, &self.o_proj_buf);
                }
            }

            if global_l >= self.min_gate_layer && self.eps_gate > 0.0 {
                if self.cpu.relative_diff_norm(&self.h_curr, &self.h_prev) < self.eps_gate {
                    break;
                }
            }
        }

        executed_layers
    }
}
            
