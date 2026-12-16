use crate::backend::{axpy_f32_avx2, dot_f32_avx2, CpuAvx2Backend, VEMBackend};
use half::f16;
use rayon::prelude::*;

pub struct ExpertWeights<B: VEMBackend> {
    pub w_gate: B::Matrix,
    pub b_gate: Option<B::Vector>,
    pub w_up: B::Matrix,
    pub b_up: Option<B::Vector>,
    pub w_down: B::Matrix,
    pub b_down: Option<B::Vector>,
}

pub enum FfnBlock<B: VEMBackend> {
    Dense {
        w_gate: B::Matrix,
        w_up: B::Matrix,
        w_down: B::Matrix,
    },
    MoE {
        w_router: B::Matrix,
        b_router: Option<B::Vector>,
        experts: Vec<ExpertWeights<B>>,
        top_k: usize,
        is_gpt_oss: bool,
    },
}

pub struct TransformerLayer<B: VEMBackend> {
    pub attn_norm: B::Vector,
    pub w_q: B::Matrix,
    pub b_q: Option<B::Vector>,
    pub w_k: B::Matrix,
    pub b_k: Option<B::Vector>,
    pub w_v: B::Matrix,
    pub b_v: Option<B::Vector>,
    pub w_o: B::Matrix,
    pub b_o: Option<B::Vector>,
    pub attn_sinks: Option<B::Vector>,
    pub sliding_window: usize,

    pub ffn_norm: B::Vector,
    pub ffn: FfnBlock<B>,

    // Compact FP16 (u16) KV-cache: cuts KV-cache RAM footprint by 50%
    pub k_cache: Vec<u16>,
    pub v_cache: Vec<u16>,
}

pub struct VEMEngine<B: VEMBackend> {
    pub backend: B,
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
    pub layers: Vec<TransformerLayer<B>>,

    pub h_curr: B::Vector,
    pub h_prev: B::Vector,
    pub norm_buf: B::Vector,
    pub q_buf: B::Vector,
    pub k_buf: B::Vector,
    pub v_buf: B::Vector,
    pub attn_out: B::Vector,
    pub scores_buf: Vec<f32>,
    pub o_proj_buf: B::Vector,
    pub gate_buf: B::Vector,
    pub up_buf: B::Vector,
    pub ffn_out: B::Vector,
    pub expert_out: B::Vector,
}

impl VEMEngine<CpuAvx2Backend> {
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

    fn run_gqa_attention(&mut self, layer_idx: usize, pos: usize) {
        let layer = &mut self.layers[layer_idx];
        let n_heads = self.n_heads;
        let head_dim = self.head_dim;
        let kv_dim = self.n_kv_heads * head_dim;
        let groups = n_heads / self.n_kv_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Store K and V into compact u16 (FP16) cache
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

                // Stack-allocated head scratch buffer (up to head_dim=256)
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
        let mut executed_layers = 0;

        for l in 0..self.layers.len() {
            executed_layers += 1;
            self.h_prev.copy_from_slice(&self.h_curr);

            self.backend.rms_norm(&self.h_curr, &self.layers[l].attn_norm, self.rms_eps, &mut self.norm_buf);
            self.backend.affine_gemv(&self.layers[l].w_q, q_dim, self.d_model, &self.norm_buf, self.layers[l].b_q.as_ref(), &mut self.q_buf);
            self.backend.affine_gemv(&self.layers[l].w_k, kv_dim, self.d_model, &self.norm_buf, self.layers[l].b_k.as_ref(), &mut self.k_buf);
            self.backend.affine_gemv(&self.layers[l].w_v, kv_dim, self.d_model, &self.norm_buf, self.layers[l].b_v.as_ref(), &mut self.v_buf);

            Self::apply_rope(&mut self.q_buf, self.n_heads, self.head_dim, pos, self.rope_theta, self.use_yarn);
            Self::apply_rope(&mut self.k_buf, self.n_kv_heads, self.head_dim, pos, self.rope_theta, self.use_yarn);

            self.run_gqa_attention(l, pos);

            self.backend.affine_gemv(&self.layers[l].w_o, self.d_model, q_dim, &self.attn_out, self.layers[l].b_o.as_ref(), &mut self.o_proj_buf);
            self.backend.add_inplace(&mut self.h_curr, &self.o_proj_buf);

            self.backend.rms_norm(&self.h_curr, &self.layers[l].ffn_norm, self.rms_eps, &mut self.norm_buf);

            match &self.layers[l].ffn {
                FfnBlock::Dense { w_gate, w_up, w_down } => {
                    self.backend.affine_gemv(w_gate, self.d_ff, self.d_model, &self.norm_buf, None, &mut self.gate_buf);
                    self.backend.affine_gemv(w_up, self.d_ff, self.d_model, &self.norm_buf, None, &mut self.up_buf);
                    self.backend.swiglu(&self.gate_buf, &self.up_buf, &mut self.ffn_out);
                    self.backend.affine_gemv(w_down, self.d_model, self.d_ff, &self.ffn_out, None, &mut self.o_proj_buf);
                    self.backend.add_inplace(&mut self.h_curr, &self.o_proj_buf);
                }
                FfnBlock::MoE { w_router, b_router, experts, top_k, is_gpt_oss } => {
                    let num_experts = experts.len();
                    let mut router_logits = vec![0.0f32; num_experts];
                    self.backend.affine_gemv(w_router, num_experts, self.d_model, &self.norm_buf, b_router.as_ref(), &mut router_logits);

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
                        self.backend.affine_gemv(&exp_w.w_gate, self.d_ff, self.d_model, &self.norm_buf, exp_w.b_gate.as_ref(), &mut self.gate_buf);
                        self.backend.affine_gemv(&exp_w.w_up, self.d_ff, self.d_model, &self.norm_buf, exp_w.b_up.as_ref(), &mut self.up_buf);

                        if *is_gpt_oss {
                            for d in 0..self.d_ff {
                                let g = self.gate_buf[d].min(7.0);
                                let u = self.up_buf[d].clamp(-7.0, 7.0);
                                let silu = g / (1.0f32 + (-1.702 * g).exp());
                                self.ffn_out[d] = silu * (u + 1.0);
                            }
                        } else {
                            self.backend.swiglu(&self.gate_buf, &self.up_buf, &mut self.ffn_out);
                        }

                        self.backend.affine_gemv(&exp_w.w_down, self.d_model, self.d_ff, &self.ffn_out, exp_w.b_down.as_ref(), &mut self.expert_out);

                        unsafe { axpy_f32_avx2(weight, &self.expert_out, &mut self.o_proj_buf) };
                    }
                    self.backend.add_inplace(&mut self.h_curr, &self.o_proj_buf);
                }
            }

            if l >= self.min_gate_layer && self.eps_gate > 0.0 {
                if self.backend.relative_diff_norm(&self.h_curr, &self.h_prev) < self.eps_gate {
                    break;
                }
            }
        }

        executed_layers
    }
}

