use crate::backend::{CpuAvx2Backend, VEMBackend};

pub struct TransformerLayer<B: VEMBackend> {
    pub attn_norm: B::Vector,
    pub w_q: B::Matrix,
    pub b_q: Option<B::Vector>, // Non-zero in Qwen; None in Mistral/Olmo
    pub w_k: B::Matrix,
    pub b_k: Option<B::Vector>,
    pub w_v: B::Matrix,
    pub b_v: Option<B::Vector>,
    pub w_o: B::Matrix,

    pub ffn_norm: B::Vector,
    pub w_gate: B::Matrix,
    pub w_up: B::Matrix,
    pub w_down: B::Matrix,

    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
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
    pub eps_gate: f32,
    pub min_gate_layer: usize,
    pub layers: Vec<TransformerLayer<B>>,

    // Reusable zero-allocation scratch buffers
    pub h_curr: B::Vector,
    pub h_prev: B::Vector,
    pub norm_buf: B::Vector,
    pub q_buf: B::Vector,
    pub k_buf: B::Vector,
    pub v_buf: B::Vector,
    pub attn_out: B::Vector,
    pub o_proj_buf: B::Vector,
    pub gate_buf: B::Vector,
    pub up_buf: B::Vector,
    pub ffn_out: B::Vector,
}

impl VEMEngine<CpuAvx2Backend> {
    fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
        let half_dim = head_dim / 2;
        for h in 0..n_heads {
            let head = &mut vec[h * head_dim..(h + 1) * head_dim];
            for i in 0..half_dim {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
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
        let kv_dim = self.n_kv_heads * self.head_dim;
        let groups = self.n_heads / self.n_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        let cache_offset = pos * kv_dim;
        layer.k_cache[cache_offset..cache_offset + kv_dim].copy_from_slice(&self.k_buf);
        layer.v_cache[cache_offset..cache_offset + kv_dim].copy_from_slice(&self.v_buf);

        self.attn_out.fill(0.0);
        let mut scores = vec![0.0f32; pos + 1];

        for h in 0..self.n_heads {
            let kv_h = h / groups;
            let q_head = &self.q_buf[h * self.head_dim..(h + 1) * self.head_dim];

            let mut max_score = f32::NEG_INFINITY;
            for t in 0..=pos {
                let k_off = t * kv_dim + kv_h * self.head_dim;
                let k_head = &layer.k_cache[k_off..k_off + self.head_dim];
                let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(&q, &k)| q * k).sum();
                let s = dot * scale;
                scores[t] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for t in 0..=pos {
                let e = (scores[t] - max_score).exp();
                scores[t] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0f32 / sum_exp;

            let out_head = &mut self.attn_out[h * self.head_dim..(h + 1) * self.head_dim];
            for t in 0..=pos {
                let weight = scores[t] * inv_sum;
                let v_off = t * kv_dim + kv_h * self.head_dim;
                let v_head = &layer.v_cache[v_off..v_off + self.head_dim];
                for d in 0..self.head_dim {
                    out_head[d] += weight * v_head[d];
                }
            }
        }
    }

    pub fn forward_token(&mut self, v_in: &[f32], pos: usize) -> &[f32] {
        self.h_curr.copy_from_slice(v_in);
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;

        for l in 0..self.layers.len() {
            self.h_prev.copy_from_slice(&self.h_curr);

            // 1. Attention Sub-block
            self.backend.rms_norm(&self.h_curr, &self.layers[l].attn_norm, self.rms_eps, &mut self.norm_buf);
            self.backend.affine_gemv(&self.layers[l].w_q, q_dim, self.d_model, &self.norm_buf, self.layers[l].b_q.as_ref(), &mut self.q_buf);
            self.backend.affine_gemv(&self.layers[l].w_k, kv_dim, self.d_model, &self.norm_buf, self.layers[l].b_k.as_ref(), &mut self.k_buf);
            self.backend.affine_gemv(&self.layers[l].w_v, kv_dim, self.d_model, &self.norm_buf, self.layers[l].b_v.as_ref(), &mut self.v_buf);

            Self::apply_rope(&mut self.q_buf, self.n_heads, self.head_dim, pos, self.rope_theta);
            Self::apply_rope(&mut self.k_buf, self.n_kv_heads, self.head_dim, pos, self.rope_theta);

            self.run_gqa_attention(l, pos);

            self.backend.affine_gemv(&self.layers[l].w_o, self.d_model, q_dim, &self.attn_out, None, &mut self.o_proj_buf);
            self.backend.add_inplace(&mut self.h_curr, &self.o_proj_buf);

            // 2. SwiGLU MLP Sub-block
            self.backend.rms_norm(&self.h_curr, &self.layers[l].ffn_norm, self.rms_eps, &mut self.norm_buf);
            self.backend.affine_gemv(&self.layers[l].w_gate, self.d_ff, self.d_model, &self.norm_buf, None, &mut self.gate_buf);
            self.backend.affine_gemv(&self.layers[l].w_up, self.d_ff, self.d_model, &self.norm_buf, None, &mut self.up_buf);
            self.backend.swiglu(&self.gate_buf, &self.up_buf, &mut self.ffn_out);
            self.backend.affine_gemv(&self.layers[l].w_down, self.d_model, self.d_ff, &self.ffn_out, None, &mut self.o_proj_buf);
            self.backend.add_inplace(&mut self.h_curr, &self.o_proj_buf);

            // 3. Section 2.4 C(x_t) Dynamic Condition Gating
            if l >= self.min_gate_layer && self.eps_gate > 0.0 {
                if self.backend.relative_diff_norm(&self.h_curr, &self.h_prev) < self.eps_gate {
                    break;
                }
            }
        }

        &self.h_curr
    }
}
