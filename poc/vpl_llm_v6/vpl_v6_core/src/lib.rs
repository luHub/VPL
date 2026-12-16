mod backend;
mod engine;
mod gpu_backend;

use backend::{BlockQ4, CpuAvx2Backend, VEMBackend};
use bytemuck::Zeroable;
use engine::{
    CpuExpertWeights, CpuFfnBlock, CpuTransformerLayer, VEMv6Engine,
};
use gpu_backend::GpuResidentBackend;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

fn bytes_to_aligned_blocks(bytes: &[u8]) -> Vec<BlockQ4> {
    assert_eq!(bytes.len() % std::mem::size_of::<BlockQ4>(), 0);
    let count = bytes.len() / std::mem::size_of::<BlockQ4>();
    let mut blocks = vec![BlockQ4::zeroed(); count];
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            blocks.as_mut_ptr() as *mut u8,
            bytes.len(),
        );
    }
    blocks
}

#[pyclass]
pub struct RustVEMv6Runtime {
    engine: VEMv6Engine,
    max_seq_len: usize,
    vocab_size: usize,
    final_norm: Option<Vec<f32>>,
    lm_head_q4: Option<Vec<BlockQ4>>,
    logits_buf: Vec<f32>,
}

#[pymethods]
impl RustVEMv6Runtime {
    #[new]
    #[pyo3(signature = (d_model, n_heads, n_kv_heads, d_ff, head_dim=0, vocab_size=151936, max_seq_len=2048, rms_eps=1e-6, rope_theta=1000000.0, use_yarn=false, eps_gate=0.0, min_gate_layer=18, num_threads=4, enable_gpu=true))]
    fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        head_dim: usize,
        vocab_size: usize,
        max_seq_len: usize,
        rms_eps: f32,
        rope_theta: f32,
        use_yarn: bool,
        eps_gate: f32,
        min_gate_layer: usize,
        num_threads: usize,
        enable_gpu: bool,
    ) -> PyResult<Self> {
        if num_threads > 0 {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build_global();
        }

        let gpu = if enable_gpu { GpuResidentBackend::new() } else { None };
        let resolved_head_dim = if head_dim > 0 { head_dim } else { d_model / n_heads };
        let q_dim = n_heads * resolved_head_dim;
        let kv_dim = n_kv_heads * resolved_head_dim;

        Ok(Self {
            max_seq_len,
            vocab_size,
            final_norm: None,
            lm_head_q4: None,
            logits_buf: vec![0.0; vocab_size],
            engine: VEMv6Engine {
                cpu: CpuAvx2Backend,
                gpu,
                gpu_layers: Vec::new(),
                cpu_layers: Vec::new(),
                d_model,
                n_heads,
                n_kv_heads,
                head_dim: resolved_head_dim,
                d_ff,
                rms_eps,
                rope_theta,
                use_yarn,
                eps_gate,
                min_gate_layer,
                h_curr: vec![0.0; d_model],
                h_prev: vec![0.0; d_model],
                norm_buf: vec![0.0; d_model],
                q_buf: vec![0.0; q_dim],
                k_buf: vec![0.0; kv_dim],
                v_buf: vec![0.0; kv_dim],
                attn_out: vec![0.0; q_dim],
                scores_buf: vec![0.0; n_heads * max_seq_len],
                o_proj_buf: vec![0.0; d_model],
                gate_buf: vec![0.0; d_ff],
                up_buf: vec![0.0; d_ff],
                ffn_out: vec![0.0; d_ff],
                expert_out: vec![0.0; d_model],
            },
        })
    }

    fn gpu_device_name(&self) -> String {
        match &self.engine.gpu {
            Some(g) => g.device_name.clone(),
            None => "CPU Only (No Vulkan GPU)".to_string(),
        }
    }

    fn set_eps_gate(&mut self, eps_gate: f32) {
        self.engine.eps_gate = eps_gate;
    }

    fn set_lm_head(&mut self, final_norm: PyReadonlyArray1<f32>, lm_head_q4: &[u8]) {
        self.final_norm = Some(final_norm.as_slice().unwrap().to_vec());
        self.lm_head_q4 = Some(bytes_to_aligned_blocks(lm_head_q4));
    }

    #[pyo3(signature = (attn_norm, w_q, w_k, w_v, w_o, ffn_norm, w_gate, w_up, w_down, on_gpu=false, b_q=None, b_k=None, b_v=None, b_o=None, attn_sinks=None, sliding_window=0))]
    fn add_q4_layer(
        &mut self,
        attn_norm: PyReadonlyArray1<f32>,
        w_q: &[u8],
        w_k: &[u8],
        w_v: &[u8],
        w_o: &[u8],
        ffn_norm: PyReadonlyArray1<f32>,
        w_gate: &[u8],
        w_up: &[u8],
        w_down: &[u8],
        on_gpu: bool,
        b_q: Option<PyReadonlyArray1<f32>>,
        b_k: Option<PyReadonlyArray1<f32>>,
        b_v: Option<PyReadonlyArray1<f32>>,
        b_o: Option<PyReadonlyArray1<f32>>,
        attn_sinks: Option<PyReadonlyArray1<f32>>,
        sliding_window: usize,
    ) {
        let d_model = self.engine.d_model;
        let q_dim = self.engine.n_heads * self.engine.head_dim;
        let kv_dim = self.engine.n_kv_heads * self.engine.head_dim;
        let d_ff = self.engine.d_ff;

        if on_gpu {
            if let Some(g) = self.engine.gpu.as_ref() {
                self.engine.gpu_layers.push(g.build_dense_layer(
                    g.upload_f32_vec(attn_norm.as_slice().unwrap()),
                    g.upload_q4_matrix(&bytes_to_aligned_blocks(w_q), q_dim, d_model),
                    b_q.map(|b| g.upload_f32_vec(b.as_slice().unwrap())),
                    g.upload_q4_matrix(&bytes_to_aligned_blocks(w_k), kv_dim, d_model),
                    b_k.map(|b| g.upload_f32_vec(b.as_slice().unwrap())),
                    g.upload_q4_matrix(&bytes_to_aligned_blocks(w_v), kv_dim, d_model),
                    b_v.map(|b| g.upload_f32_vec(b.as_slice().unwrap())),
                    g.upload_q4_matrix(&bytes_to_aligned_blocks(w_o), d_model, q_dim),
                    b_o.map(|b| g.upload_f32_vec(b.as_slice().unwrap())),
                    attn_sinks.map(|s| g.upload_f32_vec(s.as_slice().unwrap())),
                    sliding_window,
                    g.upload_f32_vec(ffn_norm.as_slice().unwrap()),
                    g.upload_q4_matrix(&bytes_to_aligned_blocks(w_gate), d_ff, d_model),
                    g.upload_q4_matrix(&bytes_to_aligned_blocks(w_up), d_ff, d_model),
                    g.upload_q4_matrix(&bytes_to_aligned_blocks(w_down), d_model, d_ff),
                    g.alloc_kv_cache(self.max_seq_len, kv_dim),
                    g.alloc_kv_cache(self.max_seq_len, kv_dim),
                ));
                return;
            }
        }

        self.engine.cpu_layers.push(CpuTransformerLayer {
            attn_norm: attn_norm.as_slice().unwrap().to_vec(),
            w_q: bytes_to_aligned_blocks(w_q),
            b_q: b_q.map(|b| b.as_slice().unwrap().to_vec()),
            w_k: bytes_to_aligned_blocks(w_k),
            b_k: b_k.map(|b| b.as_slice().unwrap().to_vec()),
            w_v: bytes_to_aligned_blocks(w_v),
            b_v: b_v.map(|b| b.as_slice().unwrap().to_vec()),
            w_o: bytes_to_aligned_blocks(w_o),
            b_o: b_o.map(|b| b.as_slice().unwrap().to_vec()),
            attn_sinks: attn_sinks.map(|s| s.as_slice().unwrap().to_vec()),
            sliding_window,
            ffn_norm: ffn_norm.as_slice().unwrap().to_vec(),
            ffn: CpuFfnBlock::Dense {
                w_gate: bytes_to_aligned_blocks(w_gate),
                w_up: bytes_to_aligned_blocks(w_up),
                w_down: bytes_to_aligned_blocks(w_down),
            },
            k_cache: vec![0u16; self.max_seq_len * kv_dim],
            v_cache: vec![0u16; self.max_seq_len * kv_dim],
        });
    }

    #[pyo3(signature = (attn_norm, w_q, w_k, w_v, w_o, ffn_norm, w_router, experts_gate, experts_up, experts_down, top_k=4, is_gpt_oss=false, on_gpu=false, b_q=None, b_k=None, b_v=None, b_o=None, b_router=None, attn_sinks=None, sliding_window=0, experts_gate_bias=None, experts_up_bias=None, experts_down_bias=None))]
    fn add_moe_layer(
        &mut self,
        attn_norm: PyReadonlyArray1<f32>,
        w_q: &[u8],
        w_k: &[u8],
        w_v: &[u8],
        w_o: &[u8],
        ffn_norm: PyReadonlyArray1<f32>,
        w_router: &[u8],
        experts_gate: Vec<Vec<u8>>,
        experts_up: Vec<Vec<u8>>,
        experts_down: Vec<Vec<u8>>,
        top_k: usize,
        is_gpt_oss: bool,
        on_gpu: bool,
        b_q: Option<PyReadonlyArray1<f32>>,
        b_k: Option<PyReadonlyArray1<f32>>,
        b_v: Option<PyReadonlyArray1<f32>>,
        b_o: Option<PyReadonlyArray1<f32>>,
        b_router: Option<PyReadonlyArray1<f32>>,
        attn_sinks: Option<PyReadonlyArray1<f32>>,
        sliding_window: usize,
        experts_gate_bias: Option<Vec<Vec<f32>>>,
        experts_up_bias: Option<Vec<Vec<f32>>>,
        experts_down_bias: Option<Vec<Vec<f32>>>,
    ) {
        let _ = on_gpu;
        let kv_dim = self.engine.n_kv_heads * self.engine.head_dim;
        let num_exp = experts_gate.len();
        let mut experts = Vec::with_capacity(num_exp);

        for i in 0..num_exp {
            experts.push(CpuExpertWeights {
                w_gate: bytes_to_aligned_blocks(&experts_gate[i]),
                b_gate: experts_gate_bias.as_ref().map(|v| v[i].clone()),
                w_up: bytes_to_aligned_blocks(&experts_up[i]),
                b_up: experts_up_bias.as_ref().map(|v| v[i].clone()),
                w_down: bytes_to_aligned_blocks(&experts_down[i]),
                b_down: experts_down_bias.as_ref().map(|v| v[i].clone()),
            });
        }

        self.engine.cpu_layers.push(CpuTransformerLayer {
            attn_norm: attn_norm.as_slice().unwrap().to_vec(),
            w_q: bytes_to_aligned_blocks(w_q),
            b_q: b_q.map(|b| b.as_slice().unwrap().to_vec()),
            w_k: bytes_to_aligned_blocks(w_k),
            b_k: b_k.map(|b| b.as_slice().unwrap().to_vec()),
            w_v: bytes_to_aligned_blocks(w_v),
            b_v: b_v.map(|b| b.as_slice().unwrap().to_vec()),
            w_o: bytes_to_aligned_blocks(w_o),
            b_o: b_o.map(|b| b.as_slice().unwrap().to_vec()),
            attn_sinks: attn_sinks.map(|s| s.as_slice().unwrap().to_vec()),
            sliding_window,
            ffn_norm: ffn_norm.as_slice().unwrap().to_vec(),
            ffn: CpuFfnBlock::MoE {
                w_router: bytes_to_aligned_blocks(w_router),
                b_router: b_router.map(|b| b.as_slice().unwrap().to_vec()),
                experts,
                top_k,
                is_gpt_oss,
            },
            k_cache: vec![0u16; self.max_seq_len * kv_dim],
            v_cache: vec![0u16; self.max_seq_len * kv_dim],
        });
    }

    fn step_no_logits(&mut self, v_in: PyReadonlyArray1<f32>, pos: usize) -> usize {
        self.engine.forward_token(v_in.as_slice().unwrap(), pos)
    }

    fn step_logits<'py>(
        &mut self,
        py: Python<'py>,
        v_in: PyReadonlyArray1<f32>,
        pos: usize,
    ) -> (Bound<'py, PyArray1<f32>>, usize) {
        let executed_layers = self.engine.forward_token(v_in.as_slice().unwrap(), pos);
        let norm_w = self.final_norm.as_ref().expect("set_lm_head must be called first");
        let lm_q4 = self.lm_head_q4.as_ref().expect("set_lm_head must be called first");

        self.engine.cpu.rms_norm(
            &self.engine.h_curr,
            norm_w,
            self.engine.rms_eps,
            &mut self.engine.norm_buf,
        );
        self.engine.cpu.affine_gemv(
            lm_q4,
            self.vocab_size,
            self.engine.d_model,
            &self.engine.norm_buf,
            None,
            &mut self.logits_buf,
        );

        (self.logits_buf.clone().into_pyarray(py), executed_layers)
    }
}

#[pymodule]
fn vpl_v6_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustVEMv6Runtime>()?;
    Ok(())
}

