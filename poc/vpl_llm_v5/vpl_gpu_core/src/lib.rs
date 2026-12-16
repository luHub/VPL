mod backend;
mod engine;
mod gpu_backend;

use backend::{BlockQ4, CpuAvx2Backend};
use bytemuck::Zeroable;
use engine::{
    HybridExpertWeights, HybridFfnBlock, LinearWeight, TransformerLayer, VEMHybridEngine,
};
use gpu_backend::GpuWgpuBackend;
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

fn build_linear_weight(
    gpu: Option<&GpuWgpuBackend>,
    to_gpu: bool,
    w_bytes: &[u8],
    rows: usize,
    cols: usize,
    bias: Option<&[f32]>,
) -> LinearWeight {
    let blocks = bytes_to_aligned_blocks(w_bytes);
    if to_gpu {
        if let Some(g) = gpu {
            let gpu_mat = g.upload_q4_matrix(&blocks, rows, cols);
            let gpu_bias = bias.map(|b| g.upload_f32_vec(b));
            return LinearWeight::Gpu {
                w: gpu_mat,
                b: gpu_bias,
            };
        }
    }
    LinearWeight::Cpu {
        w: blocks,
        b: bias.map(|b| b.to_vec()),
    }
}

#[pyclass]
pub struct RustVEMHybridRuntime {
    engine: VEMHybridEngine,
    max_seq_len: usize,
    vocab_size: usize,
    final_norm: Option<Vec<f32>>,
    lm_head_q4: Option<Vec<BlockQ4>>,
    logits_buf: Vec<f32>,
}

#[pymethods]
impl RustVEMHybridRuntime {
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

        let gpu = if enable_gpu { GpuWgpuBackend::new() } else { None };
        let resolved_head_dim = if head_dim > 0 { head_dim } else { d_model / n_heads };
        let q_dim = n_heads * resolved_head_dim;
        let kv_dim = n_kv_heads * resolved_head_dim;

        Ok(Self {
            max_seq_len,
            vocab_size,
            final_norm: None,
            lm_head_q4: None,
            logits_buf: vec![0.0; vocab_size],
            engine: VEMHybridEngine {
                cpu: CpuAvx2Backend,
                gpu,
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
                layers: Vec::new(),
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
        let gpu_ref = self.engine.gpu.as_ref();
        let use_gpu = on_gpu && gpu_ref.is_some();

        self.engine.layers.push(TransformerLayer {
            on_gpu: use_gpu,
            attn_norm: attn_norm.as_slice().unwrap().to_vec(),
            q_proj: build_linear_weight(gpu_ref, use_gpu, w_q, q_dim, d_model, b_q.as_ref().map(|b| b.as_slice().unwrap())),
            k_proj: build_linear_weight(gpu_ref, use_gpu, w_k, kv_dim, d_model, b_k.as_ref().map(|b| b.as_slice().unwrap())),
            v_proj: build_linear_weight(gpu_ref, use_gpu, w_v, kv_dim, d_model, b_v.as_ref().map(|b| b.as_slice().unwrap())),
            o_proj: build_linear_weight(gpu_ref, use_gpu, w_o, d_model, q_dim, b_o.as_ref().map(|b| b.as_slice().unwrap())),
            attn_sinks: attn_sinks.map(|s| s.as_slice().unwrap().to_vec()),
            sliding_window,
            ffn_norm: ffn_norm.as_slice().unwrap().to_vec(),
            ffn: HybridFfnBlock::Dense {
                gate: build_linear_weight(gpu_ref, use_gpu, w_gate, d_ff, d_model, None),
                up: build_linear_weight(gpu_ref, use_gpu, w_up, d_ff, d_model, None),
                down: build_linear_weight(gpu_ref, use_gpu, w_down, d_model, d_ff, None),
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
        let d_model = self.engine.d_model;
        let q_dim = self.engine.n_heads * self.engine.head_dim;
        let kv_dim = self.engine.n_kv_heads * self.engine.head_dim;
        let d_ff = self.engine.d_ff;
        let num_exp = experts_gate.len();
        let gpu_ref = self.engine.gpu.as_ref();
        let use_gpu = on_gpu && gpu_ref.is_some();

        let mut experts = Vec::with_capacity(num_exp);
        for i in 0..num_exp {
            experts.push(HybridExpertWeights {
                gate: build_linear_weight(
                    gpu_ref,
                    use_gpu,
                    &experts_gate[i],
                    d_ff,
                    d_model,
                    experts_gate_bias.as_ref().map(|v| v[i].as_slice()),
                ),
                up: build_linear_weight(
                    gpu_ref,
                    use_gpu,
                    &experts_up[i],
                    d_ff,
                    d_model,
                    experts_up_bias.as_ref().map(|v| v[i].as_slice()),
                ),
                down: build_linear_weight(
                    gpu_ref,
                    use_gpu,
                    &experts_down[i],
                    d_model,
                    d_ff,
                    experts_down_bias.as_ref().map(|v| v[i].as_slice()),
                ),
            });
        }

        self.engine.layers.push(TransformerLayer {
            on_gpu: use_gpu,
            attn_norm: attn_norm.as_slice().unwrap().to_vec(),
            q_proj: build_linear_weight(gpu_ref, use_gpu, w_q, q_dim, d_model, b_q.as_ref().map(|b| b.as_slice().unwrap())),
            k_proj: build_linear_weight(gpu_ref, use_gpu, w_k, kv_dim, d_model, b_k.as_ref().map(|b| b.as_slice().unwrap())),
            v_proj: build_linear_weight(gpu_ref, use_gpu, w_v, kv_dim, d_model, b_v.as_ref().map(|b| b.as_slice().unwrap())),
            o_proj: build_linear_weight(gpu_ref, use_gpu, w_o, d_model, q_dim, b_o.as_ref().map(|b| b.as_slice().unwrap())),
            attn_sinks: attn_sinks.map(|s| s.as_slice().unwrap().to_vec()),
            sliding_window,
            ffn_norm: ffn_norm.as_slice().unwrap().to_vec(),
            ffn: HybridFfnBlock::MoE {
                router: build_linear_weight(
                    gpu_ref,
                    use_gpu,
                    w_router,
                    num_exp,
                    d_model,
                    b_router.as_ref().map(|b| b.as_slice().unwrap()),
                ),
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

        use crate::backend::VEMBackend;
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
fn vpl_gpu_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustVEMHybridRuntime>()?;
    Ok(())
}

