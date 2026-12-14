mod backend;
mod engine;

use backend::{BlockQ4, CpuAvx2Backend};
use engine::{TransformerLayer, VEMEngine};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

#[pyclass]
pub struct RustVEMRuntime {
    engine: VEMEngine<CpuAvx2Backend>,
    max_seq_len: usize,
}

#[pymethods]
impl RustVEMRuntime {
    #[new]
    #[pyo3(signature = (d_model, n_heads, n_kv_heads, d_ff, max_seq_len=8192, rms_eps=1e-6, rope_theta=1000000.0, eps_gate=0.0, min_gate_layer=6, num_threads=0))]
    fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        max_seq_len: usize,
        rms_eps: f32,
        rope_theta: f32,
        eps_gate: f32,
        min_gate_layer: usize,
        num_threads: usize,
    ) -> PyResult<Self> {
        if num_threads > 0 {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build_global();
        }

        let head_dim = d_model / n_heads;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        Ok(Self {
            max_seq_len,
            engine: VEMEngine {
                backend: CpuAvx2Backend,
                d_model,
                n_heads,
                n_kv_heads,
                head_dim,
                d_ff,
                rms_eps,
                rope_theta,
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
                o_proj_buf: vec![0.0; d_model],
                gate_buf: vec![0.0; d_ff],
                up_buf: vec![0.0; d_ff],
                ffn_out: vec![0.0; d_ff],
            },
        })
    }

    #[pyo3(signature = (attn_norm, w_q, w_k, w_v, w_o, ffn_norm, w_gate, w_up, w_down, b_q=None, b_k=None, b_v=None))]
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
        b_q: Option<PyReadonlyArray1<f32>>,
        b_k: Option<PyReadonlyArray1<f32>>,
        b_v: Option<PyReadonlyArray1<f32>>,
    ) {
        let kv_dim = self.engine.n_kv_heads * self.engine.head_dim;
        let cast_blocks = |bytes: &[u8]| -> Vec<BlockQ4> {
            bytemuck::cast_slice::<u8, BlockQ4>(bytes).to_vec()
        };

        self.engine.layers.push(TransformerLayer {
            attn_norm: attn_norm.as_slice().unwrap().to_vec(),
            w_q: cast_blocks(w_q),
            b_q: b_q.map(|b| b.as_slice().unwrap().to_vec()),
            w_k: cast_blocks(w_k),
            b_k: b_k.map(|b| b.as_slice().unwrap().to_vec()),
            w_v: cast_blocks(w_v),
            b_v: b_v.map(|b| b.as_slice().unwrap().to_vec()),
            w_o: cast_blocks(w_o),
            ffn_norm: ffn_norm.as_slice().unwrap().to_vec(),
            w_gate: cast_blocks(w_gate),
            w_up: cast_blocks(w_up),
            w_down: cast_blocks(w_down),
            k_cache: vec![0.0; self.max_seq_len * kv_dim],
            v_cache: vec![0.0; self.max_seq_len * kv_dim],
        });
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        v_in: PyReadonlyArray1<f32>,
        pos: usize,
    ) -> Bound<'py, PyArray1<f32>> {
        let out = self.engine.forward_token(v_in.as_slice().unwrap(), pos);
        out.to_vec().into_pyarray_bound(py)
    }
}

#[pymodule]
fn vpl_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustVEMRuntime>()?;
    Ok(())
}
