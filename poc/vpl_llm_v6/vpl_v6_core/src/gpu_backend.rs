use crate::backend::BlockQ4;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GemvParams {
    pub rows: u32,
    pub cols: u32,
    pub blocks_per_row: u32,
    pub has_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct OpParams {
    pub u0: u32,
    pub u1: u32,
    pub u2: u32,
    pub u32_3: u32,
    pub f0: f32,
    pub f1: f32,
    pub pad0: u32,
    pub pad1: u32,
}

pub struct GpuMatrixQ4 {
    pub buffer: wgpu::Buffer,
    pub rows: usize,
    pub cols: usize,
}

pub struct GpuDenseLayer {
    pub has_bq: bool,
    pub has_bk: bool,
    pub has_bv: bool,
    pub has_bo: bool,
    pub has_sinks: bool,
    pub sliding_window: usize,
    // Pre-cached BindGroups (zero per-token Vulkan descriptor allocations!)
    pub bg_rn1: wgpu::BindGroup,
    pub bg_q: wgpu::BindGroup,
    pub bg_k: wgpu::BindGroup,
    pub bg_v: wgpu::BindGroup,
    pub bg_rope: wgpu::BindGroup,
    pub bg_attn: wgpu::BindGroup,
    pub bg_o: wgpu::BindGroup,
    pub bg_add1: wgpu::BindGroup,
    pub bg_rn2: wgpu::BindGroup,
    pub bg_gate: wgpu::BindGroup,
    pub bg_up: wgpu::BindGroup,
    pub bg_act: wgpu::BindGroup,
    pub bg_down: wgpu::BindGroup,
    pub bg_add2: wgpu::BindGroup,
}

pub struct GpuResidentBackend {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub device_name: String,
    gemv_pipeline: wgpu::ComputePipeline,
    swiglu_pipeline: wgpu::ComputePipeline,
    rms_pipeline: wgpu::ComputePipeline,
    rope_pipeline: wgpu::ComputePipeline,
    attn_pipeline: wgpu::ComputePipeline,
    add_pipeline: wgpu::ComputePipeline,
    gemv_bgl: wgpu::BindGroupLayout,
    op_bgl: wgpu::BindGroupLayout,
    dummy_bias: wgpu::Buffer,
    gemv_param_ring: wgpu::Buffer,
    op_param_ring: wgpu::Buffer,
    pub h_curr: wgpu::Buffer,
    norm_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    gate_buf: wgpu::Buffer,
    up_buf: wgpu::Buffer,
    proj_out: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
}

impl GpuResidentBackend {
    pub fn new() -> Option<Self> {
        let backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER,
            ..Default::default()
        });

        let adapter = instance.enumerate_adapters(backends).into_iter().find(|a| {
            let name = a.get_info().name.to_lowercase();
            name.contains("nvidia")
                || name.contains("gtx")
                || name.contains("geforce")
                || name.contains("gm204")
        })?;

        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("VPL-v6 Resident GTX 980M"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let gemv_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_gemv"),
            source: wgpu::ShaderSource::Wgsl(include_str!("q4_gemv.wgsl").into()),
        });
        let ops_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ops"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ops.wgsl").into()),
        });

        let uniform_entry = |binding: u32, min_sz: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(min_sz),
            },
            count: None,
        };
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let gemv_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gemv_bgl"),
            entries: &[
                uniform_entry(0, 16),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });

        let op_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("op_bgl"),
            entries: &[
                uniform_entry(0, 32),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });

        let gemv_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&gemv_bgl],
            push_constant_ranges: &[],
        });
        let op_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&op_bgl],
            push_constant_ranges: &[],
        });

        let mk_pipe = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let gemv_pipeline = mk_pipe(&gemv_pl, &gemv_shader, "main");
        let swiglu_pipeline = mk_pipe(&gemv_pl, &gemv_shader, "swiglu_inplace");
        let rms_pipeline = mk_pipe(&op_pl, &ops_shader, "rms_norm");
        let rope_pipeline = mk_pipe(&op_pl, &ops_shader, "rope_and_kv_store");
        let attn_pipeline = mk_pipe(&op_pl, &ops_shader, "gqa_attention");
        let add_pipeline = mk_pipe(&op_pl, &ops_shader, "vec_add_inplace");

        let mk_buf = |bytes: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };

        let rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let max_vec = (65536 * 4) as u64;

        let dummy_bias = mk_buf(16, rw);
        let gemv_param_ring = mk_buf(
            512 * 256,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let op_param_ring = mk_buf(
            512 * 256,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let h_curr = mk_buf(max_vec, rw);
        let norm_buf = mk_buf(max_vec, rw);
        let q_buf = mk_buf(max_vec, rw);
        let k_buf = mk_buf(max_vec, rw);
        let v_buf = mk_buf(max_vec, rw);
        let attn_out = mk_buf(max_vec, rw);
        let gate_buf = mk_buf(max_vec, rw);
        let up_buf = mk_buf(max_vec, rw);
        let proj_out = mk_buf(max_vec, rw);
        let readback_buf = mk_buf(
            max_vec,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        Some(Self {
            device,
            queue,
            device_name: info.name,
            gemv_pipeline,
            swiglu_pipeline,
            rms_pipeline,
            rope_pipeline,
            attn_pipeline,
            add_pipeline,
            gemv_bgl,
            op_bgl,
            dummy_bias,
            gemv_param_ring,
            op_param_ring,
            h_curr,
            norm_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            gate_buf,
            up_buf,
            proj_out,
            readback_buf,
        })
    }

    pub fn upload_q4_matrix(&self, blocks: &[BlockQ4], rows: usize, cols: usize) -> GpuMatrixQ4 {
        let mut words = Vec::with_capacity(blocks.len() * 5);
        for b in blocks {
            let (scale, qs) = unsafe {
                (
                    std::ptr::addr_of!(b.scale).read_unaligned() as u32,
                    std::ptr::addr_of!(b.qs).read_unaligned(),
                )
            };
            words.push(scale);
            words.push(u32::from_le_bytes([qs[0], qs[1], qs[2], qs[3]]));
            words.push(u32::from_le_bytes([qs[4], qs[5], qs[6], qs[7]]));
            words.push(u32::from_le_bytes([qs[8], qs[9], qs[10], qs[11]]));
            words.push(u32::from_le_bytes([qs[12], qs[13], qs[14], qs[15]]));
        }
        let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("q4_vram"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        GpuMatrixQ4 { buffer, rows, cols }
    }

    pub fn upload_f32_vec(&self, data: &[f32]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("f32_vram"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    pub fn alloc_kv_cache(&self, max_seq_len: usize, kv_dim: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vram_kv_cache"),
            size: (max_seq_len * kv_dim * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn gemv_bg(
        &self,
        mat: &wgpu::Buffer,
        x: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.gemv_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.gemv_param_ring,
                        offset: 0,
                        size: wgpu::BufferSize::new(16),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: mat.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bias.unwrap_or(&self.dummy_bias).as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
            ],
        })
    }

    fn op_bg(
        &self,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        c: &wgpu::Buffer,
        kc: &wgpu::Buffer,
        vc: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.op_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.op_param_ring,
                        offset: 0,
                        size: wgpu::BufferSize::new(32),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: kc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: vc.as_entire_binding() },
            ],
        })
    }

    pub fn build_dense_layer(
        &self,
        attn_norm: wgpu::Buffer,
        w_q: GpuMatrixQ4,
        b_q: Option<wgpu::Buffer>,
        w_k: GpuMatrixQ4,
        b_k: Option<wgpu::Buffer>,
        w_v: GpuMatrixQ4,
        b_v: Option<wgpu::Buffer>,
        w_o: GpuMatrixQ4,
        b_o: Option<wgpu::Buffer>,
        attn_sinks: Option<wgpu::Buffer>,
        sliding_window: usize,
        ffn_norm: wgpu::Buffer,
        w_gate: GpuMatrixQ4,
        w_up: GpuMatrixQ4,
        w_down: GpuMatrixQ4,
        k_cache: wgpu::Buffer,
        v_cache: wgpu::Buffer,
    ) -> GpuDenseLayer {
        let sinks_ref = attn_sinks.as_ref().unwrap_or(&self.dummy_bias);
        GpuDenseLayer {
            has_bq: b_q.is_some(),
            has_bk: b_k.is_some(),
            has_bv: b_v.is_some(),
            has_bo: b_o.is_some(),
            has_sinks: attn_sinks.is_some(),
            sliding_window,
            bg_rn1: self.op_bg(&self.h_curr, &self.norm_buf, &attn_norm, &k_cache, &v_cache),
            bg_q: self.gemv_bg(&w_q.buffer, &self.norm_buf, b_q.as_ref(), &self.q_buf),
            bg_k: self.gemv_bg(&w_k.buffer, &self.norm_buf, b_k.as_ref(), &self.k_buf),
            bg_v: self.gemv_bg(&w_v.buffer, &self.norm_buf, b_v.as_ref(), &self.v_buf),
            bg_rope: self.op_bg(&self.q_buf, &self.k_buf, &self.v_buf, &k_cache, &v_cache),
            bg_attn: self.op_bg(&self.q_buf, &self.attn_out, sinks_ref, &k_cache, &v_cache),
            bg_o: self.gemv_bg(&w_o.buffer, &self.attn_out, b_o.as_ref(), &self.proj_out),
            bg_add1: self.op_bg(&self.h_curr, &self.proj_out, &self.dummy_bias, &k_cache, &v_cache),
            bg_rn2: self.op_bg(&self.h_curr, &self.norm_buf, &ffn_norm, &k_cache, &v_cache),
            bg_gate: self.gemv_bg(&w_gate.buffer, &self.norm_buf, None, &self.gate_buf),
            bg_up: self.gemv_bg(&w_up.buffer, &self.norm_buf, None, &self.up_buf),
            bg_act: self.gemv_bg(&self.dummy_bias, &self.up_buf, None, &self.gate_buf),
            bg_down: self.gemv_bg(&w_down.buffer, &self.gate_buf, None, &self.proj_out),
            bg_add2: self.op_bg(&self.h_curr, &self.proj_out, &self.dummy_bias, &k_cache, &v_cache),
        }
    }

    pub fn run_resident_dense_layers(
        &self,
        layers: &[GpuDenseLayer],
        h_io: &mut [f32],
        pos: usize,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_ff: usize,
        rms_eps: f32,
        rope_theta: f32,
        use_yarn: bool,
    ) {
        if layers.is_empty() {
            return;
        }

        self.queue.write_buffer(&self.h_curr, 0, bytemuck::cast_slice(h_io));

        let mut g_params: Vec<u8> = vec![0u8; layers.len() * 8 * 256];
        let mut o_params: Vec<u8> = vec![0u8; layers.len() * 6 * 256];

        let mut push_gp = |slot: usize, rows: usize, cols: usize, has_b: bool| {
            let p = GemvParams {
                rows: rows as u32,
                cols: cols as u32,
                blocks_per_row: (cols / 32) as u32,
                has_bias: if has_b { 1 } else { 0 },
            };
            g_params[slot * 256..slot * 256 + 16].copy_from_slice(bytemuck::bytes_of(&p));
        };
        let mut push_op = |slot: usize, op: OpParams| {
            o_params[slot * 256..slot * 256 + 32].copy_from_slice(bytemuck::bytes_of(&op));
        };

        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        for (idx, l) in layers.iter().enumerate() {
            let gs = idx * 8;
            push_gp(gs + 0, q_dim, d_model, l.has_bq);
            push_gp(gs + 1, kv_dim, d_model, l.has_bk);
            push_gp(gs + 2, kv_dim, d_model, l.has_bv);
            push_gp(gs + 3, d_model, q_dim, l.has_bo);
            push_gp(gs + 4, d_ff, d_model, false);
            push_gp(gs + 5, d_ff, d_model, false);
            push_gp(gs + 6, d_model, d_ff, false);

            let start_t = if l.sliding_window > 0 {
                (pos + 1).saturating_sub(l.sliding_window)
            } else {
                0
            };

            let os = idx * 6;
            push_op(os + 0, OpParams { u0: d_model as u32, u1: 0, u2: 0, u32_3: 0, f0: rms_eps, f1: 0.0, pad0: 0, pad1: 0 });
            push_op(
                os + 1,
                OpParams {
                    u0: n_heads as u32,
                    u1: n_kv_heads as u32,
                    u2: head_dim as u32,
                    u32_3: pos as u32,
                    f0: rope_theta,
                    f1: if use_yarn { 1.0 } else { 0.0 },
                    pad0: 0,
                    pad1: 0,
                },
            );
            push_op(
                os + 2,
                OpParams {
                    u0: n_heads as u32,
                    u1: n_kv_heads as u32,
                    u2: head_dim as u32,
                    u32_3: pos as u32,
                    f0: scale,
                    f1: start_t as f32,
                    pad0: if l.has_sinks { 1 } else { 0 },
                    pad1: 0,
                },
            );
            push_op(os + 3, OpParams { u0: d_model as u32, u1: 0, u2: 0, u32_3: 0, f0: 0.0, f1: 0.0, pad0: 0, pad1: 0 });
            push_op(os + 4, OpParams { u0: d_model as u32, u1: 0, u2: 0, u32_3: 0, f0: rms_eps, f1: 0.0, pad0: 0, pad1: 0 });
            push_op(os + 5, OpParams { u0: d_model as u32, u1: 0, u2: 0, u32_3: 0, f0: 0.0, f1: 0.0, pad0: 0, pad1: 0 });
        }

        self.queue.write_buffer(&self.gemv_param_ring, 0, &g_params);
        self.queue.write_buffer(&self.op_param_ring, 0, &o_params);

        let wg_q = ((q_dim + 3) / 4) as u32;
        let wg_kv = ((kv_dim + 3) / 4) as u32;
        let wg_d = ((d_model + 3) / 4) as u32;
        let wg_ff = ((d_ff + 3) / 4) as u32;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            for (idx, l) in layers.iter().enumerate() {
                let gs = (idx * 8 * 256) as u32;
                let os = (idx * 6 * 256) as u32;

                cpass.set_pipeline(&self.rms_pipeline);
                cpass.set_bind_group(0, &l.bg_rn1, &[os]);
                cpass.dispatch_workgroups(1, 1, 1);

                cpass.set_pipeline(&self.gemv_pipeline);
                cpass.set_bind_group(0, &l.bg_q, &[gs]);
                cpass.dispatch_workgroups(wg_q, 1, 1);
                cpass.set_bind_group(0, &l.bg_k, &[gs + 256]);
                cpass.dispatch_workgroups(wg_kv, 1, 1);
                cpass.set_bind_group(0, &l.bg_v, &[gs + 512]);
                cpass.dispatch_workgroups(wg_kv, 1, 1);

                cpass.set_pipeline(&self.rope_pipeline);
                cpass.set_bind_group(0, &l.bg_rope, &[os + 256]);
                cpass.dispatch_workgroups((((n_heads * (head_dim / 2)) + 63) / 64) as u32, 1, 1);

                cpass.set_pipeline(&self.attn_pipeline);
                cpass.set_bind_group(0, &l.bg_attn, &[os + 512]);
                cpass.dispatch_workgroups(n_heads as u32, 1, 1);

                cpass.set_pipeline(&self.gemv_pipeline);
                cpass.set_bind_group(0, &l.bg_o, &[gs + 768]);
                cpass.dispatch_workgroups(wg_d, 1, 1);

                cpass.set_pipeline(&self.add_pipeline);
                cpass.set_bind_group(0, &l.bg_add1, &[os + 768]);
                cpass.dispatch_workgroups(((d_model + 255) / 256) as u32, 1, 1);

                cpass.set_pipeline(&self.rms_pipeline);
                cpass.set_bind_group(0, &l.bg_rn2, &[os + 1024]);
                cpass.dispatch_workgroups(1, 1, 1);

                cpass.set_pipeline(&self.gemv_pipeline);
                cpass.set_bind_group(0, &l.bg_gate, &[gs + 1024]);
                cpass.dispatch_workgroups(wg_ff, 1, 1);
                cpass.set_bind_group(0, &l.bg_up, &[gs + 1280]);
                cpass.dispatch_workgroups(wg_ff, 1, 1);
                cpass.set_pipeline(&self.swiglu_pipeline);
                cpass.set_bind_group(0, &l.bg_act, &[gs + 1024]);
                cpass.dispatch_workgroups(((d_ff + 255) / 256) as u32, 1, 1);
                cpass.set_pipeline(&self.gemv_pipeline);
                cpass.set_bind_group(0, &l.bg_down, &[gs + 1536]);
                cpass.dispatch_workgroups(wg_d, 1, 1);

                cpass.set_pipeline(&self.add_pipeline);
                cpass.set_bind_group(0, &l.bg_add2, &[os + 1280]);
                cpass.dispatch_workgroups(((d_model + 255) / 256) as u32, 1, 1);
            }
        }

        let out_bytes = (d_model * 4) as u64;
        encoder.copy_buffer_to_buffer(&self.h_curr, 0, &self.readback_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();

        let mapped = slice.get_mapped_range();
        h_io.copy_from_slice(bytemuck::cast_slice(&mapped));
        drop(mapped);
        self.readback_buf.unmap();
    }
}

