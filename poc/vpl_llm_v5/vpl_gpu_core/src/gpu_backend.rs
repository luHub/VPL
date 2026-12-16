use crate::backend::BlockQ4;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    has_bias: u32,
}

pub struct GpuMatrixQ4 {
    pub buffer: wgpu::Buffer,
    pub rows: usize,
    pub cols: usize,
}

pub struct GpuWgpuBackend {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub device_name: String,
    gemv_pipeline: wgpu::ComputePipeline,
    swiglu_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    dummy_bias: wgpu::Buffer,
    // Pre-allocated persistent VRAM scratch buffers (zero per-token allocations)
    param_ring: wgpu::Buffer,
    x_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    gate_buf: wgpu::Buffer,
    up_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
}

impl GpuWgpuBackend {
    pub fn new() -> Option<Self> {
        let backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER,
            ..Default::default()
        });

        let adapters = instance.enumerate_adapters(backends);
        let adapter = adapters.into_iter().find(|a| {
            let name = a.get_info().name.to_lowercase();
            name.contains("nvidia")
                || name.contains("gtx")
                || name.contains("geforce")
                || name.contains("gm204")
        })?;

        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("VPL-GPU GTX 980M"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_gemv"),
            source: wgpu::ShaderSource::Wgsl(include_str!("q4_gemv.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("q4_gemv_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("q4_gemv_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let gemv_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_gemv_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let swiglu_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("swiglu_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("swiglu_inplace"),
            compilation_options: Default::default(),
            cache: None,
        });

        let mk_storage = |bytes: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };

        // 16 uniform slots * 256-byte Vulkan alignment = 4096 bytes
        let param_ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("param_ring"),
            size: 4096,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let max_vec_bytes = (65536 * 4) as u64; // Supports up to d_ff = 65536
        let dummy_bias = mk_storage(16, wgpu::BufferUsages::empty());
        let x_buf = mk_storage(max_vec_bytes, wgpu::BufferUsages::empty());
        let q_buf = mk_storage(max_vec_bytes, wgpu::BufferUsages::COPY_SRC);
        let k_buf = mk_storage(max_vec_bytes, wgpu::BufferUsages::COPY_SRC);
        let v_buf = mk_storage(max_vec_bytes, wgpu::BufferUsages::COPY_SRC);
        let gate_buf = mk_storage(max_vec_bytes, wgpu::BufferUsages::empty());
        let up_buf = mk_storage(max_vec_bytes, wgpu::BufferUsages::empty());
        let out_buf = mk_storage(max_vec_bytes, wgpu::BufferUsages::COPY_SRC);

        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buf"),
            size: max_vec_bytes * 3,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Some(Self {
            device,
            queue,
            device_name: info.name,
            gemv_pipeline,
            swiglu_pipeline,
            bind_group_layout,
            dummy_bias,
            param_ring,
            x_buf,
            q_buf,
            k_buf,
            v_buf,
            gate_buf,
            up_buf,
            out_buf,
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
            label: Some("q4_weights_vram"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE,
        });

        GpuMatrixQ4 { buffer, rows, cols }
    }

    pub fn upload_f32_vec(&self, data: &[f32]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("f32_vec_vram"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    fn write_param_slot(&self, slot: u32, rows: usize, cols: usize, has_bias: bool) {
        let p = GemvParams {
            rows: rows as u32,
            cols: cols as u32,
            blocks_per_row: (cols / 32) as u32,
            has_bias: if has_bias { 1 } else { 0 },
        };
        self.queue.write_buffer(&self.param_ring, (slot * 256) as u64, bytemuck::bytes_of(&p));
    }

    fn make_bg(
        &self,
        mat: &wgpu::Buffer,
        x: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.param_ring,
                        offset: 0,
                        size: wgpu::BufferSize::new(16),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: mat.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bias.unwrap_or(&self.dummy_bias).as_entire_binding(),
                },
                wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
            ],
        })
    }

    fn readback_bytes(&self, total_bytes: u64, dst: &mut [f32]) {
        let slice = self.readback_buf.slice(..total_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();

        let mapped = slice.get_mapped_range();
        dst.copy_from_slice(bytemuck::cast_slice(&mapped));
        drop(mapped);
        self.readback_buf.unmap();
    }

    /// Single GEMV dispatch using pre-allocated VRAM buffers
    pub fn gemv(&self, mat: &GpuMatrixQ4, x: &[f32], bias_buf: Option<&wgpu::Buffer>, out: &mut [f32]) {
        self.queue.write_buffer(&self.x_buf, 0, bytemuck::cast_slice(x));
        self.write_param_slot(0, mat.rows, mat.cols, bias_buf.is_some());

        let bg = self.make_bg(&mat.buffer, &self.x_buf, bias_buf, &self.out_buf);
        let out_bytes = (mat.rows * 4) as u64;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.gemv_pipeline);
            cpass.set_bind_group(0, &bg, &[0]);
            cpass.dispatch_workgroups(mat.rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.out_buf, 0, &self.readback_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));
        self.readback_bytes(out_bytes, out);
    }

    /// Dispatches Q, K, and V projections in ONE Vulkan submission (cuts 3 syncs -> 1)
    pub fn gemv_qkv(
        &self,
        wq: &GpuMatrixQ4,
        bq: Option<&wgpu::Buffer>,
        wk: &GpuMatrixQ4,
        bk: Option<&wgpu::Buffer>,
        wv: &GpuMatrixQ4,
        bv: Option<&wgpu::Buffer>,
        x: &[f32],
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        self.queue.write_buffer(&self.x_buf, 0, bytemuck::cast_slice(x));
        self.write_param_slot(0, wq.rows, wq.cols, bq.is_some());
        self.write_param_slot(1, wk.rows, wk.cols, bk.is_some());
        self.write_param_slot(2, wv.rows, wv.cols, bv.is_some());

        let bg_q = self.make_bg(&wq.buffer, &self.x_buf, bq, &self.q_buf);
        let bg_k = self.make_bg(&wk.buffer, &self.x_buf, bk, &self.k_buf);
        let bg_v = self.make_bg(&wv.buffer, &self.x_buf, bv, &self.v_buf);

        let qb = (wq.rows * 4) as u64;
        let kb = (wk.rows * 4) as u64;
        let vb = (wv.rows * 4) as u64;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.gemv_pipeline);
            cpass.set_bind_group(0, &bg_q, &[0]);
            cpass.dispatch_workgroups(wq.rows as u32, 1, 1);
            cpass.set_bind_group(0, &bg_k, &[256]);
            cpass.dispatch_workgroups(wk.rows as u32, 1, 1);
            cpass.set_bind_group(0, &bg_v, &[512]);
            cpass.dispatch_workgroups(wv.rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.q_buf, 0, &self.readback_buf, 0, qb);
        encoder.copy_buffer_to_buffer(&self.k_buf, 0, &self.readback_buf, qb, kb);
        encoder.copy_buffer_to_buffer(&self.v_buf, 0, &self.readback_buf, qb + kb, vb);
        self.queue.submit(Some(encoder.finish()));

        let mut packed = vec![0.0f32; wq.rows + wk.rows + wv.rows];
        self.readback_bytes(qb + kb + vb, &mut packed);
        q_out.copy_from_slice(&packed[..wq.rows]);
        k_out.copy_from_slice(&packed[wq.rows..wq.rows + wk.rows]);
        v_out.copy_from_slice(&packed[wq.rows + wk.rows..]);
    }

    /// Dispatches Gate + Up + GPU SwiGLU + Down in ONE Vulkan submission (cuts 3 syncs -> 1)
    pub fn gemv_dense_ffn(
        &self,
        w_gate: &GpuMatrixQ4,
        w_up: &GpuMatrixQ4,
        w_down: &GpuMatrixQ4,
        x: &[f32],
        out: &mut [f32],
    ) {
        self.queue.write_buffer(&self.x_buf, 0, bytemuck::cast_slice(x));
        self.write_param_slot(0, w_gate.rows, w_gate.cols, false);
        self.write_param_slot(1, w_up.rows, w_up.cols, false);
        self.write_param_slot(2, w_down.rows, w_down.cols, false);

        let bg_gate = self.make_bg(&w_gate.buffer, &self.x_buf, None, &self.gate_buf);
        let bg_up = self.make_bg(&w_up.buffer, &self.x_buf, None, &self.up_buf);
        let bg_act = self.make_bg(&self.dummy_bias, &self.up_buf, None, &self.gate_buf);
        let bg_down = self.make_bg(&w_down.buffer, &self.gate_buf, None, &self.out_buf);

        let out_bytes = (w_down.rows * 4) as u64;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.gemv_pipeline);
            cpass.set_bind_group(0, &bg_gate, &[0]);
            cpass.dispatch_workgroups(w_gate.rows as u32, 1, 1);
            cpass.set_bind_group(0, &bg_up, &[256]);
            cpass.dispatch_workgroups(w_up.rows as u32, 1, 1);

            cpass.set_pipeline(&self.swiglu_pipeline);
            cpass.set_bind_group(0, &bg_act, &[0]);
            cpass.dispatch_workgroups(((w_gate.rows + 255) / 256) as u32, 1, 1);

            cpass.set_pipeline(&self.gemv_pipeline);
            cpass.set_bind_group(0, &bg_down, &[512]);
            cpass.dispatch_workgroups(w_down.rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.out_buf, 0, &self.readback_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));
        self.readback_bytes(out_bytes, out);
    }
}

