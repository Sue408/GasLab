pub struct PingPongBuffer {
    pub a: wgpu::Buffer,
    pub b: wgpu::Buffer,
    swapped: bool,
}

impl PingPongBuffer {
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        size_bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> Self {
        let a = create_zeroed_storage_buffer(device, &format!("{label}-a"), size_bytes, usage);
        let b = create_zeroed_storage_buffer(device, &format!("{label}-b"), size_bytes, usage);
        Self {
            a,
            b,
            swapped: false,
        }
    }

    #[cfg(test)]
    pub fn read(&self) -> &wgpu::Buffer {
        if self.swapped { &self.b } else { &self.a }
    }

    pub fn swap(&mut self) {
        self.swapped = !self.swapped;
    }

    pub fn is_swapped(&self) -> bool {
        self.swapped
    }

    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.a, 0, None);
        encoder.clear_buffer(&self.b, 0, None);
    }
}

pub fn create_zeroed_storage_buffer(
    device: &wgpu::Device,
    label: &str,
    size_bytes: u64,
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let aligned_size = size_bytes.max(16).div_ceil(4) * 4;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC
            | extra_usage,
        mapped_at_creation: false,
    })
}
