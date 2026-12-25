//! Shared headless adapter/device selection for tests, validation, and benchmarks.

pub fn parse_fallback_adapter(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        matches!(
            v.to_ascii_lowercase().as_str(),
            "fallback" | "software" | "cpu"
        )
    })
}

pub fn use_fallback_adapter() -> bool {
    parse_fallback_adapter(std::env::var("GASLAB_TEST_ADAPTER").ok().as_deref())
}

/// Creates a headless device. `GASLAB_TEST_ADAPTER=fallback|software|cpu` selects the
/// software adapter; `require_timestamp` fails explicitly when the adapter cannot time passes.
#[allow(clippy::type_complexity)]
pub fn create_headless_device(
    label: &str,
    enable_f16: bool,
    require_timestamp: bool,
) -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo, bool), String> {
    let fallback = use_fallback_adapter();
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: if fallback {
            wgpu::PowerPreference::LowPower
        } else {
            wgpu::PowerPreference::HighPerformance
        },
        compatible_surface: None,
        force_fallback_adapter: fallback,
        ..Default::default()
    }))
    .map_err(|e| {
        if fallback {
            format!("no software fallback GPU adapter available: {e}")
        } else {
            format!(
                "headless GPU adapter required (set GASLAB_TEST_ADAPTER=fallback for software fallback): {e}"
            )
        }
    })?;

    let info = adapter.get_info();
    let has_timestamp = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    if require_timestamp && !has_timestamp {
        return Err(format!(
            "GPU adapter {} ({:?}) does not support TIMESTAMP_QUERY",
            info.name, info.backend
        ));
    }
    let f16_enabled = enable_f16 && adapter.features().contains(wgpu::Features::SHADER_F16);
    let mut required_features = wgpu::Features::empty();
    if has_timestamp {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if f16_enabled {
        required_features |= wgpu::Features::SHADER_F16;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some(label),
        required_features,
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("failed to create device {label}: {e}"))?;
    Ok((device, queue, info, f16_enabled))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_adapter_mode_parses_explicit_values() {
        assert!(parse_fallback_adapter(Some("fallback")));
        assert!(parse_fallback_adapter(Some("SOFTWARE")));
        assert!(parse_fallback_adapter(Some("cpu")));
        assert!(!parse_fallback_adapter(Some("hardware")));
        assert!(!parse_fallback_adapter(None));
    }
}
