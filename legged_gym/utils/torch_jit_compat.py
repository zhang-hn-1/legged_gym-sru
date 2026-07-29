def disable_torch_jit_gpu_fusion():
    import torch

    settings = (
        ("_jit_set_nvfuser_enabled", False),
        ("_jit_override_can_fuse_on_gpu", False),
        ("_jit_set_profiling_executor", False),
        ("_jit_set_profiling_mode", False),
    )

    results = {}

    for name, value in settings:
        function = getattr(torch._C, name, None)

        if function is None:
            results[name] = "UNAVAILABLE"
            continue

        try:
            function(value)
            results[name] = "DISABLED"
        except Exception as error:
            results[name] = f"FAILED:{error}"

    return results
