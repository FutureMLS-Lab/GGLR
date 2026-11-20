"""Select the archived SonicMoE gather kernel and QuACK tuning mode."""

from collections import Counter
import importlib
import sonic_gather_int64 as gather


def configure_native_gemm(quack_tuned):
    forward = importlib.import_module("sonicmoe.functional.forward")
    backward = importlib.import_module("sonicmoe.functional.backward")
    forward.token_gather_and_sum_varlen_K_triton = gather.token_gather_and_sum_varlen_K_triton
    backward.token_gather_and_sum_varlen_K_triton = gather.token_gather_and_sum_varlen_K_triton
    calls = Counter()
    for name in ("gemm", "gemm_gated"):
        original = getattr(forward, name)

        def native(*args, _original=original, _name=name, **kwargs):
            calls[_name] += 1
            kwargs["tuned"] = quack_tuned
            return _original(*args, **kwargs)

        setattr(forward, name, native)
    return calls
