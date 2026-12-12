#
# Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#

# Standard Library
import os

# Third Party
import warp as wp
from packaging import version

# CuRobo
from curobo.types.base import TensorDeviceType
from curobo.util.logger import log_info


def init_warp(quiet=True, tensor_args: TensorDeviceType = TensorDeviceType()):
    wp.config.quiet = quiet
    # wp.config.print_launches = True
    # wp.config.verbose = True
    # wp.config.mode = "debug"
    # wp.config.verify_cuda = True
    # wp.config.enable_backward = True
    # wp.config.verify_autograd_array_access = True
    # wp.config.cache_kernels = False
    wp.init()

    # wp.force_load(wp.device_from_torch(tensor_args.device))
    return True


def warp_support_sdf_struct(wp_module=None):
    if wp_module is None:
        wp_module = wp
    wp_version = wp_module.config.version

    if version.parse(wp_version) < version.parse("1.0.0"):
        log_info(
            "Warp version is "
            + wp_version
            + " < 1.0.0, using older sdf kernels."
            + "No issues expected."
        )
        return False
    return True


def warp_support_kernel_key(wp_module=None):
    if wp_module is None:
        wp_module = wp
    wp_version = wp_module.config.version

    if version.parse(wp_version) < version.parse("1.2.1"):
        log_info(
            "Warp version is "
            + wp_version
            + " < 1.2.1, using, creating global constant to trigger kernel generation."
        )
        return False
    return True


def warp_support_bvh_constructor_type(wp_module=None):
    if wp_module is None:
        wp_module = wp
    wp_version = wp_module.config.version

    if version.parse(wp_version) < version.parse("1.6.0"):
        log_info(
            "Warp version is "
            + wp_version
            + " < 1.6.0, using, creating global constant to trigger kernel generation."
        )
        return False
    return True


def is_runtime_warp_kernel_enabled() -> bool:
    env_variable = os.environ.get("CUROBO_WARP_RUNTIME_KERNEL_DISABLE")
    if env_variable is None:
        return True
    return bool(int(env_variable))


def warp_has_gpu() -> bool:
    """Check if the loaded warp runtime has a GPU (CUDA) backend available.

    Some warp builds (e.g. warp-lang on machines without a usable NVIDIA driver,
    or builds without a HIP backend) only expose the "cpu" device. In that case
    warp kernels can still run, but only on the CPU device.
    """
    try:
        runtime = getattr(wp, "runtime", None)
        if runtime is not None and hasattr(runtime, "cuda_devices"):
            return len(runtime.cuda_devices) > 0
        # Older warp versions (e.g. 1.12) do not expose wp.runtime; use the
        # public accessor instead.
        return len(wp.get_cuda_devices()) > 0
    except Exception:
        return False


def _warp_wrap_torch(tensor, dtype, grad=None):
    """Wrap a torch tensor as a warp array, mirroring the original call sites.

    dtype=None keeps warp's default dtype inference (same as wp.from_torch(t)).
    grad is an optional (grad_tensor, grad_dtype) tuple passed via wp.from_torch(grad=...).
    """
    if grad is not None:
        grad_tensor, grad_dtype = grad
        if dtype is None:
            return wp.from_torch(tensor, grad=wp.from_torch(grad_tensor, dtype=grad_dtype))
        return wp.from_torch(tensor, dtype=dtype, grad=wp.from_torch(grad_tensor, dtype=grad_dtype))
    if dtype is None:
        return wp.from_torch(tensor)
    return wp.from_torch(tensor, dtype=dtype)


def warp_launch_compat(
    kernel,
    dim,
    inputs,
    outputs,
    torch_device,
    torch_stream=None,
    adjoint=False,
    adj_inputs=None,
    adj_outputs=None,
):
    """Launch a warp kernel with torch-backed arrays.

    Routes through warp's CPU device when the warp runtime has no GPU backend
    (e.g. warp-lang without HIP support running next to a ROCm PyTorch build):
    tensors are staged on the CPU, the kernel runs on warp's "cpu" device, and
    results are copied back into the original (possibly CUDA) tensors.

    Args:
        kernel: warp kernel to launch.
        dim: launch dimension (threads).
        inputs: list of kernel input arguments. Entries are either plain
            non-tensor values (int/float/bool, passed through unchanged) or
            tuples describing torch-backed arrays:
              - (tensor, dtype): wrapped with wp.from_torch (dtype=None keeps
                warp's default dtype inference).
              - (tensor, dtype, grad): with grad=None or (grad_tensor,
                grad_dtype), wrapped with wp.from_torch(grad=...).
              - (tensor, dtype, grad, copy_back): with copy_back=True flagging
                an array that the kernel writes even though it is passed via
                `inputs`, so its contents are copied back on the CPU path.
        outputs: list of kernel output arguments (same entry formats; output
            tensors are always copied back on the CPU path).
        torch_device: torch device of the tensors backing the arrays.
        torch_stream: torch device/stream selector for warp's stream, or None
            to launch without an explicit stream (CPU tensors).
        adjoint: launch the kernel's backward pass instead of forward.
        adj_inputs: adjoint input list (required when adjoint=True).
        adj_outputs: adjoint output list (required when adjoint=True).

    Note: warp CPU launches are synchronous, so copying results back after the
    launch is safe even when the same tensor is used as both input and output.
    """
    if warp_has_gpu():
        # GPU path: wrap tensors exactly as the original call sites did.
        in_args = []
        for entry in inputs:
            if isinstance(entry, tuple):
                grad = entry[2] if len(entry) > 2 else None
                in_args.append(_warp_wrap_torch(entry[0], entry[1], grad))
            else:
                in_args.append(entry)
        out_args = []
        for entry in outputs:
            if isinstance(entry, tuple):
                grad = entry[2] if len(entry) > 2 else None
                out_args.append(_warp_wrap_torch(entry[0], entry[1], grad))
            else:
                out_args.append(entry)
        launch_kwargs = {
            "kernel": kernel,
            "dim": dim,
            "inputs": in_args,
            "outputs": out_args,
            "device": wp.device_from_torch(torch_device),
        }
        if torch_stream is not None:
            launch_kwargs["stream"] = wp.stream_from_torch(torch_stream)
        if adjoint:
            launch_kwargs["adjoint"] = True
            launch_kwargs["adj_inputs"] = [] if adj_inputs is None else adj_inputs
            launch_kwargs["adj_outputs"] = [] if adj_outputs is None else adj_outputs
        wp.launch(**launch_kwargs)
        return

    # CPU-compat path: stage tensors on the CPU, launch on warp's "cpu" device,
    # then copy results back into the original tensors.
    in_args = []
    out_args = []
    copy_back = []  # (original torch tensor, staged cpu tensor)
    for entry in inputs:
        if isinstance(entry, tuple):
            tensor, dtype = entry[0], entry[1]
            grad = entry[2] if len(entry) > 2 else None
            copy_back_flag = entry[3] if len(entry) > 3 else False
            tensor_cpu = tensor.detach().cpu().contiguous()
            if grad is not None:
                grad_cpu = grad[0].detach().cpu().contiguous()
                in_args.append(_warp_wrap_torch(tensor_cpu, dtype, (grad_cpu, grad[1])))
                # input grads are accumulated by the adjoint kernel: copy back
                copy_back.append((grad[0], grad_cpu))
            else:
                in_args.append(_warp_wrap_torch(tensor_cpu, dtype))
            if copy_back_flag:
                copy_back.append((tensor, tensor_cpu))
        else:
            in_args.append(entry)
    for entry in outputs:
        if isinstance(entry, tuple):
            tensor, dtype = entry[0], entry[1]
            grad = entry[2] if len(entry) > 2 else None
            tensor_cpu = tensor.detach().cpu().contiguous()
            if grad is not None:
                grad_cpu = grad[0].detach().cpu().contiguous()
                # output grads are read by the adjoint kernel (incoming
                # adjoints), not written: no copy back
                out_args.append(_warp_wrap_torch(tensor_cpu, dtype, (grad_cpu, grad[1])))
            else:
                out_args.append(_warp_wrap_torch(tensor_cpu, dtype))
            copy_back.append((tensor, tensor_cpu))
        else:
            out_args.append(entry)

    wp.launch(
        kernel=kernel,
        dim=dim,
        inputs=in_args,
        outputs=out_args,
        device=wp.get_device("cpu"),
        adjoint=adjoint,
        adj_inputs=[] if adj_inputs is None else adj_inputs,
        adj_outputs=[] if adj_outputs is None else adj_outputs,
    )

    for original, staged in copy_back:
        original.copy_(staged.view_as(original))
