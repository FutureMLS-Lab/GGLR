from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


BLOCK_M = 128
ALLOW_TF32 = True


@triton.jit
def _compute_expert_block(
    e_idx,
    e_mask,
    m_in_idx,
    n_block,
    n_mask,
    x_ptr,
    stride_xm,
    stride_xk,
    w_ptr,
    stride_we,
    stride_wk,
    stride_wn,
    k_dim,
    acc,
    no_k_mask,
    block_k,
    allow_tf32=True,
):
    k_block = tl.arange(0, block_k)
    x_blk_ptrs = x_ptr + m_in_idx[:, None] * stride_xm + k_block[None, :] * stride_xk
    w_blk_ptrs = w_ptr + k_block[:, None] * stride_wk + n_block[None, :] * stride_wn + e_idx * stride_we
    iters = tl.cdiv(k_dim, block_k)

    for k_block_id in range(iters):
        if no_k_mask:
            x = tl.load(x_blk_ptrs, mask=e_mask[:, None])
            w = tl.load(w_blk_ptrs, mask=n_mask[None, :])
        else:
            k_mask = (k_block_id * block_k + k_block) < k_dim
            x = tl.load(x_blk_ptrs, mask=e_mask[:, None] & k_mask[None, :])
            w = tl.load(w_blk_ptrs, mask=k_mask[:, None] & n_mask[None, :])

        x_blk_ptrs += block_k * stride_xk
        w_blk_ptrs += block_k * stride_wk
        acc = tl.dot(x, w, acc, allow_tf32=allow_tf32)
    return acc


def _scatter2scatter_configs():
    return [
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 32}, num_stages=4, num_warps=4),
    ]


@triton.autotune(configs=_scatter2scatter_configs(), key=["M", "N", "K"])
@triton.heuristics(
    {
        "NO_K_MASK": lambda args: (args["k_dim"] % args["BLOCK_K"]) == 0,
        "NO_N_MASK": lambda args: (args["n_dim"] % args["BLOCK_N"]) == 0,
    }
)
@triton.jit
def _scatter2scatter(
    x_ptr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    w_ptr,
    stride_we,
    stride_wk: tl.constexpr,
    stride_wn: tl.constexpr,
    y_ptr,
    stride_ym: tl.constexpr,
    stride_yn: tl.constexpr,
    b_ptr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    grouped_idx_ptr,
    expert_idxs_ptr,
    fan_out: tl.constexpr,
    m_dim,
    k_dim: tl.constexpr,
    n_dim: tl.constexpr,
    e_dim: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    acc_type: tl.constexpr,
    allow_tf32: tl.constexpr,
    x_grouped: tl.constexpr,
    y_grouped: tl.constexpr,
    NO_K_MASK: tl.constexpr,
    NO_N_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    n_block_count = tl.cdiv(n_dim, BLOCK_N)
    m_block_id = pid // n_block_count
    n_block_id = pid % n_block_count

    m_block = m_block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    n_block = n_block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_block < n_dim
    m_boundary_mask = m_block < (fan_out * m_dim)
    e_idxs = tl.load(expert_idxs_ptr + m_block, mask=m_boundary_mask, other=e_dim)

    no_k_mask = k_dim % BLOCK_K == 0

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_type)
    e_first_idx = tl.min(e_idxs)
    e_last_idx = tl.minimum(tl.max(e_idxs), e_dim - 1)
    m_idx = tl.load(grouped_idx_ptr + m_block, mask=m_boundary_mask).to(tl.int32)
    for e_idx in range(e_first_idx, e_last_idx + 1):
        e_mask = e_idxs == e_idx
        e_m_idx = m_idx
        if x_grouped:
            m_in_idx = m_block
        else:
            m_in_idx = e_m_idx // fan_out
        acc = _compute_expert_block(
            e_idx,
            e_mask,
            m_in_idx,
            n_block,
            n_mask,
            x_ptr,
            stride_xm,
            stride_xk,
            w_ptr,
            stride_we,
            stride_wk,
            stride_wn,
            k_dim,
            acc,
            no_k_mask,
            BLOCK_K,
            allow_tf32=allow_tf32,
        )

    if b_ptr is not None:
        b_blk_ptrs = b_ptr + e_idxs[:, None] * stride_be + n_block[None, :] * stride_bn
        acc += tl.load(b_blk_ptrs, mask=m_boundary_mask[:, None] & n_mask[None, :])

    if y_grouped:
        m_out_idx = m_block
    else:
        m_out_idx = m_idx
    y_blk_ptrs = y_ptr + (m_out_idx[:, None] * stride_ym + n_block[None, :] * stride_yn)
    tl.store(y_blk_ptrs, acc, mask=m_boundary_mask[:, None] & n_mask[None, :])


def scatter2scatter(
    x: torch.Tensor,
    w: torch.Tensor,
    sorted_expert_idxs: torch.Tensor,
    sorted_scattered_idxs: torch.Tensor,
    k: int,
    b: Optional[torch.Tensor] = None,
    x_grouped: bool = False,
    y_grouped: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert sorted_scattered_idxs.size(0) == sorted_expert_idxs.size(0)
    assert sorted_scattered_idxs.size(0) == x.size(0) * k
    y_dim = w.size(-1)
    scattered = sorted_expert_idxs.size(0)
    output = torch.empty((scattered, y_dim), device=x.device, dtype=x.dtype) if out is None else out
    scatter2scatter_compileable(output, w, x, k, sorted_expert_idxs, sorted_scattered_idxs, b, x_grouped, y_grouped)
    return output


@torch.library.custom_op("flame_scattermoe::scatter2scatter", mutates_args={"output"})
def scatter2scatter_compileable(
    output: torch.Tensor,
    w: torch.Tensor,
    x: torch.Tensor,
    k: int,
    sorted_expert_idxs: torch.Tensor,
    sorted_scattered_idxs: torch.Tensor,
    b: Optional[torch.Tensor],
    x_grouped: bool,
    y_grouped: bool,
) -> None:
    def grid(meta):
        return (
            triton.cdiv(sorted_expert_idxs.size(0), BLOCK_M)
            * triton.cdiv(meta["n_dim"], meta["BLOCK_N"]),
        )

    if b is None:
        stride_be = stride_bn = 0
    else:
        stride_be, stride_bn = b.stride()

    _scatter2scatter[grid](
        x,
        x.stride(0),
        x.stride(1),
        w,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        output,
        output.stride(0),
        output.stride(1),
        b,
        stride_be,
        stride_bn,
        grouped_idx_ptr=sorted_scattered_idxs,
        expert_idxs_ptr=sorted_expert_idxs,
        fan_out=k,
        m_dim=x.size(0),
        k_dim=x.size(1),
        n_dim=output.size(1),
        e_dim=w.size(0),
        BLOCK_M=BLOCK_M,
        acc_type=tl.float32,
        allow_tf32=ALLOW_TF32,
        x_grouped=x_grouped,
        y_grouped=y_grouped,
    )


def _xty_configs():
    return [
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 128, "BLOCK_M": 32}, num_stages=4, num_warps=4),
    ]


def group_bwd_w(
    dy: torch.Tensor,
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    num_experts: int,
    has_bias: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    dwt = torch.zeros((num_experts, dy.size(-1), x.size(-1)), device=dy.device, dtype=dy.dtype)
    dw = dwt.permute(0, 2, 1)
    db_kernel = torch.zeros((num_experts, dy.size(-1)), device=dy.device, dtype=dy.dtype)
    group_xty_compileable(num_experts, dw, db_kernel, dy, x, expert_offsets, has_bias)
    return dw, db_kernel if has_bias else None


@torch.library.custom_op("flame_scattermoe::groupXtY", mutates_args={"dw"})
def group_xty_compileable(
    num_experts: int,
    dw: torch.Tensor,
    db: torch.Tensor,
    dy: torch.Tensor,
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    has_bias: bool,
) -> None:
    def grid(meta):
        return (
            num_experts * triton.cdiv(meta["k_dim"], meta["BLOCK_K"]),
            triton.cdiv(meta["n_dim"], meta["BLOCK_N"]),
        )

    stride_dbe, stride_dbn = db.stride()

    _group_xty[grid](
        dy,
        dy.stride(0),
        dy.stride(1),
        x,
        x.stride(0),
        x.stride(1),
        dw,
        dw.stride(0),
        dw.stride(1),
        dw.stride(2),
        db,
        stride_dbe,
        stride_dbn,
        expert_offsets,
        m_dim=dy.size(0),
        n_dim=dy.size(-1),
        k_dim=x.size(-1),
        acc_type=tl.float32,
        allow_tf32=ALLOW_TF32,
        compute_bias=has_bias,
    )


@triton.autotune(configs=_xty_configs(), key=["m_dim", "n_dim", "k_dim"])
@triton.heuristics(
    {
        "NO_K_MASK": lambda args: (args["k_dim"] % args["BLOCK_K"]) == 0,
        "NO_N_MASK": lambda args: (args["n_dim"] % args["BLOCK_N"]) == 0,
    }
)
@triton.jit
def _group_xty(
    dy_ptr,
    stride_dym,
    stride_dyk,
    x_ptr,
    stride_xm,
    stride_xn,
    dw_ptr,
    stride_dwe,
    stride_dwk,
    stride_dwn,
    db_ptr,
    stride_dbe,
    stride_dbn,
    expert_offsets_ptr,
    m_dim,
    k_dim: tl.constexpr,
    n_dim: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    acc_type: tl.constexpr,
    allow_tf32: tl.constexpr,
    compute_bias: tl.constexpr,
    NO_K_MASK: tl.constexpr,
    NO_N_MASK: tl.constexpr,
):
    pid0 = tl.program_id(axis=0)
    pid1 = tl.program_id(axis=1)
    k_block_id = pid0 % tl.cdiv(k_dim, BLOCK_K)
    e_idx = pid0 // tl.cdiv(k_dim, BLOCK_K)
    n_block_id = pid1

    m_start = tl.load(expert_offsets_ptr + e_idx - 1, mask=e_idx > 0, other=0)
    m_end = tl.load(expert_offsets_ptr + e_idx)
    m_block = m_start + tl.arange(0, BLOCK_M)

    k_block = k_block_id * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_block < k_dim
    k_block = tl.max_contiguous(tl.multiple_of(k_block % k_dim, BLOCK_K), BLOCK_K)

    n_block = n_block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_block < n_dim
    n_block = tl.max_contiguous(tl.multiple_of(n_block % n_dim, BLOCK_N), BLOCK_N)

    m_idxs = m_block
    x_blk_ptrs = x_ptr + k_block[:, None] * stride_xn + m_idxs[None, :] * stride_xm
    dy_blk_ptrs = dy_ptr + m_idxs[:, None] * stride_dym + n_block[None, :] * stride_dyk
    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=acc_type)
    db_acc = tl.zeros((BLOCK_N,), dtype=acc_type)

    for _ in range(0, tl.cdiv(m_end - m_start, BLOCK_M)):
        m_mask = m_block < m_end
        if NO_K_MASK:
            x = tl.load(x_blk_ptrs, mask=m_mask[None, :])
        else:
            x = tl.load(x_blk_ptrs, mask=k_mask[:, None] & m_mask[None, :])
        if NO_N_MASK:
            dy = tl.load(dy_blk_ptrs, mask=m_mask[:, None])
        else:
            dy = tl.load(dy_blk_ptrs, mask=m_mask[:, None] & n_mask[None, :])
        acc += tl.dot(x, dy, allow_tf32=allow_tf32)

        m_block += BLOCK_M
        x_blk_ptrs += BLOCK_M * stride_xm
        dy_blk_ptrs += BLOCK_M * stride_dym

        if compute_bias:
            db_acc += tl.sum(dy, axis=0)

    dw_blk_ptrs = dw_ptr + e_idx * stride_dwe + k_block[:, None] * stride_dwk + n_block[None, :] * stride_dwn
    acc = acc.to(dw_blk_ptrs.dtype.element_ty)
    tl.store(dw_blk_ptrs, acc, mask=k_mask[:, None] & n_mask[None, :])
    if compute_bias:
        db_blk_ptrs = db_ptr + e_idx * stride_dbe + n_block * stride_dbn
        tl.store(db_blk_ptrs, db_acc, mask=n_mask)


def _grouping_configs():
    return [
        triton.Config({"BLOCK_N": 1024, "BLOCK_K": 128}, num_stages=4, num_warps=4),
    ]


def group(
    a: torch.Tensor,
    sorted_scattered_idxs: torch.Tensor,
    fan_out: int,
    coeff: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n = sorted_scattered_idxs.size(0)
    k_dim = a.size(-1)
    assert a.size(0) * fan_out == n
    y = torch.empty((n, k_dim), dtype=a.dtype, device=a.device) if out is None else out
    group_compileable(a, k_dim, n, y, coeff, coeff is not None, fan_out, sorted_scattered_idxs)
    return y


@torch.library.custom_op("flame_scattermoe::group", mutates_args={"y"})
def group_compileable(
    a: torch.Tensor,
    k_dim: int,
    n: int,
    y: torch.Tensor,
    coeff: Optional[torch.Tensor],
    has_coeff: bool,
    fan_out: int,
    sorted_scattered_idxs: torch.Tensor,
) -> None:
    def grid(meta):
        return (triton.cdiv(meta["n_dim"], meta["BLOCK_N"]),)

    _group[grid](
        a,
        a.stride(0),
        a.stride(1),
        has_coeff,
        coeff,
        fan_out,
        y,
        y.stride(0),
        y.stride(1),
        sorted_scattered_idxs,
        n,
        k_dim,
    )


@triton.autotune(configs=_grouping_configs(), key=["k_dim"])
@triton.heuristics({"NO_K_MASK": lambda args: (args["k_dim"] % args["BLOCK_K"]) == 0})
@triton.jit
def _group(
    src_ptr,
    stride_sn,
    stride_sk,
    has_coeff: tl.constexpr,
    coeff_ptr,
    fan_out: tl.constexpr,
    tgt_ptr,
    stride_tn,
    stride_ti,
    grouped_idx_ptr,
    n_dim,
    k_dim: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NO_K_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    n_block = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_block < n_dim
    n_block = tl.max_contiguous(tl.multiple_of(n_block % n_dim, BLOCK_N), BLOCK_N)
    n_idx = tl.load(grouped_idx_ptr + n_block, mask=n_mask, other=0)

    k_block = tl.arange(0, BLOCK_K)
    src_blk_ptrs = src_ptr + (n_idx // fan_out)[:, None] * stride_sn + k_block[None, :] * stride_sk
    tgt_blk_ptrs = tgt_ptr + n_block[:, None] * stride_tn + k_block[None, :] * stride_ti

    if has_coeff:
        c = tl.load(coeff_ptr + n_idx, mask=n_mask)[:, None]

    iters = tl.cdiv(k_dim, BLOCK_K)
    for i in range(0, iters):
        if NO_K_MASK or i < iters - 1:
            block = tl.load(src_blk_ptrs, mask=n_mask[:, None])
            if has_coeff:
                block *= c
            tl.store(tgt_blk_ptrs, block, mask=n_mask[:, None])
        else:
            k_mask = (i * BLOCK_K + k_block) < k_dim
            mask = n_mask[:, None] & k_mask[None, :]
            block = tl.load(src_blk_ptrs, mask=mask)
            if has_coeff:
                block *= c
            tl.store(tgt_blk_ptrs, block, mask=mask)
        src_blk_ptrs += BLOCK_K * stride_sk
        tgt_blk_ptrs += BLOCK_K * stride_ti


@torch.library.custom_op("flame_scattermoe::bincount", mutates_args={})
def compileable_bincount(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return x.bincount(minlength=minlength)


@compileable_bincount.register_fake
def _(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return torch.empty(minlength, dtype=torch.long, device=x.device)


def flatten_sort_count(expert_idxs: torch.Tensor, num_experts: int):
    with torch.no_grad():
        flattened_expert_idxs = expert_idxs.flatten()
        sorted_expert_idxs, sorted_scattered_idxs = torch.sort(flattened_expert_idxs)
        expert_counts = compileable_bincount(flattened_expert_idxs, minlength=num_experts)
        expert_offsets = expert_counts.cumsum(-1)
        return sorted_expert_idxs, sorted_scattered_idxs, expert_offsets


class ParallelLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        expert_weights: torch.Tensor,
        k: int,
        sorted_expert_idxs: torch.Tensor,
        sorted_scattered_idxs: torch.Tensor,
        expert_offsets: torch.Tensor,
        expert_biases: Optional[torch.Tensor] = None,
        gates: Optional[torch.Tensor] = None,
        grouped_in: bool = False,
        grouped_out: bool = False,
    ):
        with torch.device(x.device):
            output = scatter2scatter(
                x=x,
                w=expert_weights,
                b=expert_biases,
                k=k,
                sorted_expert_idxs=sorted_expert_idxs,
                sorted_scattered_idxs=sorted_scattered_idxs,
                x_grouped=grouped_in,
                y_grouped=grouped_out,
            )
            if gates is not None:
                output_expanded = output.view(gates.size(0), gates.size(1), output.size(-1))
                output = (gates.unsqueeze(1) @ output_expanded).squeeze(1)
            else:
                output_expanded = None

            ctx.save_for_backward(
                x,
                expert_weights,
                expert_biases,
                sorted_expert_idxs,
                sorted_scattered_idxs,
                expert_offsets,
                gates,
                output_expanded,
            )
            ctx.grouped_in = grouped_in
            ctx.grouped_out = grouped_out
            ctx.k = k
        return output

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        with torch.device(grad_out.device):
            (
                x,
                expert_weights,
                expert_biases,
                sorted_expert_idxs,
                sorted_scattered_idxs,
                expert_offsets,
                gates,
                output_expanded,
            ) = ctx.saved_tensors
            k = ctx.k
            grouped_in = ctx.grouped_in
            grouped_out = ctx.grouped_out

            if gates is not None:
                d_gates = (output_expanded @ grad_out.unsqueeze(-1)).squeeze(-1)
                gates_flat = gates.flatten()
                gate_fan = gates.size(1)
                grouped_grad_out = output_expanded.flatten(0, 1)
            else:
                d_gates = None
                gates_flat = None
                gate_fan = 1
                grouped_grad_out = None

            if grouped_out:
                grouped_grad_out = grad_out
            else:
                grouped_grad_out = group(
                    grad_out,
                    sorted_scattered_idxs,
                    fan_out=gate_fan,
                    coeff=gates_flat,
                    out=grouped_grad_out,
                )
            if grouped_in:
                grouped_x = x
                d_expanded_input = None
            else:
                grouped_x = group(x, sorted_scattered_idxs, fan_out=k)
                d_expanded_input = grouped_x

            d_weights, d_biases = group_bwd_w(
                dy=grouped_grad_out,
                x=grouped_x,
                expert_offsets=expert_offsets,
                num_experts=expert_weights.size(0),
                has_bias=expert_biases is not None,
            )

            d_expanded_input = scatter2scatter(
                x=grouped_grad_out,
                x_grouped=True,
                w=expert_weights.permute(0, 2, 1),
                sorted_expert_idxs=sorted_expert_idxs,
                sorted_scattered_idxs=sorted_scattered_idxs,
                k=1,
                y_grouped=grouped_in,
                out=d_expanded_input,
            )

            if k == 1:
                d_input = d_expanded_input
            else:
                d_input = d_expanded_input.view(x.size(0), k, d_expanded_input.size(-1)).sum(-2)
        return (
            d_input,
            d_weights,
            None,
            None,
            None,
            None,
            d_biases,
            d_gates,
            None,
            None,
        )


def parallel_linear(
    inputs: torch.Tensor,
    expert_weights: torch.Tensor,
    k: int,
    sorted_expert_idxs: torch.Tensor,
    sorted_scattered_idxs: torch.Tensor,
    expert_offsets: torch.Tensor,
    expert_biases: Optional[torch.Tensor] = None,
    gates: Optional[torch.Tensor] = None,
    grouped_in: bool = False,
    grouped_out: bool = False,
) -> torch.Tensor:
    return ParallelLinear.apply(
        inputs,
        expert_weights,
        k,
        sorted_expert_idxs,
        sorted_scattered_idxs,
        expert_offsets,
        expert_biases,
        gates,
        grouped_in,
        grouped_out,
    )
