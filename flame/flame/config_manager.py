# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import sys
from collections import defaultdict
from typing import Tuple

import torch

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from torchtitan.tools.logging import logger

TORCH_DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def string_list(raw_arg):
    """Comma-separated string list argument."""
    return [s.strip() for s in raw_arg.split(",") if s.strip()]


def check_string_list_argument(args_dict: dict[str, any], fullargname: str):
    section, name = fullargname.split(".")
    # Split string list which are still raw strings.
    if (
        section in args_dict
        and name in args_dict[section]
        and isinstance(args_dict[section][name], str)
    ):
        sec = args_dict[section]
        sec[name] = string_list(sec[name])


class JobConfig:
    """
    A helper class to manage the train configuration.
    Semantics:
    - Default config is loaded from a toml file. If no toml file is provided,
    then the default config is loaded from argparse defaults.
    - if toml file has missing keys, they are filled with argparse defaults.
    - if additional explicit cmd args are provided in addition to the toml
    file, they will override the toml config and the argparse defaults

    precedence order: cmdline > toml > argparse default

    Arg parsing semantics:

    Each argument starts with <prefix>_ which is the section name in the toml file
    followed by name of the option in the toml file. For ex,
    model.name translates to:
        [model]
        name
    in the toml file
    """

    def __init__(self):
        self.args_dict = None
        # main parser
        self.parser = argparse.ArgumentParser(description="torchtitan arg parser.")

        self.parser.add_argument(
            "--job.config_file",
            type=str,
            default=None,
            help="Job config file",
        )

        # job level configs
        self.parser.add_argument(
            "--job.dump_folder",
            type=str,
            default="./torchtitan/outputs",
            help="Folder to dump job outputs",
        )
        self.parser.add_argument(
            "--job.description",
            type=str,
            default="default job",
            help="Description of the job",
        )
        self.parser.add_argument(
            "--job.use_for_integration_test",
            action="store_true",
            help="Add this config to the integration test suite",
        )
        self.parser.add_argument(
            "--job.print_args",
            action="store_true",
            help="Print the args to terminal",
        )

        # model configs
        self.parser.add_argument(
            "--model.name",
            type=str,
            default="fla",
            help="Which model to train",
        )
        self.parser.add_argument(
            "--model.config",
            type=str,
            default="fla-hub/transformer-1.3B-100B",
            help="Path to the model config",
        )
        self.parser.add_argument(
            "--model.tokenizer_path",
            type=str,
            default="fla-hub/transformer-1.3B-100B",
            help="Tokenizer path",
        )
        self.parser.add_argument(
            "--model.converters",
            type=string_list,
            nargs="+",
            default=[],
            help="""
                Comma separated list of converters to apply to the model.
                For instance, the `float8` converter swaps `torch.nn.Linear`
                with `Float8Linear`. This feature requires you to install 'torchao'
                which can be found here: https://github.com/pytorch/ao
            """,
        )
        self.parser.add_argument(
            "--model.print_after_conversion",
            action="store_true",
            help="""
            If true, model definition will be printed to stdout after all model
            converters have been applied.
            """,
        )

        # profiling configs
        self.parser.add_argument(
            "--profiling.enable_profiling",
            action="store_true",
            help="Whether to enable pytorch profiler",
        )
        self.parser.add_argument(
            "--profiling.save_traces_folder",
            type=str,
            default="profile_traces",
            help="Trace files location",
        )
        self.parser.add_argument(
            "--profiling.profile_freq",
            type=int,
            default=10,
            help="How often to collect profiler traces, in iterations",
        )
        self.parser.add_argument(
            "--profiling.enable_memory_snapshot",
            action="store_true",
            help="Whether to dump memory snapshot",
        )
        self.parser.add_argument(
            "--profiling.save_memory_snapshot_folder",
            type=str,
            default="memory_snapshot",
            help="Memeory snapshot files location",
        )

        # optimizer configs
        self.parser.add_argument(
            "--optimizer.name", type=str, default="AdamW", help="Optimizer to use"
        )
        self.parser.add_argument(
            "--optimizer.eps",
            type=float,
            default=1e-8,
            help="Epsilon value for the optimizer.",
        )
        self.parser.add_argument(
            "--optimizer.lr", type=float, default=8e-4, help="Learning rate to use"
        )
        self.parser.add_argument(
            "--optimizer.beta1", type=float, default=0.9,
            help="Exponential moving average hyperparameters to use"
        )
        self.parser.add_argument(
            "--optimizer.beta2", type=float, default=0.95,
            help="Exponential moving average hyperparameters to use"
        )
        self.parser.add_argument(
            "--optimizer.weight_decay", type=float, default=0.1,
            help="Weight decay to use"
        )
        self.parser.add_argument(
            "--optimizer.implementation",
            type=str,
            default="fused",
            choices=["for-loop", "foreach", "fused"],
            help="""
            Specify which optimizer implementation to use:
            - 'fused': Use fused implementation (CUDA only) for best performance.
            - 'foreach': Use some horizontal fusion of tensors for better performance.
            - 'for-loop': Use the default implementation for the optimizer (slowest).
            - more info: https://pytorch.org/docs/stable/optim.html
            """,
        )
        self.parser.add_argument(
            "--optimizer.early_step_in_backward",
            action="store_true",
            help="""
            Whether to apply optimizer in the backward. Caution, optimizer_in_backward
            is not compatible with gradients clipping, users should not call
            register_post_accumulate_grad_hook after the optimizer is built.""",
        )
        # TODO (alex): fine grained lr for different optimizers
        # TODO (alex): warmup for muon momentum
        self.parser.add_argument(
            "--optimizer.enable_muon",
            action="store_true",
            help="Whether to apply muon for matrix",
        )
        self.parser.add_argument(
            "--optimizer.muon_momentum", type=float, default=0.95, help="Momentum to use in muon"
        )
        self.parser.add_argument(
            "--optimizer.use_distributed_muon",
            action="store_true",
            help="Use distributed muon (allgather-based) instead of parallel muon (all2all-based). "
                 "More stable for multi-node training at the cost of redundant computation.",
        )
        self.parser.add_argument(
            "--optimizer.decouple_aux",
            action="store_true",
            help="Decouple the optimizer update for the auxiliary loss. When set, the trainer "
                 "runs two backward passes per micro-batch (one for the LM loss, one for the raw "
                 "aux loss) and applies two optimizer instances independently from the same pre-step "
                 "weights, then combines the updates as p <- p - (delta_lm + aux_loss_coef * delta_aux). "
                 "Weight decay is applied only by the LM-loss optimizer; the aux-loss optimizer uses WD=0. "
                 "Ignored for aux_loss_type in {loss_free, loss_free_exploration} since their aux loss "
                 "is logging-only.",
        )
        # ----- Hyperball (post-step Frobenius projection) -----
        # See custom_components/hyperball.py for the math. This is a
        # post-step hook (NOT a separate optimizer): after every optimizer
        # step, each constrained 2-D weight is projected back
        # onto the Frobenius hypersphere of radius ||p_init||_F.
        # For 3-D MoE tensors the projection is per-expert.
        self.parser.add_argument(
            "--optimizer.enable_hyperball",
            action="store_true",
            help="Enable the Hyperball post-step projection: after each optimizer step, "
                 "rescale each constrained 2-D / 3-D weight back to its initial Frobenius "
                 "norm (per-expert for 3-D MoE tensors). Pairs naturally with AdamW or Muon.",
        )
        self.parser.add_argument(
            "--optimizer.hyperball_include_experts",
            dest="optimizer.hyperball_include_experts",
            action="store_true", default=True,
            help="Include 3-D MoE expert tensors in the hyperball-constrained set "
                 "(default: True; per-expert Frobenius projection). Pass "
                 "--optimizer.no_hyperball_include_experts to constrain only 2-D weights.",
        )
        self.parser.add_argument(
            "--optimizer.no_hyperball_include_experts",
            dest="optimizer.hyperball_include_experts",
            action="store_false",
            help="Exclude 3-D MoE expert tensors from hyperball; only 2-D weights are "
                 "constrained. Useful as an ablation against the per-expert default.",
        )

        self.parser.add_argument(
            "--optimizer.geo_proj_lr_mult", type=float, default=1.0,
            help="Learning-rate multiplier on the geometric-router low-rank "
                 "routing projection W (the X-MoE d_e matrix, FQN substring "
                 "'geo_router.proj.'). When != 1.0, that weight is split into "
                 "its own Muon param group with lr = optimizer.lr * this value; "
                 "the WSD/cosine schedule SHAPE is unchanged because LambdaLR "
                 "scales every group by its own initial_lr. Default 1.0 = the "
                 "projection trains at the same base LR as the rest of the Muon "
                 "set. Only the Muon (--optimizer.enable_muon) container honours "
                 "this; it is a no-op for plain AdamW.",
        )
        # lr scheduler configs
        self.parser.add_argument(
            "--lr_scheduler.warmup_steps",
            type=int,
            default=200,
            help="Steps for lr scheduler warmup, normally 1/5 of --training.steps",
        )
        self.parser.add_argument(
            "--lr_scheduler.decay_ratio",
            type=float,
            default=None,
            help="""
            Controls the proportion of the training steps allocated to the learning rate decay phase.

            If `None`, the learning rate will begin decaying immediately after the warmup period.
            Otherwise, the learning rate will remain stable after the warmup period and
            only start decaying during the last `decay_ratio` portion of the total training steps.

            This is known as the Warmup-Stable-Decay (WSD) schedule, as described in https://arxiv.org/abs/2404.06395.
            """,
        )
        self.parser.add_argument(
            "--lr_scheduler.decay_type",
            type=str,
            default="linear",
            choices=["linear", "sqrt", "cosine"],
            help="""
            Learning rate decay type to use during training:
            - 'linear': linearly decays learning rate from initial to final value
            - 'sqrt': decays learning rate following a 1 minus square root curve
            - 'cosine': smoothly decays learning rate following a cosine curve
            """,
        )
        self.parser.add_argument(
            "--lr_scheduler.lr_min",
            type=float,
            default=0.0,
            help="""
            Min lr ratio for lr scheduler (relative value).

            If provided, the range of decay factor is scaled from 1 to `lr_min`
            to ensure the learning rate does not drop below `optimizer.lr * lr_scheduler.lr_min`.

            Note: If `lr_min_absolute` is set, this parameter is ignored.
            """,
        )
        self.parser.add_argument(
            "--lr_scheduler.lr_min_absolute",
            type=float,
            default=None,
            help="""
            Absolute minimum learning rate value.

            If provided, the learning rate will decay to this absolute value instead of
            using the relative `lr_min` ratio. This takes precedence over `lr_min`.

            Example: --lr_scheduler.lr_min_absolute 1e-5 will decay LR to exactly 1e-5.
            """,
        )

        # training configs
        self.parser.add_argument(
            "--training.batch_size", type=int, default=8, help="Batch size"
        )
        self.parser.add_argument(
            "--training.seq_len", type=int, default=2048, help="Sequence length"
        )
        self.parser.add_argument(
            "--training.context_len",
            type=int,
            default=2048,
            help="Max length allowed for each sequence",
        )
        self.parser.add_argument(
            "--training.varlen",
            action="store_true",
            help="Whether to take sequences of variable length as input",
        )
        self.parser.add_argument(
            "--training.gradient_accumulation_steps",
            type=int,
            default=1,
            help="Number of steps to accumulate gradients before updating parameters",
        )
        self.parser.add_argument(
            "--training.steps",
            type=int,
            default=10000,
            help="How many train steps to run",
        )
        self.parser.add_argument(
            "--training.max_norm",
            type=float,
            default=1.0,
            help="Max norm for gradient clipping",
        )
        self.parser.add_argument(
            "--training.skip_nan_inf",
            action="store_true",
            help="Skip batch updates when NaN or INF gradients are encountered during training",
        )
        self.parser.add_argument(
            "--training.dataset",
            default="datasets/nemotron-cc-v2/d003_group_shuffle_seed42_full_20260721T013000Z",
            help="Dataset to use, with comma separated values",
        )
        self.parser.add_argument(
            "--training.dataset_name",
            default=None,
            help="The name of the dataset config, with comma separated values if provided",
        )
        self.parser.add_argument(
            "--training.dataset_split",
            default=None,
            help="Dataset split to use, with comma separated values if provided",
        )
        self.parser.add_argument(
            "--training.data_dir",
            default=None,
            help="Data dirs to use, with comma separated values if provided",
        )
        self.parser.add_argument(
            "--training.data_files",
            default=None,
            help="Data files to use, with comma separated values if provided",
        )
        self.parser.add_argument(
            "--training.data_probs",
            default=None,
            help="Data sampling probabilities, with comma separated values if provided",
        )
        self.parser.add_argument(
            "--training.streaming",
            action="store_true",
            help="Whether to load dataset in streaming mode, used for huge dataset",
        )
        self.parser.add_argument(
            "--training.replay_streaming_dataloader",
            action="store_true",
            help=(
                "When resuming a streaming-mode run from a checkpoint, drain "
                "``train_state.step * gradient_accumulation_steps`` batches from the "
                "freshly-built data iterator (no forward/backward) so the data "
                "position matches what the original run had consumed. Useful when "
                "the saved streaming dataloader state can't reliably be resumed and "
                "you want the replay to land at a known data position. Pair with "
                "``--checkpoint.exclude_from_loading dataloader`` so the iterator "
                "starts from a deterministic seed-driven position."
            ),
        )
        self.parser.add_argument(
            "--training.canonical_global_token_stream",
            action="store_true",
            help=(
                "Use the I002 canonical global parquet token stream instead of "
                "the Hugging Face world-size sharded iterable dataset."
            ),
        )
        self.parser.add_argument(
            "--training.canonical_global_token_stream_shuffle",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Enable seeded runtime row-group and row shuffling inside the I002 "
                "canonical global parquet token stream. Use "
                "--no-training.canonical_global_token_stream_shuffle for offline-shuffled "
                "manifests that must be read sequentially."
            ),
        )
        self.parser.add_argument(
            "--training.streaming_shuffle",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Enable seeded shuffle for the generic Hugging Face streaming "
                "loader. Use --no-training.streaming_shuffle for sequential "
                "streaming reads while preserving OnlineTokenizedIterableDataset "
                "packing."
            ),
        )
        self.parser.add_argument(
            "--training.shuffle_buffer_size",
            type=int,
            default=1024,
            help="Buffer size for shuffle in streaming mode. Larger buffer provides better randomness but uses more memory.",
        )
        self.parser.add_argument(
            "--training.parquet_prefetch_limit",
            type=int,
            default=1,
            help="Number of Parquet chunks to prefetch in background (streaming mode). Higher values use more memory but reduce I/O stalls.",
        )
        self.parser.add_argument(
            "--training.parquet_range_size_mb",
            type=int,
            default=32,
            help="Parquet read buffer size in MiB (streaming mode). Larger values (e.g., 128) reduce request overhead but use more memory.",
        )
        self.parser.add_argument(
            "--training.num_workers",
            type=int,
            default=32,
            help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
        )
        self.parser.add_argument(
            "--training.prefetch_factor",
            type=int,
            default=2,
            help="Number of batches loaded in advance by each worker."
            "2 means there will be a total of 2 * num_workers batches prefetched across all workers.",
        )
        self.parser.add_argument(
            "--training.data_parallel_replicate_degree",
            type=int,
            default=1,
            help="""
            The `data_parallel_replicate_degree` argument specifies the degree of
            data parallelism for weight replication. When this value is greater
            than 1, weights will be replicated across `data_parallel_replicate_degree`
            ranks. If `data_parallel_shard_degree` is also greater than 1, the parallelism
            method used is HSDP (Hybrid Sharded Data Parallelism). Otherwise, the
            parallelism method used is DDP (Distributed Data Parallelism).
            1 means disabled.""",
        )
        self.parser.add_argument(
            "--training.enable_expert_parallel",
            action="store_true",
            help="Whether to enable expert parallelization for MoE layers. Now by default, experts are evenly split across replicate.",
        )
        self.parser.add_argument(
            "--training.data_parallel_shard_degree",
            type=int,
            default=-1,
            help="""
            The `data_parallel_shard_degree` argument specifies the degree of data
            parallelism for weight sharding. When this value is greater than 1, weights
            will be sharded across `data_parallel_shard_degree` ranks. If
            `data_parallel_replicate_degree` is also greater than 1, the parallelism
            method used is HSDP (Hybrid Sharded Data Parallelism).  Otherwise, the
            parallelism method used is FSDP (Fully Sharded Data Parallelism).

            -1 means leftover ranks will be used (After DP_REPLICATE/SP/PP). Note that
            only `data_parallel_shard_degree` can be negative. 1 means disabled.""",
        )
        self.parser.add_argument(
            "--training.enable_cpu_offload",
            action="store_true",
            help="""
            Whether to apply CPU offloading of parameters, gradients, and optimizer states in FSDP""",
        )
        self.parser.add_argument(
            "--training.tensor_parallel_degree",
            type=int,
            default=1,
            help="Tensor Parallelism degree. 1 means disabled.",
        )
        self.parser.add_argument(
            "--training.disable_loss_parallel",
            action="store_true",
            help="Whether to apply loss parallel when sequence parallel is enabled",
        )
        self.parser.add_argument(
            "--training.fsdp_reshard_after_forward",
            type=str,
            default="default",
            choices=["default", "always", "never"],
            help="""
            `reshard_after_forward` specifies the policy for applying `reshard_after_forward`
            within an FSDP setup. `reshard_after_forward` controls parameter behavior after forward,
            trading off memory and communication. See torch's `fully_shard` API for more documentation
            on `reshard_after_forward`.
            The supported policies include "default", "always" and "never":
            - "default" applies default resharding behavior, implementing "smart defaults" for known optimal
              scenarios.
            - "always" will enable `reshard_after_forward` for all forward passes.
            - "never" will disable `reshard_after_forward` for all forward passes.
            """,
        )
        self.parser.add_argument(
            "--training.mixed_precision_param",
            type=str,
            default="bfloat16",
            choices=["bfloat16", "float32"],
            help="""
                torch dtype to use for parameters when applying mixed precision via fully_shard or torch.autocast.
                This feature takes effect via fully_shard when data_parallel_shard_degree > 1 or
                context_parallel_degree > 1; it takes effect via torch.autocast when data_replicate_degree >= 1
                and no other parallelism is enabled, i.e. under DDP or single-device training.
            """,
        )
        self.parser.add_argument(
            "--training.mixed_precision_reduce",
            type=str,
            default="float32",
            choices=["float32"],
            help="""
                torch dtype to use for reductions when applying mixed precision via FSDP.
                This feature only takes effect when data_parallel_shard_degree > 1
            """,
        )
        self.parser.add_argument(
            "--training.compile",
            action="store_true",
            help="Whether to compile the model",
        )
        self.parser.add_argument(
            "--training.gc_freq",
            type=int,
            default=50,
            help="Python garbage control scheduling interval, in steps",
        )
        self.parser.add_argument(
            "--training.seed",
            type=int,
            default=42,
            help="Choose the base RNG seed used for training",
        )
        self.parser.add_argument(
            "--training.deterministic",
            action="store_true",
            help="Use deterministic algorithms wherever possible, may be slower",
        )
        # metrics configs
        self.parser.add_argument(
            "--metrics.log_freq",
            type=int,
            default=10,
            help="How often to log metrics to TensorBoard, in iterations",
        )
        self.parser.add_argument(
            "--metrics.enable_tensorboard",
            action="store_true",
            help="Whether to log metrics to TensorBoard",
        )
        self.parser.add_argument(
            "--metrics.disable_color_printing",
            action="store_true",
            help="Whether to disable color printing in logs",
        )
        self.parser.add_argument(
            "--metrics.save_tb_folder",
            type=str,
            default="tb",
            help="Folder to dump TensorBoard states",
        )
        self.parser.add_argument(
            "--metrics.save_for_all_ranks",
            action="store_true",
            default=False,
            help="""
                Whether to save TensorBoard/Wandb metrics only for rank 0 or for all ranks.
                When this option is False and pipeline_parallel_degree is > 1, the metrics
                component uses the 0th rank of the last stage pipeline group, which is the
                only stage that computes loss metrics.
            """,
        )
        self.parser.add_argument(
            "--metrics.enable_wandb",
            action="store_true",
            help="Whether to log metrics to Weights & Biases",
        )
        self.parser.add_argument(
            "--metrics.enable_pes",
            action="store_true",
            help="Whether to log Pairwise Expert Similarity (PES) metrics for MoE models",
        )
        self.parser.add_argument(
            "--metrics.pes_token_sample_size",
            type=int,
            default=64,
            help=(
                "Number of local tokens to sample per forward pass for exact PES computation. "
                "Use <= 0 to evaluate all local tokens, which can be expensive."
            ),
        )
        self.parser.add_argument(
            "--metrics.pes_log_per_layer",
            action="store_true",
            help="Whether to log PES for each MoE layer in addition to summary metrics",
        )
        self.parser.add_argument(
            "--metrics.pes_on_validation_anchor",
            default=False,
            action=argparse.BooleanOptionalAction,
            help=(
                "Compute PES / centroidal-convergence metrics on the FIXED "
                "validation-anchor batch (the same held-out, seeded token set "
                "used by the routing-disagreement probe, sized by "
                "--metrics.router_health_anchor_tokens) via one extra no-grad "
                "forward per log step, instead of subsampling each live training "
                "micro-batch. Lower-variance and held-out, so the PES/centroidal "
                "curves reflect model change rather than batch noise and are "
                "directly comparable across runs. Also emits a held-out "
                "router_health/val_override_rate. Requires --validation.data_files; "
                "when those are unset this silently falls back to live per-batch "
                "PES. Default: False."
            ),
        )
        self.parser.add_argument(
            "--metrics.enable_routing_variance",
            action="store_true",
            help="Whether to log routing variance metric for MoE models",
        )
        self.parser.add_argument(
            "--metrics.enable_load_balance",
            action="store_true",
            help="Whether to log MoE EMA load-balance (max/min/std) metrics for moe_transformer",
        )
        self.parser.add_argument(
            "--metrics.router_health",
            default=True,
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether to log router-health diagnostics for moe_transformer: "
                "(1) BSR (Bias-to-Score Ratio, loss-free types only) and "
                "(2) Routing Disagreement (Temporal Disagreement of the top-k "
                "expert set on a fixed anchor batch sampled from the validation "
                "set). During training, "
                "mean SimBal is always logged as router_health/router_orth_loss; "
                "when orth_loss_coef > 0 it is also logged under loss/orth_* and "
                "folded out of the reported loss/lm_loss decomposition. "
                "BSR and disagreement are logged "
                "as a single mean value across MoE layers under router_health/* "
                "at the regular wandb log frequency. Default: True. "
                "Pass --metrics.no-router_health to disable."
            ),
        )
        self.parser.add_argument(
            "--metrics.router_health_anchor_tokens",
            type=int,
            default=256,
            help=(
                "Number of anchor tokens used by the routing-disagreement probe. "
                "Drawn with a fixed seed from the first validation batch (or the "
                "first training batch as a fallback) and frozen for the run."
            ),
        )
        self.parser.add_argument(
            "--metrics.router_health_anchor_seed",
            type=int,
            default=1234,
            help=(
                "Seed used to randomly sample anchor token positions from the "
                "first validation batch for the routing-disagreement probe."
            ),
        )
        self.parser.add_argument(
            "--metrics.router_health_disagreement",
            default=False,
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether to run the routing-disagreement probe (extra no-grad "
                "forward over a fixed anchor batch + per-layer Temporal "
                "Disagreement tracking: the mean fraction of each token's top-k "
                "routed-expert SET that changes between probes, 1 - intersection). "
                "BSR is unaffected by this flag. ENABLED BY DEFAULT via the "
                "ROUTER_HEALTH_DISAGREEMENT env var (default on); this argparse "
                "flag only UPGRADES that decision and cannot disable it -- set "
                "ROUTER_HEALTH_DISAGREEMENT=0 to turn the probe off. Has no "
                "effect when --metrics.no-router_health is also set."
            ),
        )
        # Deprecated alias for --metrics.router_health_disagreement, kept so
        # existing launch commands / configs that pass the old flag still enable
        # the probe (now reporting Temporal Disagreement). train.py reads both
        # dests. Prefer --metrics.router_health_disagreement.
        self.parser.add_argument(
            "--metrics.router_health_persistence",
            default=False,
            action=argparse.BooleanOptionalAction,
            help=argparse.SUPPRESS,
        )
        # validation configs (post-training held-out evaluation)
        self.parser.add_argument(
            "--validation.enabled",
            action="store_true",
            help=(
                "Master on/off switch for the post-training validation pass. "
                "When set, after training completes the model is evaluated on "
                "validation.data_files and val/* metrics are logged to W&B."
            ),
        )
        self.parser.add_argument(
            "--validation.only",
            action="store_true",
            help=(
                "Validation-only mode: load the checkpoint, run the held-out "
                "validation pass, and exit WITHOUT running any training steps. "
                "Implies --validation.enabled. Use with --checkpoint.load_step "
                "(default -1 = latest) to evaluate any finished training run."
            ),
        )
        self.parser.add_argument(
            "--validation.dataset",
            type=str,
            default=None,
            help="Validation dataset path. If unset, falls back to --training.dataset.",
        )
        self.parser.add_argument(
            "--validation.dataset_name",
            type=str,
            default=None,
            help="Validation dataset config name. If unset, falls back to --training.dataset_name.",
        )
        self.parser.add_argument(
            "--validation.dataset_split",
            type=str,
            default=None,
            help="Validation dataset split. If unset, falls back to --training.dataset_split.",
        )
        self.parser.add_argument(
            "--validation.data_files",
            type=str,
            default=None,
            help=(
                "Comma-separated list of data files (relative to validation.dataset) "
                "to use as the held-out validation set. Required when --validation.enabled is set."
            ),
        )
        self.parser.add_argument(
            "--validation.data_dir",
            type=str,
            default=None,
            help="Optional data_dir for the validation dataset (forwarded to HF load_dataset).",
        )
        self.parser.add_argument(
            "--validation.tokens",
            type=int,
            default=100_000_000,
            help="Maximum number of validation tokens to evaluate. Default: 100M.",
        )
        self.parser.add_argument(
            "--validation.batch_size",
            type=int,
            default=0,
            help="Per-device validation batch size. 0 means use --training.batch_size.",
        )
        self.parser.add_argument(
            "--validation.seq_len",
            type=int,
            default=0,
            help="Validation sequence length. 0 means use --training.seq_len.",
        )
        self.parser.add_argument(
            "--validation.pes_token_sample_size",
            type=int,
            default=1024,
            help=(
                "Token sample size for PES on the validation set. Larger than the "
                "training default (64) to give a tighter PES estimate. PES is "
                "O(sample^2 * d_model) per layer."
            ),
        )
        self.parser.add_argument(
            "--validation.enable_pes",
            action="store_true",
            help="Whether to compute PES metrics during the validation pass.",
        )
        self.parser.add_argument(
            "--validation.enable_routing_variance",
            action="store_true",
            help="Whether to compute routing-variance metrics during the validation pass.",
        )
        self.parser.add_argument(
            "--validation.enable_load_balance",
            action="store_true",
            help="Whether to compute EMA load-balance (max/min/std) metrics during the validation pass.",
        )
        self.parser.add_argument(
            "--validation.seed",
            type=int,
            default=1234,
            help="RNG seed for the validation dataloader (separate from training seed).",
        )
        self.parser.add_argument(
            "--validation.parquet_prefetch_limit",
            type=int,
            default=1,
            help="Parquet prefetch limit for streaming validation (mirrors training).",
        )
        self.parser.add_argument(
            "--validation.parquet_range_size_mb",
            type=int,
            default=32,
            help="Parquet read buffer (MiB) for streaming validation (mirrors training).",
        )
        self.parser.add_argument(
            "--validation.num_workers",
            type=int,
            default=2,
            help="Number of dataloader workers for the validation pass.",
        )
        self.parser.add_argument(
            "--experimental.enable_async_tensor_parallel",
            action="store_true",
            help="Whether to apply async tensor parallel (currently only effective when compile is enabled)",
        )
        self.parser.add_argument(
            "--experimental.pipeline_parallel_degree",
            type=int,
            default=1,
            help="""
                Pipeline Parallelism degree, or number of ranks. 1 means disabled.
                If using looped schedules, this still specifies the number of physical ranks, not the number
                of stages.  Stages per rank are inferred from split points degree, and schedule.""",
        )
        self.parser.add_argument(
            "--experimental.pipeline_parallel_split_points",
            type=string_list,
            nargs="+",
            default=[],
            help="""
                Specify comma-separated names of modules to use as the beginning of a split point.

                e.g. "layers.0,layers.2" will cause the model to be split into 3 stages,
                the first containing all the layers up to layers.0,
                the second containing layers.0 and up to layers.2,
                the third containing layers.2 and all the remaining layers.

                Note: fully-automated splitting may be enabled in the future,
                but currently the split points must be specified manually.""",
        )
        self.parser.add_argument(
            "--experimental.pipeline_parallel_schedule",
            type=str,
            default="1F1B",
            help="""
                Specify the Pipeline Parallel schedule to use. The supported schedules are:
                https://github.com/pytorch/pytorch/blob/de4c2a3b4e89d96334dc678d1c3f2ae51a6630a0/torch/distributed/pipelining/schedules.py#L2161.
                The schedule must be compatible with the split points and stages_per_rank.

                Looped schedules (e.g. Interleaved1F1B) require specifying pipeline_parallel_degree = number of ranks,
                and split_points = number of stages - 1
                """,
        )
        self.parser.add_argument(
            "--experimental.pipeline_parallel_schedule_csv",
            type=str,
            default="",
            help="""
                Specify the path to the pipeline parallel schedule csv file to use.
                The pipeline_parallel_schedule argument must be either
                PipelineScheduleSingle, PipelineScheduleMulti, or _PipelineScheduleRuntime.
            """,
        )

        self.parser.add_argument(
            "--experimental.pipeline_parallel_microbatches",
            type=int,
            default=None,
            help="""
                How many microbatches to split the global training batch into when using pipeline parallelism.

                The global training batch size must be evenly divisible by the number of microbatches.

                The default value will be the number of pipeline stages, if unspecified.
            """,
        )
        self.parser.add_argument(
            "--experimental.enable_compiled_autograd",
            action="store_true",
            help="Enable CompiledAutograd to compile the backward.",
        )
        self.parser.add_argument(
            "--experimental.context_parallel_degree",
            type=int,
            default=1,
            help="Context parallelism degree. 1 means disabled.",
        )
        self.parser.add_argument(
            "--experimental.context_parallel_rotate_method",
            type=str,
            default="allgather",
            help="""
                The collective to use in context parallel SDPA for kv shards exchange.

                'allgather' means to all-gather all kv shards on ranks after the first sub-SDPA computation,

                'alltoall' means to all-to-all shuffle the kv shards.

                The default value is 'allgather'.
            """,
        )
        # I'm not particularly fond of this. Users can choose to write their own wrapper
        # module and import TorchTitan training loop and execute it, which look cleaner.
        # One reason to provide this option is to allow users to use the existing run script.
        # While the script is pretty trivial now, we may add more logic when integrating
        # with TorchFT.
        # This option is subject to change and may be deleted in the future.
        self.parser.add_argument(
            "--experimental.custom_model_path",
            type=str,
            default="",
            help="""
                The --custom_model_path option allows to specify a custom path to a model module
                that is not natively implemented within TorchTitan.
                Acceptable values are the file system path to the module (e.g., my_models/model_x)
                dotted import module  (e.g., some_package.model_x).
            """,
        )
        # checkpointing configs
        self.parser.add_argument(
            "--checkpoint.enable_checkpoint",
            action="store_true",
            help="Whether to enable checkpoint",
        )
        self.parser.add_argument(
            "--checkpoint.folder",
            type=str,
            default="checkpoint",
            help="""
                The folder to store the checkpoints.
                When enable_checkpoint is set to true, checkpoints will be in {--job.dump_folder}/{--checkpoint.folder}.
            """,
        )
        self.parser.add_argument(
            "--checkpoint.initial_load_path", type=str, default=None,
            help="""
                This option specifies the path to the initial checkpoint to load, which is
                particularly useful for resuming training from a previous run with a
                different output path or when loading a checkpoint from a pre-trained model.
                If the checkpoint folder for the current run is not empty,
                located at {--job.dump_folder}/{--checkpoint.folder}, this option will be ignored.
                This feature allows users to load an initial checkpoint from a different folder and
                continue training, saving new checkpoints to the specified folder without affecting
                the existing ones.

                Note that the path should contain the full path to the checkpoint folder,
                including the step number, if any; for example,
                "//pre_train/checkpoints/llama3/llama3_8b/step_10000".
                """
        )
        self.parser.add_argument(
            "--checkpoint.initial_load_model_weights_only",
            dest='checkpoint.initial_load_model_weights_only', action="store_true", default=True,
            help="""
                This option specifies if only the model weights should be loaded during the initial
                checkpoint load. The option is only used when `initial_load_path` is specified, and
                only applies to a model_weights_only checkpoint. Loading a periodic checkpoint
                may lead to unexpected behavior if this option is set to True.
                If False, the checkpoint at `initial_load_path` is treated as a standard training
                checkpoint, including optimizer and training states.
                The default setting for this option is True. Note that you will have to use
                `--checkpoint.no_initial_load_model_weights_only` to override the default setting.
            """
        )
        self.parser.add_argument(
            "--checkpoint.no_initial_load_model_weights_only",
            dest='checkpoint.initial_load_model_weights_only', action="store_false",
        )
        self.parser.add_argument(
            "--checkpoint.initial_load_sv_normalize",
            type=str,
            default="none",
            choices=["none", "spectral", "random", "constant_one"],
            help="""
                Pre-phase-2 singular-value normalization, applied once
                immediately after loading the checkpoint at
                --checkpoint.initial_load_path and before training begins.
                Only effective when --checkpoint.initial_load_path is set.
                  none     : no-op (default).
                  spectral : rescale every constrained weight matrix W so
                             ||W||_2 = R, where R depends on (d_out, d_in)
                             via --checkpoint.initial_load_sv_norm_radius_mode
                             and --checkpoint.initial_load_sv_norm_radius_scaler
                             (same formulas as MuonSpectralSphere).
                  random   : SVD W = U S V^T, replace each singular value
                             with an iid sample from U(0, 2R) (mean = R),
                             then rebuild W. Keeps the singular subspaces
                             from the phase-1 checkpoint but randomizes the
                             spectrum. Seed via
                             --checkpoint.initial_load_sv_norm_random_seed.
                Scope mirrors Muon's default_is_muon predicate: 2-D attention
                / FFN / router weights and 3-D MoE expert tensors (per-expert);
                embeddings, lm_head, and norm parameters are skipped.
            """,
        )
        self.parser.add_argument(
            "--checkpoint.initial_load_sv_norm_radius_mode",
            type=str,
            default="spectral_mup",
            choices=["spectral_mup", "spectral_kaiming", "align_adam_rms"],
            help="Radius mode for spectral SV normalization. See custom_components/muon_spectral_sphere._compute_R.",
        )
        self.parser.add_argument(
            "--checkpoint.initial_load_sv_norm_radius_scaler",
            type=float,
            default=1.0,
            help="Per-matrix radius scaler c. R = c * f(d_out, d_in) for the selected radius mode.",
        )
        self.parser.add_argument(
            "--checkpoint.initial_load_sv_norm_random_seed",
            type=int,
            default=0,
            help="Seed for the 'random' SV init method. Same seed across ranks (the full tensor is replicated before write-back, so spectra must match).",
        )
        self.parser.add_argument(
            "--checkpoint.interval",
            type=int,
            default=500,
            help="Checkpointing interval in steps.",
        )
        self.parser.add_argument(
            "--checkpoint.last_save_model_weights_only",
            action="store_true",
            help="""
                When last_save_model_weights_only=True, only model weights will be saved at the end of training,
                the last save.  With this, checkpoints can be loaded using `torch.load(..., weights_only=True)`
                after conversion.  When last_save_model_weights_only=False, the full checkpoint will be saved.
                A full checkpoint includes model, optimizer and train_state, which can be used to resume training.
                The default value is false.
            """,
        )
        self.parser.add_argument(
            "--checkpoint.export_dtype",
            type=str,
            default="float32",
            choices=["float16", "bfloat16", "float32"],
            help="""
                Converts to the specified precision when training completes and model_weights_only=true.
                Currently supports float32, float16, and bfloat16.
                The default value is float32.
            """,
        )
        self.parser.add_argument(
            "--checkpoint.create_seed_checkpoint",
            action="store_true",
            help="""
                Initializes the full model without applying parallelisms, and then saves it as a seed checkpoint.
                Note: requires user to call train.py without specifying any parallelisms, e.g. NGPU=1.
                Could be implemented as a separate script, but this way shares more code.
            """,
        )
        self.parser.add_argument(
            "--checkpoint.async_mode",
            type=str,
            default="disabled",
            help="""
                Which async checkpoint mode to use. Currently there are 3 different modes.
                1. "disabled": synchronized checkpointing will be used.
                2. "async": torch.distributed.checkpoint.async_save will be used.
                3. "async_with_pinned_mem": this option utilizes a dedicated pinned memory
                   space and creates a separate process for faster GPU->CPU transfer
                   performance and eliminating GIL contention. The cost is increased CPU
                   memory usage. If insufficient CPU memory is available, performance may
                   degrade due to memory paging. For most users, "async" should suffice as
                   the performance overhead is typically small (on the order of tens of
                   seconds) compared to checkpointing frequency. This mode can be employed
                   to pursue near-zero checkpointing times (e.g., < 1 second) given
                   appropriate hardware support such as ample CPU memory and fast PCIe.

                "disabled" is the default mode.
            """,
        )
        self.parser.add_argument(
            "--checkpoint.keep_latest_k",
            type=int,
            default=0,
            help="""
                Keeps only the latest k checkpoints, and purging older ones. If 0, keep all checkpoints.
                0 is the default value. k cannot be 1 as the last one may be in the process of being
                saved. As a result, the metadata of the last one may not be ready yet.
            """,
        )
        self.parser.add_argument(
            "--checkpoint.load_step",
            type=int,
            default=-1,
            help="Load the checkpoint at the specified step. If -1, load the latest checkpoint.",
        )
        self.parser.add_argument(
            "--checkpoint.exclude_from_loading",
            type=string_list,
            nargs="*",
            default=[],
            help="""
                Exclude specific keys from being loaded from the checkpoint.
                Provide a comma-separated list of keys to exclude, e.g. 'optimizer,lr_scheduler,dataloader'.
                This will load the model only, excluding the specified keys.
            """,
        )
        # activation checkpointing configs
        self.parser.add_argument(
            "--activation_checkpoint.mode",
            type=str,
            default="selective",
            help="Type of activation checkpointing to use ['none', 'full', 'selective']",
        )
        self.parser.add_argument(
            "--activation_checkpoint.selective_ac_option",
            type=str,
            default="2",  # 2 = checkpoint every other layer
            help="""
                Selective activation checkpointing options ['int', 'op'].
                'int' (e.g., 2) for every nth layer, or 'op' for op level ac.
            """,
        )

        self.parser.add_argument(
            "--activation_offload.mode",
            type=str,
            default="none",
            help="""
                if we are using activation offload or not. Options are ['none', 'full'].
            """,
        )

        # float8 configs
        self.parser.add_argument(
            "--float8.enable_fsdp_float8_all_gather",
            action="store_true",
            help="Whether enable float8 all-gather in FSDP, recommended for tensorwise scaling",
        )
        self.parser.add_argument(
            "--float8.precompute_float8_dynamic_scale_for_fsdp",
            action="store_true",
            help="Whether precompute float8 scales dynamically for FSDP, recommended for tensorwise scaling",
        )
        self.parser.add_argument(
            "--float8.force_recompute_fp8_weight_in_bwd",
            action="store_true",
            help="""
            Whether to force the recomputation of FP8 weights during backward pass.
            When using FSDP with tensorwise scaling, it is recommended to enable
            `force_recompute_fp8_weight_in_bwd` to prevent saving unsharded FP8 weights
            for backward computation.
            """,
        )
        self.parser.add_argument(
            "--float8.recipe_name",
            type=str,
            default=None,
            choices=["tensorwise", "rowwise", "rowwise_with_gw_hp"],
            help="""
            If specified, creates float8 config from recipe name, valid choices are
            `tensorwise`, `rowwise` and `rowwise_with_gw_hp`.
            """,
        )

        # communications library settings
        self.parser.add_argument(
            "--comm.init_timeout_seconds",
            type=int,
            default=300,
            help="Timeout for communication operations, during initialization and first train step.",
        )
        self.parser.add_argument(
            "--comm.train_timeout_seconds",
            type=int,
            default=100,
            help=(
                "Timeout for communication operations after the first train step -- "
                "usually a tighter bound than during initialization."
            ),
        )
        self.parser.add_argument(
            "--comm.trace_buf_size",
            type=int,
            default=20000,
            help="Flight recorder ring buffer size, >0 means recording by default, 0 means disabled",
        )

        # memory estimation settings
        self.parser.add_argument(
            "--memory_estimation.enabled",
            help="Whether to estimate memory usage for FSDP",
            action="store_true",
        )

        self.parser.add_argument(
            "--memory_estimation.disable_fake_mode",
            help="Whether to estimate memory under FakeTensorMode",
            action="store_true",
        )

        self.parser.add_argument(
            "--fault_tolerance.enable",
            action="store_true",
            help="""
                Enable TorchFT integration. When TorchFT is enabled, HSDP will be used.
                And --fault_tolerance.data_parallel_replicate_degree should be 1 and
                --fault_tolerance.group_size will be used to control the maximum
                replicate group size as the replicate group size is dynamic.

                Note that this is still an experimental feature.
            """,
        )

        self.parser.add_argument(
            "--fault_tolerance.replica_id",
            type=int,
            default=0,
            help="The TorchFT replica ID of this run.",
        )

        self.parser.add_argument(
            "--fault_tolerance.group_size",
            type=int,
            default=0,
            help="""
                The number of TorchFT replicate groups. This number will be used for
                dataloader to split the dataset across the replicate groups and FSDP
                dimension
            """,
        )

        self.parser.add_argument(
            "--fault_tolerance.min_replica_size",
            type=int,
            default=1,
            help="The minimum number of FT replica for each step.",
        )

    def to_dict(self):
        return self.args_dict

    def parse_args(self, args_list: list = sys.argv[1:]):
        args, cmd_args = self.parse_args_from_command_line(args_list)
        config_file = getattr(args, "job.config_file", None)
        # build up a two level dict
        args_dict = self._args_to_two_level_dict(args)
        if config_file is not None:
            try:
                with open(config_file, "rb") as f:
                    for k, v in tomllib.load(f).items():
                        # to prevent overwrite of non-specified keys
                        args_dict[k] |= v
            except (FileNotFoundError, tomllib.TOMLDecodeError) as e:
                logger.exception(
                    f"Error while loading the configuration file: {config_file}"
                )
                logger.exception(f"Error details: {str(e)}")
                raise e

        # Checking string-list arguments are properly split into a list
        # if split-points came from 'args' (from cmd line) it would have already been parsed into a list by that parser
        string_list_argnames = self._get_string_list_argument_names()
        for n in string_list_argnames:
            check_string_list_argument(args_dict, n)

        # override args dict with cmd_args
        cmd_args_dict = self._args_to_two_level_dict(cmd_args)
        for section, section_args in cmd_args_dict.items():
            for k, v in section_args.items():
                args_dict[section][k] = v

        self.args_dict = args_dict

        for k, v in args_dict.items():
            class_type = type(k.title(), (), v)
            setattr(self, k, class_type())
        self._validate_config()

    def _args_to_two_level_dict(self, args: argparse.Namespace) -> defaultdict:
        args_dict = defaultdict(defaultdict)
        for k, v in vars(args).items():
            first_level_key, second_level_key = k.split(".", 1)
            args_dict[first_level_key][second_level_key] = v
        return args_dict

    def _validate_config(self) -> None:
        # TODO: Add more mandatory validations
        assert self.model.config
        assert self.model.tokenizer_path

    def _get_string_list_argument_names(self) -> list[str]:
        """Get the parser argument names of type `string_list`."""
        string_list_args = [
            v.dest for v in self.parser._actions if v.type is string_list
        ]
        return string_list_args

    def parse_args_from_command_line(
        self, args_list
    ) -> Tuple[argparse.Namespace, argparse.Namespace]:
        """
        Parse command line arguments and return the parsed args and the command line only args
        """
        args = self.parser.parse_args(args_list)
        string_list_argnames = set(self._get_string_list_argument_names())

        # aux parser to parse the command line only args, with no defaults from main parser
        aux_parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
        for arg, val in vars(args).items():
            if isinstance(val, bool):
                aux_parser.add_argument(
                    "--" + arg, action="store_true" if val else "store_false"
                )
            elif arg in string_list_argnames:
                # without this special case, type inference breaks here,
                # since the inferred type is just 'list' and it ends up flattening
                # e.g. from ["layers.0", "layers.1"] into ["l", "a", "y", "e", "r", "s", ".0", ...]
                aux_parser.add_argument("--" + arg, type=string_list)
            else:
                aux_parser.add_argument("--" + arg, type=type(val))

        cmd_args, _ = aux_parser.parse_known_args(args_list)

        return args, cmd_args
