# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

def get_nparams_and_flops(model, model_config, seq_len: int) -> tuple[int, int]:
    """Return stored parameters and a sparse training-matrix FLOPs estimate.

    This family has all-MoE SwiGLU blocks, bias-free GQA, and a tied vocabulary
    projection. Stored parameters come from the actual model, including frozen
    parameters; centroid buffers are not parameters. The compute estimate counts
    only the selected experts and counts the shared output matrix once. The
    input embedding lookup does not add another vocabulary projection.

    Both learned routing and Online K-means score every expert. Their score
    matrix has the same shape, so both receive one router-sized matrix term;
    the frozen learned router in K-means is not an extra compute term. The
    common factor of six is a forward/backward matrix convention, not an exact
    operation count for either router. Norms, activations, top-k, centroid/EMA
    updates, communication and recomputation are omitted. The sequence-attention
    term keeps the existing full-square convention without causal sparsity.
    This is a model-compute MFU numerator, not measured executed FLOPs.
    """
    nparams = sum(parameter.numel() for parameter in model.parameters())
    width = model_config.hidden_size
    layers = model_config.num_hidden_layers
    head_dim = width // model_config.num_heads
    kv_width = model_config.num_kv_heads * head_dim
    attention_matrices = 2 * width * width + 2 * width * kv_width
    active_expert_matrices = (
        3 * width * model_config.moe_intermediate_size
        * model_config.num_experts_per_tok
    )
    routing_score_matrix = width * model_config.num_experts
    output_matrix = model_config.vocab_size * width
    active_matrices = layers * (
        attention_matrices + active_expert_matrices + routing_score_matrix
    ) + output_matrix
    sequence_attention = 12 * layers * width * seq_len
    return nparams, 6 * active_matrices + sequence_attention
