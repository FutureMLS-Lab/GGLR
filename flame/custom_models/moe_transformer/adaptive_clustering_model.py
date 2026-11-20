"""AC model exports for the existing frozen-checkpoint evaluation loader.

Set selected_run.model_module to this module, rather than the generic FormalV3
module, so loading the same weights cannot silently restore ordinary routing.
All candidate scoring/tokenizer/batching rules remain in the existing evaluator.
"""

from flame.train_adaptive_clustering import install, model, MoETransformerConfig

install()
MoETransformerModel = model.MoETransformerModel
MoETransformerForCausalLM = model.MoETransformerForCausalLM

__all__ = ["MoETransformerConfig", "MoETransformerModel", "MoETransformerForCausalLM"]
