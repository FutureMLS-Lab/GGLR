
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from custom_models.moe_transformer.configuration_moe_transformer import MoETransformerConfig
from custom_models.moe_transformer.modeling_moe_transformer import MoETransformerForCausalLM, MoETransformerModel

AutoConfig.register(MoETransformerConfig.model_type, MoETransformerConfig, exist_ok=True)
AutoModel.register(MoETransformerConfig, MoETransformerModel, exist_ok=True)
AutoModelForCausalLM.register(MoETransformerConfig, MoETransformerForCausalLM, exist_ok=True)


__all__ = ['MoETransformerConfig', 'MoETransformerForCausalLM', 'MoETransformerModel']

