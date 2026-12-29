"""llama.cpp 转换脚本的扩展：支持 OPT。参数与 convert_hf_to_gguf.py 完全相同。

由 hf.py 的 _convert 按需调用（用 CONVERT_PYTHON 运行），其他模型仍直接用 llama.cpp 的脚本。

OPT（OPTForCausalLM）
  llama.cpp 没有 OPT 架构，但它的 gpt2 计算图与 OPT 相同（可学习的位置编码、前置 LayerNorm、带偏置的 QKV、
  输出层与词嵌入共享），只有激活函数不同：gpt2 固定用 GELU，OPT 用 ReLU。
  这里把 FFN 第一层乘以 k、第二层除以 k：GELU(k*x)/k 与 ReLU(x) 的误差不超过 0.17/k，k=1024 时可以忽略。
  k 取 2 的幂，缩放本身没有舍入误差；第二层除以 k 后会低于 f16 的精度范围，所以存成 f32（文件约大三分之一）。
"""
import os
import sys
from pathlib import Path

CONVERT_SCRIPT = Path(os.environ.get("CONVERT_SCRIPT", "/opt/llama.cpp/convert_hf_to_gguf.py"))
# 放在最前，并去掉本目录，避免与 llama.cpp 的模块重名
sys.path[0] = str(CONVERT_SCRIPT.parent)

import convert_hf_to_gguf as base_script  # noqa: E402
import torch  # noqa: E402
from conversion import TEXT_MODEL_MAP  # noqa: E402
from conversion.base import LazyTorchTensor, ModelBase, gguf  # noqa: E402
from conversion.gpt2 import RuGPT3XLModel  # noqa: E402

MAX_RELU_SCALE = 1024
F16_MAX = 65504.0


@ModelBase.register("OPTForCausalLM")
class OPTModel(RuGPT3XLModel):  # 沿用它把 Q/K/V 合并成一个张量的逻辑
    model_arch = gguf.MODEL_ARCH.GPT2
    POSITION_OFFSET = 2  # HF 的位置编码表前两行不使用

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hp = self.hparams
        # 125m/1.3b/2.7b/6.7b/13b/30b/66b 满足；350m 是后置 LayerNorm 且带投影层，计算图不同
        if not hp.get("do_layer_norm_before", True) or hp.get("_remove_final_layer_norm"):
            raise NotImplementedError("只支持前置 LayerNorm 的 OPT（opt-350m 不支持）")
        if hp.get("word_embed_proj_dim", hp["hidden_size"]) != hp["hidden_size"]:
            raise NotImplementedError("不支持带词嵌入投影层的 OPT")
        if hp.get("activation_function", "relu") != "relu":
            raise NotImplementedError(f"不支持激活函数 {hp['activation_function']}")
        if not hp.get("enable_bias", True) or not hp.get("layer_norm_elementwise_affine", True):
            raise NotImplementedError("不支持没有偏置的 OPT 变体")
        self._fc: dict[int, dict[str, torch.Tensor]] = {}

    def set_gguf_parameters(self):
        hp = self.hparams
        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_context_length(hp["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hp["hidden_size"])
        self.gguf_writer.add_feed_forward_length(hp["ffn_dim"])
        self.gguf_writer.add_head_count(hp["num_attention_heads"])
        self.gguf_writer.add_layer_norm_eps(1e-5)  # HF 的实现用 nn.LayerNorm 默认值，config 里没有
        self.gguf_writer.add_file_type(self.ftype)

    def get_vocab_base_pre(self, tokenizer) -> str:
        return "gpt-2"  # 与 GPT-2 相同的 BPE 预分词，只是词表编号不同

    def set_vocab(self):
        self._set_vocab_gpt2()
        # OPT 的输入以 </s>（2）开头，结束符也是它
        self.gguf_writer.add_add_bos_token(True)
        self.gguf_writer.add_add_eos_token(False)

    @classmethod
    def filter_tensors(cls, item):
        name, gen = item
        # 有的权重带 model. 前缀，有的不带；输出层与词嵌入共享
        name = name.removeprefix("model.").removeprefix("decoder.")
        if name == "lm_head.weight":
            return None
        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch, name, bid):
        T = gguf.MODEL_TENSOR
        stem, _, suffix = name.rpartition(".")
        if name == "embed_tokens.weight":
            yield self.format_tensor_name(T.TOKEN_EMBD), data_torch
        elif name == "embed_positions.weight":
            yield self.format_tensor_name(T.POS_EMBD), data_torch[self.POSITION_OFFSET:, :]
        elif stem == "final_layer_norm":
            yield self.format_tensor_name(T.OUTPUT_NORM, suffix=f".{suffix}"), data_torch
        elif stem.endswith((".q_proj", ".k_proj", ".v_proj")):
            yield from self._fuse_qkv(data_torch, stem[-6], suffix, bid)
        elif stem.endswith(".self_attn.out_proj"):
            yield self.format_tensor_name(T.ATTN_OUT, bid, f".{suffix}"), data_torch
        elif stem.endswith(".self_attn_layer_norm"):
            yield self.format_tensor_name(T.ATTN_NORM, bid, f".{suffix}"), data_torch
        elif stem.endswith(".final_layer_norm"):
            yield self.format_tensor_name(T.FFN_NORM, bid, f".{suffix}"), data_torch
        elif stem.endswith((".fc1", ".fc2")):
            yield from self._scale_ffn(data_torch, f"{stem[-3:]}.{suffix}", bid)
        else:
            raise ValueError(f"OPT 中未知的张量：{name}")

    def _fuse_qkv(self, data, part, suffix, bid):
        if self._qkv_parts is None:
            self._qkv_parts = [{} for _ in range(self.block_count)]
        parts = self._qkv_parts[bid]
        parts[f"{part}.{suffix}"] = data
        keys = [f"{p}.{suffix}" for p in "qkv"]
        if all(k in parts for k in keys):
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_QKV, bid, f".{suffix}"),
                   torch.cat([parts.pop(k) for k in keys], dim=0))

    def _scale_ffn(self, data, key, bid):
        """一层的 fc1、fc2 到齐后一起缩放。"""
        fc = self._fc.setdefault(bid, {})
        fc[key] = data
        if len(fc) < 4:
            return
        del self._fc[bid]
        # fc1.weight 存 f16，乘 k 后不能溢出。需要实际数值，所以先从惰性张量求值
        peak = float(LazyTorchTensor.to_eager(fc["fc1.weight"]).float().abs().max())
        k = MAX_RELU_SCALE
        while peak * k > F16_MAX:
            k //= 2
        if k < 64:
            raise ValueError(f"第 {bid} 层权重过大（{peak}），无法准确近似 ReLU")
        T = gguf.MODEL_TENSOR
        yield self.format_tensor_name(T.FFN_UP, bid), fc["fc1.weight"].float() * k
        yield self.format_tensor_name(T.FFN_UP, bid, ".bias"), fc["fc1.bias"].float() * k
        yield self.format_tensor_name(T.FFN_DOWN, bid), fc["fc2.weight"].float() / k
        # 输出为 (W2/k)·GELU(k·x) + b2，偏置不缩放
        yield self.format_tensor_name(T.FFN_DOWN, bid, ".bias"), fc["fc2.bias"]

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if n_dims == 2 and bid is not None and new_name == self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN, bid):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._fc:
            raise ValueError(f"FFN 张量不完整：{sorted(self._fc)}")


TEXT_MODEL_MAP["OPTForCausalLM"] = "gpt2"

if __name__ == "__main__":
    base_script.main()
