# LongCat 1.6 DiT 计算图审计（H1）

参考：`ComfyUI/comfy/ldm/wan/model_longcat.py`（464 行），
权重：`C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors`。

## 1. 模型配置（构造函数默认值）

| 参数 | 值 |
|---|---|
| `patch_size` | `(1, 2, 2)` |
| `in_dim / out_dim` | 16 / 16 |
| `dim` | 4096 |
| `ffn_dim` | 11008（SwiGLU，非 GELU） |
| `freq_dim` | 256 |
| `adaln_dim` | 512 |
| `text_dim` | 4096 |
| `num_heads` | 32 → `head_dim = 128` |
| `num_layers` | 48 |
| `audio_dim` | 768 |
| 输出头 | `4096 → out_dim * 1 * 2 * 2 = 64` |

## 2. 数据流（两阶段 cond/noise）

```
x [B,16,T,H,W]  → pad_to_patch_size
  ├─ cond_latents（干净条件帧，t=0）→ 前置
  └─ reference_latent（可选身份参考帧，t=0）→ 最前置
patch_embedding Conv3d(16→4096, k=s=(1,2,2))
  → tokens [B, T', 4096]，T' = t_len * (H/2) * (W/2)
  → x_cond [B, n_cond*hw, 4096]，x_noise [B, n_noise*hw, 4096]
time embedding: sinusoidal_embedding_1d(256, t) → MLP(256→512→512)
text context: umt5 [B,512,4096] → Linear(4096→4096) → GELU(tanh) → Linear → mask zero rows
audio: [B,speakers,frames,5,5,1280] → MultiTalkAudioProjModel
       → project_audio_frames → 每帧 768 维音频 token
```

每层（48 次）：

1. `mod = block.modulation(e).chunk(6)` → `(shift, scale, gate, shift_mlp, scale_mlp, gate_mlp)`
2. cond 流：`forward_cond` — self-attn（ref 帧与 cond 帧各自内部 attention）+ FFN，缓存 `k_cond/v_cond`
3. noise 流：`forward_noise` — self-attn（拼接缓存 K/V，可选 sol_attn / ref_mask / speaker_masks）
   → text cross-attn → audio cross-attn（`audio_modulation`，audio guidance 用 null 特征 lerp）
   → FFN
4. FFN 按 `FFN_CHUNK=8192` token 分块，限制 SwiGLU 中间显存
5. 输出：`x_noise = -head(x_noise, e_noise)`，reshape 回 `[B,16,T,H,W]`，前置帧 pad 回去

LongCat 预测 **x0 - noise**（与 Wan flow 目标相反），所以 head 输出取负号。

## 3. 基础算子公式

| 算子 | 公式 / 参考 |
|---|---|
| `modulated_norm` | `LayerNorm(x) * (1 + scale) + shift`（`comfy_kitchen.adaln`） |
| `gated_residual` | `x + y * gate`（原位 addcmul） |
| `rms_rope` | `RMSNorm(q/k, eps=1e-6)` 后施加 3D RoPE |
| RoPE 3D 轴 | `head_dim=128` → 轴宽 `(44, 42, 42)`，base 10000 |
| attention | `optimized_attention(q,k,v,heads=32)`，head_dim 128，默认 scaled |
| FFN | `w2(silu(w1(x)) * w3(x))` |
| text embedding | `Linear → GELU(tanh) → Linear` |
| time embedding | `[cos(ωt), sin(ωt)]` → `Linear→SiLU→Linear` |

## 4. 权重命名与形状（实际 safetensors，3480 tensors）

前缀分布：`blocks` 3456、`multitalk_audio_proj` 10、`head` 4、`text_embedding` 4、
`time_embedding` 4、`patch_embedding` 2。

### 每块 `blocks.N.`（N=0..47）

| 名称 | dtype | shape | 备注 |
|---|---|---|---|
| `self_attn.{q,k,v,o}.weight` | I8 + F32 `*.weight_scale` | `[4096,4096]` | ConvRot |
| `self_attn.{q,k,v,o}.bias` | BF16 | `[4096]` | 有 bias |
| `self_attn.norm_{q,k}.weight` | BF16 | `[128]` | RMSNorm gain |
| `cross_attn.{q,k,v,o}.weight` | I8 + scale | `[4096,4096]` | ConvRot，有 BF16 bias |
| `cross_attn.norm_{q,k}.weight` | BF16 | `[128]` | |
| `ffn.w1.weight` / `ffn.w3.weight` | I8 + scale | `[11008,4096]` | ConvRot |
| `ffn.w2.weight` | I8 + scale | `[4096,11008]` | ConvRot |
| `modulation.1.weight` | I8 + scale | `[24576,512]` | 6×4096，带 BF16 bias |
| `audio_modulation.1.weight` | I8 + scale | `[12288,512]` | 3×4096，带 BF16 bias |
| `norm1/norm2` | — | — | LayerNorm `elementwise_affine=False`，无权重 |
| `norm3.weight/bias`、`norm_x.weight/bias` | BF16 | `[4096]` | LayerNorm |
| `audio_cross_attn.q_linear.weight` | I8 + scale | `[4096,4096]` | |
| `audio_cross_attn.kv_linear.weight` | I8 + scale | `[8192,768]` | |
| `audio_cross_attn.proj.weight` | I8 + scale | `[4096,4096]` | |
| `audio_cross_attn.{q_norm,k_norm}.weight` | BF16 | `[128]` | |

### 全局

| 名称 | dtype | shape |
|---|---|---|
| `patch_embedding.weight/bias` | BF16 | `[4096,16,1,2,2]` / `[4096]` |
| `text_embedding.0.weight/bias` | BF16 | `[4096,4096]` / `[4096]` |
| `text_embedding.2.weight/bias` | BF16 | `[4096,4096]` / `[4096]` |
| `time_embedding.mlp.0.weight/bias` | BF16 | `[512,256]` / `[512]` |
| `time_embedding.mlp.2.weight/bias` | BF16 | `[512,512]` / `[512]` |
| `head.modulation.1.weight/bias` | BF16 | `[8192,512]` / `[8192]` |
| `head.head.weight/bias` | BF16 | `[64,4096]` / `[64]` |
| `multitalk_audio_proj.norm.weight/bias` | BF16 | `[768]` |
| `multitalk_audio_proj.proj1.weight/bias` | BF16 | `[512,32000]` |
| `multitalk_audio_proj.proj1_vf.weight/bias` | BF16 | `[512,51200]` |
| `multitalk_audio_proj.proj2.weight/bias` | BF16 | `[512,512]` |
| `multitalk_audio_proj.proj3.weight/bias` | BF16 | `[24576,512]` |

### LoRA（DMD / OPSD，各 1440 tensors）

命名：`diffusion_model.blocks.N.<module>.alpha`、`.lora_down.weight [128,in]`、
`.lora_up.weight [out,128]`。rank=128，BF16；DMD 与 OPSD 两张卡结构相同。
`LoraLoaderBypassModelOnly` 语义：底模常驻，只切换 LoRA，避免段间重载。

## 5. 对原生实现的要求

1. 需要新增 **带 bias 的线性层**（UMT5 无 bias，DiT 有 BF16 bias）。
2. 需要 **LayerNorm（无 affine）** + **adaLN 融合 kernel**。
3. 需要 **3D RoPE**（44/42/42 轴分解）和 **per-head RMSNorm before RoPE**。
4. 需要 **gated residual**（`x += y * gate`）。
5. 自注意力 head_dim=128，可用现有 `lcat_cuda_attention_f32`；
   `sol_attn` 是可选优化（M7）。
6. 显存：48 层 × 4096² ≈ 13.6B 参数以 INT8 存储约 15.9GB；
   24GB 卡不能与 9.5GB VAE 同时常驻，必须分段换入换出。
7. ConvRot 反量化已与 ComfyUI bit-level 对齐（最大误差 5.96e-07，见 G6a），
   可直接复用 `lcat_st_read_f32`。
