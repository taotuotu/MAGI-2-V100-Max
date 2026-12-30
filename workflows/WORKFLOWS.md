# MAGI-2 V100 SM70 workflows

These are editable graph templates, not model checkpoints or a complete inference package. They require the accompanying SM70 custom-node port with the `sm70_kernel_profile` sampler selector. The upstream unmodified ComfyUI node does not provide that selector.

## Choose a graph

| Workflow | Sampling | RAM weight cache | GPU weight cache | Kernel profile |
|---|---|---:|---:|---|
| `MAGI-2-V100-Max-16step.json` | Exact 16-step, no LoRA | 103 GiB | 22 GiB | V100 Max (optimized) |
| `MAGI-2-V100-Max-DMD2-6step.json` | Exact 6-step, DMD2 v3 | 103 GiB | 22 GiB | V100 Max (optimized) |
| `MAGI-2-V100-Standard-16step.json` | Exact 16-step, no LoRA | 90 GiB | 16 GiB | Original SM70 (standard) |
| `MAGI-2-V100-Standard-DMD2-6step.json` | Exact 6-step, DMD2 v3 | 90 GiB | 16 GiB | Original SM70 (standard) |

The two Max `_api.json` files are prompt graphs for the ComfyUI API. They contain no server address or credentials; use your own ComfyUI instance. Wrap them in a JSON request as `{"prompt": <graph>}` when submitting to its `/prompt` route. Standard UI graphs can also be exported to API format using ComfyUI.

## Install and open

1. Install the port and dependencies described in the project root. Install it into a separate ComfyUI checkout if you already have a working setup.
2. Obtain the exact model files below yourself from their original upstream/community repositories. This workflow package ships **no model weights, LoRA weights, tokenizer files, or licences copied from model checkpoints**. Keep each upstream licence and NOTICE with your own downloads; respect the original MAGI Model Community License, including its restrictions on commercial use.
3. Place the files under your ComfyUI `models/` directory, or configure your own ComfyUI extra model paths. Do not hardcode another person's local folders. The graphs use model names and autodetect the text encoder and decoders.
4. Drag the corresponding UI JSON into ComfyUI (or save it in `ComfyUI/user/default/workflows/`). Check the model and optional MAGI-2 Load LoRA nodes resolve before queuing.
5. Start with Standard, especially if your available RAM is below the tested configuration. Max uses aggressive fixed cache budgets. Both workflows keep the full model architecture and route all activated experts; they do not assert bit-exact output quality.

## Obtain models from their original sources

| Component | Source | Location under ComfyUI models |
|---|---|---|
| Original MAGI-2 (reference, not required for QTIP setup) | [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2), [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) | Do not download the original BF16 checkpoint for these workflows |
| Community QTIP 2-bit, 38 shards | [Alissonerdx/MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/577887840a84a1471d778e1b2d31974982b75475/qtip_2bit_sharded), revision `577887840a84a1471d778e1b2d31974982b75475` | `diffusion_models/qtip_2bit_sharded/` including index, configuration, audio statistics and licence files |
| Qwen3.5-27B W4A8 text encoder | [Alissonerdx/MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) | `text_encoders/qwen3.5_27b_w4a8_int.safetensors` |
| Qwen tokenizer/config only | [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | `text_encoders/Qwen3.5-27B/` (no BF16 weights required) |
| TurboVAED video decoder | [sand-ai/MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) | `vae/turbo_vae/` |
| EAR_VAE stereo 44.1 kHz audio decoder | [earlab/EAR_VAE](https://huggingface.co/earlab/EAR_VAE) | `vae/ear_vae/` (config and `pretrained_weight/ear_vae_44k.pyt`) |
| Wan2.2 VAE, for image input only | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | `vae/Wan2.2_VAE.pth` (not required by these text-to-video graphs) |
| Lightweight preview decoder, optional | [lightx2v/Autoencoders](https://huggingface.co/lightx2v/Autoencoders) | `vae_approx/lighttaew2_2_v2.safetensors` (preview disabled in these graphs) |
| Recommended fixed DMD2 v3 g0042 LoRA (6-step only) | [Original community LoRA](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/5c5d34aa42227c3fd8b6f4248b3bf6cf7da2cfc5/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors), revision `5c5d34aa42227c3fd8b6f4248b3bf6cf7da2cfc5` | `loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`, 113280072 bytes |

The fixed LoRA is the author-recommended 108 MiB file, not the earlier ~176 MiB artifact with the same filename. Its SHA256 is `585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091`. The model source is the community QTIP TCQ 2-bit build; it is not interchangeable with E8P, ternary or other 2-bit encodings. The exact SHA256 list below covers the observed QTIP and companion files; later revisions may change.

## Reproduce the sample

- Text prompt: A red fox walks across fresh snow beside a quiet pine forest at sunrise. Low golden sunlight illuminates the fur and falling snow. Soft wind moves through the pines with gentle crunching footsteps. No music or speech.
- Fixed seed 42, one batch, 640 × 352, 5.0 seconds requested, 12.5 fps (65 output frames, 5.2 seconds actual). Audio is jointly generated from the prompt and decoded in stereo.
- Euler, `magi2_shifted`, video shift 7, audio shift 3, `Exact` speed mode, Top-K 8, Default attention, 16 experts per batch, token chunk 512, fast grouped MM, prefetch, direct I/O, VAE tile 256, preview off, resume checkpoint off.
- The six-step graphs attach DMD2 v3 g0042 between Load Model and Sampler, strength 1.0, skip layers `auto` (0/1/38/39; those edge adapters are already removed from the fixed file). Six-step distillation can change details and motion. Keep 16 steps for quality comparisons.
- All output prefixes are relative to the normal ComfyUI output folder.

## Safe memory and scope

Validated on one V100/SM70 with 32 GiB GPU memory and approximately 121 GiB system RAM available as total physical memory. Start with a clean GPU and free host RAM. A cache setting is not total memory consumption; the runtime, text encoder, scratch buffers, LoRA and other programs need additional memory. With a busy desktop, higher resolution, longer clip or multiple clips reduce the cache sizes and use a smaller model/resolution if necessary. Do not assume presets are safe on lower-memory GPUs.

Keep at least approximately 1 GiB free GPU memory and 8–10 GiB available host RAM under load. The validated 103/22 Max preset left more than 2 GiB GPU headroom and 12 GiB host RAM available on the original test. The experimental 107/22 layout achieved 36/36 expert-layer residency in CLI but caused a swap-growth safety interruption in native six-step UI testing; it is deliberately **not** the public default. 103/22 retained 35 of 36 layers; Standard trades speed for margin. Check swap growth, system RAM, GPU memory, and finite output; stop if pressure grows. These settings are only validated for the sample workload, not all MAGI-2 outputs.

Max uses FP16/FP32 SM70 numerical paths and optimizations that change accumulation order; use the Standard graph for A/B quality comparison. Exact describes sampler/expert coverage, not bit-for-bit equivalence. The 6-step and 16-step Max workflows finished successfully at the specified sample resolution; the provided Standard templates preserve the reference kernel mode and memory settings.

## Verified file SHA256

Paths are relative to the **models** directory. This is the exact file-level SHA256 inventory for the QTIP sharded weights, companions, optional input/preview decoders and recommended LoRA. Use only the entries corresponding to files you actually obtained. No private filesystem paths, endpoints or credentials are encoded. To verify every installed file, save the lines inside the following fenced block as a text file and run `sha256sum -c` from your models directory (or use equivalent SHA256 verification tooling). This does not fetch anything.

```text
c00b2ca0614dfd10165748d87413e9c9fabf2675a17f5ffdb4651f6beb459616  diffusion_models/qtip_2bit_sharded/LICENSE
5393a1cec9500eb22ad139e1afaa8aa385286247438d76f1f43a0f87bf9d02c4  diffusion_models/qtip_2bit_sharded/NOTICE
5a8b278f115f7dc8e4ef2a3a6b3e49037e380383d6c8f2d9e715eaa44098ff2d  diffusion_models/qtip_2bit_sharded/audio_latent_stats.safetensors
a55873e29743ea1680e962b656a108ee77ae0f04c1467ac5e72fc00796f0a1da  diffusion_models/qtip_2bit_sharded/magi2.json
20e09d47316d629a45fd54cc029d7a4834607ac477e8d1252626ab64cfd96296  diffusion_models/qtip_2bit_sharded/model-00001-of-00038.safetensors
340190a858d2ad9af658ba544f0270f1d5737f626ec645c9c3d058864843cab4  diffusion_models/qtip_2bit_sharded/model-00002-of-00038.safetensors
e2d7337399e5aecb4673a12a3c7c1237f49b91592fe061805fbe04a71761739a  diffusion_models/qtip_2bit_sharded/model-00003-of-00038.safetensors
0cd317653d68dc1c65176cc653895f8e6c9e7d66b5be7ed30d59c89d55f4b4ad  diffusion_models/qtip_2bit_sharded/model-00004-of-00038.safetensors
3d1c93fe2d98a43057d431d2bdf6efd66478cefba68a3864129d81c5f8a34ded  diffusion_models/qtip_2bit_sharded/model-00005-of-00038.safetensors
ad71c39560220cfb56e14b913824cbbb091c0bde6d46be0dd93dfa15f170026f  diffusion_models/qtip_2bit_sharded/model-00006-of-00038.safetensors
838daad4254abc1ec488f6f3fa0e64cbf52a495a843df2b87bfa3b5c7cf5690d  diffusion_models/qtip_2bit_sharded/model-00007-of-00038.safetensors
f5d1e18bbdcd1a6d5bab35533dfe0bd76628b7de6864902f404bab258692b52e  diffusion_models/qtip_2bit_sharded/model-00008-of-00038.safetensors
688025f54221d39da28249723890a4323a8a6b85c0f99e040c027bb24390629e  diffusion_models/qtip_2bit_sharded/model-00009-of-00038.safetensors
c12052c0c435a2736ede0f381708d26a2c594db1f146341ffb9652e71a76d28b  diffusion_models/qtip_2bit_sharded/model-00010-of-00038.safetensors
14d0d1d585f913063fea2ad663d730cca80e7e1a55ac9a39b36beb47f32babf6  diffusion_models/qtip_2bit_sharded/model-00011-of-00038.safetensors
9c5de3fb524782946e50c5223693d19f4a3ad5bbc8584315a2a74a5917f3a086  diffusion_models/qtip_2bit_sharded/model-00012-of-00038.safetensors
73157332fc35d3a7d51dbb5f84a2a05713ce6c5644854d9e7c156423ef9ea409  diffusion_models/qtip_2bit_sharded/model-00013-of-00038.safetensors
a09f956726311de9b2ab63c76a3a38c9c0b843d441281f76eb43b4be47fa7950  diffusion_models/qtip_2bit_sharded/model-00014-of-00038.safetensors
55df12015b1eea276ff68aa6503e0b367721126dd76990cce8a17103d15a4776  diffusion_models/qtip_2bit_sharded/model-00015-of-00038.safetensors
ebd4d6b7ed0959e1212ada846a1a2a74fd234fd56e095b6dd8b55fcd3d3b8709  diffusion_models/qtip_2bit_sharded/model-00016-of-00038.safetensors
786a3f7589749dd5750fa9d125845a1117199f1121dffad76fd45ad5e4afd08a  diffusion_models/qtip_2bit_sharded/model-00017-of-00038.safetensors
15386d631826e7f42b2eae2ae1f10004f9ce8741dd51c3eee3ac0e7e2b08ceef  diffusion_models/qtip_2bit_sharded/model-00018-of-00038.safetensors
1ada06649ab58c6d6b2438c5de7ed3e669e0af187519bc9e6673c1797042a3ff  diffusion_models/qtip_2bit_sharded/model-00019-of-00038.safetensors
b8083d37918195c46bcc3a01ceb8af88ca2b357456226e9aa7c59d981a7e139a  diffusion_models/qtip_2bit_sharded/model-00020-of-00038.safetensors
3bc925a89f1e9a8261aafa686752d5a53d1c7e9f4bef8c0b45339d0f64d3f417  diffusion_models/qtip_2bit_sharded/model-00021-of-00038.safetensors
82c6ec8cc26f32aab8b60a59abdebd6c391150688d9d4f6dcf88b79c3651ec38  diffusion_models/qtip_2bit_sharded/model-00022-of-00038.safetensors
ec1dbc46e44bd6bef2cbabbd77067fb94fe2290ffc6c6b34a9b7b46ae5d2db0b  diffusion_models/qtip_2bit_sharded/model-00023-of-00038.safetensors
7ece10b6da0ff4d0466ab7f49250d95a233e26c00a7575cf2ec13d981be6d635  diffusion_models/qtip_2bit_sharded/model-00024-of-00038.safetensors
f9e95655183ae2e6a96a32fa5615190337cc49ec2e0e2afd0d0d429f3590635e  diffusion_models/qtip_2bit_sharded/model-00025-of-00038.safetensors
478ac52083f718dfd721ed264f2b7531ed3be2d9c96e9259f3ac5369f95a9be5  diffusion_models/qtip_2bit_sharded/model-00026-of-00038.safetensors
143342f197f681479b3cab9da51f46b03dd1c897e4bf9913510ea7409c1a49fb  diffusion_models/qtip_2bit_sharded/model-00027-of-00038.safetensors
aafc713b5aed03b212631b4ed34e2be6da950ec0ab625745957f408db4f426b7  diffusion_models/qtip_2bit_sharded/model-00028-of-00038.safetensors
324d1d90d27c7a9c977b34eb65eca342e750f53f39644925e6b9daf9f204073c  diffusion_models/qtip_2bit_sharded/model-00029-of-00038.safetensors
bebc50c0a124147c05c1b2b292dbcb960db727c23d19e18c00edc7b1c6c0406a  diffusion_models/qtip_2bit_sharded/model-00030-of-00038.safetensors
082879a3eaad10745e78de1dd719b434a64681765ee80567a1ae08fbc4ab8bf1  diffusion_models/qtip_2bit_sharded/model-00031-of-00038.safetensors
21cfeaf86431da003f40305d0835181fdabe73a22c47e7249755088f61499ec9  diffusion_models/qtip_2bit_sharded/model-00032-of-00038.safetensors
a28dee50832320933e0fce86341859f829c9f240d1d8b8fdf5fb55869adf1ba1  diffusion_models/qtip_2bit_sharded/model-00033-of-00038.safetensors
3c6298ef057a53237c074587a49339669f6e2517cd7a32ce5a3d8932d4fb913f  diffusion_models/qtip_2bit_sharded/model-00034-of-00038.safetensors
bb7c82e9e7366df08cbfedd6a580a2671adfef3e3a35220bf5293bfcee4fb4b6  diffusion_models/qtip_2bit_sharded/model-00035-of-00038.safetensors
47a26734b769b825b435f6c7c69fbce76c2926769a71c6a90aded6759706bb33  diffusion_models/qtip_2bit_sharded/model-00036-of-00038.safetensors
ecce6ebc7231386f2d148284259da5c3162630792e5f15745508d22a869f3c6e  diffusion_models/qtip_2bit_sharded/model-00037-of-00038.safetensors
6b491c3c390dc71760eb2e52fc47fa6fb9b4bc5c2cb7d4ab4e7641865dc1d5b3  diffusion_models/qtip_2bit_sharded/model-00038-of-00038.safetensors
0f6a54a6ca0a36865de879b49bc56c8ca8268e33c90331f265ab3fd2cf617db0  diffusion_models/qtip_2bit_sharded/model.safetensors.index.json
a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715  text_encoders/Qwen3.5-27B/chat_template.jinja
f8d190c5b89c1521220f935d2567a587d6e291ed69066a45a106560b05a2174c  text_encoders/Qwen3.5-27B/config.json
303aba891d66ab63908a7b3cc9163bcb835fdf8b9f6301c73216f3f1eb3992dd  text_encoders/Qwen3.5-27B/generation_config.json
a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d  text_encoders/Qwen3.5-27B/merges.txt
27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516  text_encoders/Qwen3.5-27B/preprocessor_config.json
5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42  text_encoders/Qwen3.5-27B/tokenizer.json
316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8  text_encoders/Qwen3.5-27B/tokenizer_config.json
7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13  text_encoders/Qwen3.5-27B/video_preprocessor_config.json
ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003  text_encoders/Qwen3.5-27B/vocab.json
418b9f9d3cf36605cb4c2b25449d2e8dc68c3f8ea404d7acbf0622a75dd9c9cb  text_encoders/qwen3.5_27b_w4a8_int.safetensors
20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36  vae/Wan2.2_VAE.pth
c4676a825e94312ea7ac267457e69afb8da9f9f397dfc7c478d5d07deaac7b1d  vae/ear_vae/config.json
7797e3d5e7560487690987a0a52e3b2c715ba44dad6caca61ff8d920b93b8ba8  vae/ear_vae/config/ear_vae_v2.json
ef19bcb81717fe1c924316419fc5a7040651e8e3ca47b6e17e29241b6bb36303  vae/ear_vae/config/model_config.json
0362dc7e96566869747dbe079b0a6d71c090b0a3a5d5077779e7be17c096d9d5  vae/ear_vae/pretrained_weight/ear_vae_44k.pyt
c00b2ca0614dfd10165748d87413e9c9fabf2675a17f5ffdb4651f6beb459616  vae/turbo_vae/LICENSE
5393a1cec9500eb22ad139e1afaa8aa385286247438d76f1f43a0f87bf9d02c4  vae/turbo_vae/NOTICE
5d0a43babc4e07a02409e407d58dac17b53fbab8f963fa9da981eaa2e5925c90  vae/turbo_vae/config.json
7cb0c2478cbfa51d34634a290cbb17b4f8225708370d0f21d3f468d20c542b94  vae/turbo_vae/model.safetensors
8a85b34fcf31c639c8f9d66dc09ce5d63ead7c57910f54bc4089549306aa8c32  vae_approx/lighttaew2_2_v2.safetensors
585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091  loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors
```
