# fp8 quantization with amd quark

table of contents
1. high-level summary
2. the workflow: multi-stage quantization pipeline
3. dataset overview
4. code and notebooks
5. architecture pipeline and theory
6. environment & setup notes
7. what did we build?
8. why this matters
9. how to reproduce
10. practical tips and personal notes

1. high-level summary
this project demonstrates post-training quantization of large language models using amd quark. the focus is on fp8 per-tensor quantization for weights, activations, and kv cache, using autosmoothquant as the primary algorithm. the notebooks and scripts are designed to run locally on an amd mi300x (rocm) environment.

2. the workflow: multi-stage quantization pipeline
- load pretrained model (example: Llama-3.1-8B-Instruct) via transformers.
- prepare a calibration dataloader (tokenize text, build pytorch dataloader).
- configure quantization specs and algorithm (fp8 spec, layer/kv configs, algo config file).
- run model quantization with quark's ModelQuantizer.
- freeze/export quantized model to huggingface safetensors/hf format.
- evaluate with vllm using kv_cache_dtype=fp8 and quantization='quark'.

3. dataset overview
- the notebooks use a small slice of the pile-val (mit-han-lab/pile-val-backup) for calibration.
- calibration size is configurable (num_calibration_data), batch size typically 1 for sequence calibration.
- for algorithm benchmarking (awq, autosmoothquant) a specialized pileval dataset is referenced in example scripts.

4. code and notebooks
- primary notebook: FP8_quantiszation_with_quark.ipynb
  - installs amd-quark, loads model, prepares dataloader, sets quant config, runs quantization, exports model, runs vllm evaluation.
- auxiliary notebook: Untitled (1).ipynb (same workflow, experimental)
- helper scripts (from quark examples) are expected: quantize_quark.py and autosmoothquant config json in the downloaded examples folder.
- exporter produces a hf-friendly directory (e.g., Llama-3.1-8B-Instruct-FP8) with model and tokenizer.

5. architecture pipeline and theory (how things connect)
- quantization theory:
  - quantization reduces numeric precision to lower-bit dtypes to improve memory and throughput.
  - fp8 (e.g., e4m3) gives a wider dynamic range than int8 while retaining compact representation; useful for activations and kv caches.
  - per-tensor vs per-channel: per-channel gives finer granularity for weights, often improves accuracy but increases metadata and complexity; per-tensor is simpler and faster.
  - static vs dynamic observers: static requires calibration data to compute ranges; dynamic computes ranges on the fly.
- algorithms:
  - awq (activation-aware weight quantization): searches for optimal scaling per group to minimize activation-aware loss; common for w4.
  - smoothquant / autosmoothquant: rebalances layerwise scales between activations and weights to reduce quantization error; autosmoothquant automates per-layer factor selection using mse guidance.
  - quarot / rotation: apply Hadamard-like transforms to reduce activation outliers; rotation offers accuracy improvements without kernel-level changes required by QuaRot.
- kv cache considerations:
  - kv cache quantization affects autoregressive generation quality; apply fp8 selectively to kv projections (k_proj, v_proj) and test.
- how the components connect:
  - the tokenizer + dataloader produce calibration batches.
  - ModelQuantizer consumes the model + calibration dataloader + quant_config to collect statistics and convert modules.
  - frozen/exported model holds quant metadata for runtime use by vllm or quark-patched transformers.
  - vllm loads the hf-format quantized model and uses optimized kernels for generation; set kv_cache_dtype and quantization flags accordingly.

6. environment & setup notes (amd mi300x, rocm, packages)
- hardware: amd mi300x (tested with rocm 6.x series).
- important packages:
  - amd-quark==0.8.1
  - torch built from rocm wheels (install using torch index-url for rocm)
  - transformers, datasets, accelerate, vllm[rocm], huggingface_hub
- recommended steps:
  - ensure system rocm drivers and rocblas/miopen are properly installed.
  - install pytorch for rocm: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.1
  - install amd-quark and unzip the example configs shipped with the release.
- note: use the provided notebooks to run step-by-step; cells include example apt-get/wget commands to download amd_quark examples.

7. what did we build?
- a pipeline that converts a full-sized LLM into a fp8-quantized variant using amd quark, exports it to huggingface format, and evaluates generation quality in vllm.

8. why this matters
- fp8 quantization can meaningfully reduce memory and bandwidth requirements while preserving model quality compared to extremely low-bit integer quantization.
- enabling fp8 and algorithmic improvements (smoothquant, rotation) makes large models more deployable on GPU clusters with constrained memory.

9. how to reproduce (minimal commands)
- place this repository on the host with an amd mi300x and working rocm.
- install dependencies (see notebook top cells).
- download amd_quark examples and configs (notebooks include wget/unzip steps).
- run the notebook cells in order:
  - login to huggingface (notebook_login)
  - load model and tokenizer
  - prepare calibration dataloader
  - set quant_config and load autosmoothquant config
  - quantize with ModelQuantizer and freeze/export
  - evaluate with vllm using exported model directory
- expected artifacts:
  - exported hf model dir (e.g., Llama-3.1-8B-Instruct-FP8)
  - config.json and safetensors files
  - evaluation-result.png (place next to notebooks if you save a plot)

10. practical tips and personal notes
- start with a small calibration set (e.g., 512 samples) and validate before scaling up.
- exclude lm_head from quantization when exporting for hf format unless you specifically test it.
- when trying algorithms (awq, autosmoothquant), keep a consistent calibration dataset to compare metrics.
- if generation quality drops severely, try:
  - increasing calibration size,
  - switching per-channel/group quantization for sensitive layers,
  - skipping kv cache quantization or using higher-precision for kv cache.
- cleanup: after vllm runs, call gc.collect() and clear cuda caches to avoid memory fragmentation.
- when in doubt, refer to amd_quark example configs and the autosmoothquant json files from the release.

files and references
- notebooks:
  - FP8_quantiszation_with_quark.ipynb
 
- downloaded examples:
  - amd_quark-0.8.1/examples/torch/language_modeling/llm_ptq/...
- exporter output:
  - ./Llama-3.1-8B-Instruct-FP8/

end of readme
