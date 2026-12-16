# WebAssembly build

This directory makes the WebAssembly build of llama.cpp that
[yzma](https://github.com/hybridgroup/yzma) uses in a browser, through the
`pkg/llamawasm` package.

## Why there is a shim

On a native platform yzma calls llama.cpp with libffi and loads the shared
libraries at run time. WebAssembly has no `dlopen` and no libffi, and TinyGo
cannot compile C++ for WebAssembly. The Go code therefore calls llama.cpp
through JavaScript, and `yzma_wasm.cpp` gives it an interface that is possible
to call that way:

- Scalar arguments only. No struct crosses the boundary, so the Go code does
  not need the wasm32 layout of any llama.cpp struct.
- Small `int32` handles for every object. The Go code never holds a
  WebAssembly address.
- A negative return value is an error. `yzma_last_error` gives the text.

The generation loop stays in Go: one `yzma_decode` and one
`yzma_sampler_sample` for each token.

## ABI

`yzma_abi_version` in `yzma_wasm.cpp` is the version of this interface.

| Version | What it adds |
| --- | --- |
| 1 | The calls for text generation and embeddings. |
| 2 | `yzma_gpu_device`, which names the device that is not the CPU. |
| 3 | The multimodal calls, `yzma_mtmd_*`, and `yzma_chat_apply_template`. |
| 4 | `yzma_mtmd_init_from_file` also takes the bounds of the tokens of an image. |
| 5 | The rest of the vocabulary and of the samplers. |
| 6 | Batches with positions, the calls for the memory of a sequence, and the sizes of a context. |
| 7 | The calls that read the logits and the embeddings of a batch, the calls for the backend sampling of llama.cpp, the calls that change a context after it is made, and the calls that describe a model and the threads of a context. |
| 8 | `yzma_backend_check`, which compares the device against the CPU. |
| 9 | The metadata of a model, the state of a context and of a sequence in memory, the performance counters, the information of the system, and `yzma_context_new_ext`, which also takes `no_perf`. |
| 10 | `yzma_context_new_kv`, which also takes `kv_unified` and `n_outputs_max`. |
| 11 | `yzma_process`, which runs an extended batch with the decision order of each token. |
| 12 | `yzma_model_decision_label`, which gives the label of an option of a decision model. |
| 13 | The abort flag, `yzma_set_abort_callback` and `yzma_abort_*`, and the rest of the image and audio calls of mtmd: bitmap getters, audio bitmaps, chunk and image token accessors, `yzma_mtmd_encode_chunk`, and the mtmd batch. |
| 14 | `yzma_process_embd`, which runs an extended batch with token embeddings, state embeddings, and 4 positions for each entry. |
| 15 | `yzma_process_ext`, which also takes the decision group of each entry, `yzma_sampler_apply`, `yzma_get_model`, `yzma_get_causal_attn`, `yzma_model_meta_arr_n`, `yzma_model_meta_arr_str`, and `yzma_version`. |
| 16 | `yzma_process_span`, which takes the pool span of each entry and the type of each span, and `yzma_get_embeddings_pool_span`. The decision order is removed, and `yzma_process`, `yzma_process_embd`, and `yzma_process_ext` refuse a decision order that is not 0. The group of `yzma_process_ext` is now the attention scope. |
| 17 | `yzma_chat_apply_template_n`, which formats a chat with more than one message, `yzma_chat_builtin_templates`, `yzma_context_new_params` and `yzma_context_default_params`, which take the context parameters as an array, with the cache types, flash attention, and the offload flags, and `yzma_model_load_params`, which also takes `vocab_only` and `check_tensors`, `yzma_detokenize`, `yzma_n_spans_max`, `yzma_model_n_layer_swa`, the DFlash accessors `yzma_model_dflash_variant`, `yzma_model_dflash_selector_top_k` and `yzma_model_target_layer_ids`, `yzma_flash_attn_type_name`, `yzma_supports_mmap`, `yzma_supports_mlock` and `yzma_supports_rpc`, and the mtmd calls `yzma_mtmd_helper_bitmap_init_from_buf`, which decodes an image or audio file, `yzma_mtmd_bitmap_set_mergeable`, `yzma_mtmd_input_chunk_get_placeholder`, `yzma_mtmd_helper_get_n_tokens`, `yzma_mtmd_helper_get_n_pos`, and `yzma_mtmd_log_set_verbosity`. |

`pkg/llamawasm` drives every version from 1 up to the one it knows, and tests
for a call before it uses it, so a new yzma still works with the modules of an
older release.

**Increase it each time you add, remove, or change a function.** The
`pkg/llamawasm` package compares the value when it starts and refuses a module
that does not match, so a version that is out of step becomes a clear error
instead of a wrong result.

The list of exported functions is not written twice: `build.sh` reads it out of
`yzma_wasm.cpp`.

## Threads

The build with threads takes the size of its pool from JavaScript, with
`-sPTHREAD_POOL_SIZE=Module.pthreadPoolSize`, so the pool follows the machine
instead of a number chosen here. The glue in yzma sets it from the number of
cores.

A pool that is too small is worse than a small number of threads: llama.cpp then
waits for threads that cannot start, because the thread that would start them is
busy computing.

Note the dot: `Module["pthreadPoolSize"]` does not survive the trip through
CMake to the linker, whichever kind of quotes it wears.

## The multimodal library

Every build has mtmd, the multimodal library of llama.cpp, which gives a model
its eyes. It lives under `tools/` in llama.cpp, and llama.cpp skips that whole
directory for an Emscripten build, so `wasm/CMakeLists.txt` turns on
`LLAMA_BUILD_MTMD`. That is the hook upstream has for taking the library on its
own, and it fires because the programs of `tools/` stay off. mtmd needs nothing
from the common library of llama.cpp.

The shim takes the pixels of an image and not a file: `yzma_mtmd_bitmap_init`
wants RGB, three bytes for each pixel. A browser decodes the image with a canvas,
so the helpers of mtmd that read a file are not in the interface and no image
library goes into the build. Audio and video are out as well: video needs ffmpeg
in a subprocess, which llama.cpp turns off for Emscripten anyway.

mtmd adds about 700 KB to each build.

## Build

Activate the Emscripten SDK, put the llama.cpp sources in `llama.cpp/`, then:

```
wasm/build.sh              # single thread, CPU
wasm/build.sh --mt         # multiple threads, CPU
wasm/build.sh --webgpu     # GPU
```

The output is in `build-wasm/out`.

## The WebGPU build

`--webgpu` puts the computation on the GPU of the browser, with
`-DGGML_WEBGPU=ON`. Three things come with it:

- **emdawnwebgpu.** Emscripten has no WebGPU bindings of its own, so the backend
  uses the package that Dawn makes. The backend follows one commit of Dawn, so
  `DAWN_TAG` in `build.sh` pins the package, and the script downloads it if
  `--emdawn` gives no path. This is the same tag that the llama.cpp CI uses.
- **JSPI.** Asking for a GPU adapter is asynchronous, and the backend waits for
  it inside a synchronous C++ call, so the build needs JavaScript Promise
  Integration. `GGML_WEBGPU_JSPI` is on by default and keeps
  `-fwasm-exceptions`, the same as the builds on the CPU. JSPI needs Chrome or
  Edge 137 and later; the glue in yzma tests for it and takes a build on the CPU
  in a browser that has none.
- **`JSPI_EXPORTS`.** Emscripten makes only `main` able to suspend. `build.sh`
  therefore names the calls of the shim that reach the GPU, and each of them
  gives a promise to JavaScript. The calls that only work on strings and tokens
  stay synchronous, because the generation loop makes several of them for each
  token.

One thread only: the GPU does the work, and threads with JSPI are a fragile
mix.

A GPU is not enough on its own. The backend needs an adapter that supports f16
shaders, and it reports no device without one, so `yzma_gpu_device` says whether
llama.cpp really has a GPU.

## The three variants

The multiple thread build needs `SharedArrayBuffer`, which a browser gives only
to a page that sets these headers:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

The JavaScript glue in yzma tests for WebGPU and for this, and takes the build
that the browser can run, so all three variants ship in every release:

- `llama-<tag>-bin-wasm-simd.tar.gz`
- `llama-<tag>-bin-wasm-simd-mt.tar.gz`
- `llama-<tag>-bin-wasm-webgpu.tar.gz`

## Limits

- The builds on the CPU use SIMD. The WebGPU build needs Chrome or Edge 137 and
  later, and an adapter with f16 shaders.
- A browser does not get the matrix instructions of a subgroup, which are behind
  a toggle that only Dawn outside a browser has, so the GPU is slower in a page
  than the same backend is on a desktop.
- An operation larger than `maxStorageBufferBindingSize` goes back to the CPU.
- wasm32 can address 4 GB, and one `ArrayBuffer` holds at most 2 GB, so a large
  model needs `llama-gguf-split`.
