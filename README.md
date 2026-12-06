# ggml-tpu

**Unofficial.** An independent, out-of-tree project, not part of ggml-org/llama.cpp and not made or endorsed by Google. It needs no changes to llama.cpp.

A ggml backend that runs llama.cpp models through XLA, the compiler behind JAX and TPUs. It loads into an unmodified llama.cpp build as an out-of-tree backend (`GGML_BACKEND_PATH`) and shows up as device `TPU0`.

## This fork (Etherll/ggml-tpu)

Builds against current llama.cpp, runs every block-quantized GGUF type, MoE models and flash attention, and drops into Unsloth Studio. Changes from upstream:

- **`GGML_TPU_QUANT=int8c` (new default).** Any type ggml can dequantize (Q4_0…Q8_0, K-quants, IQ-quants, MXFP4) is requantized on upload to int8 with one f32 scale per output row; the scale is applied to the matmul result, so the matrix unit reads the int8 codes. Half the bytes per token of `bf16`. Types that need a scale tensor (NVFP4) stay on the CPU. `bf16`, `int8` and `packed` work as before.
- **KV cache donation.** Roots written in place are aliased to their inputs (`tf.aliasing_output`): XLA updates the cache in place instead of copying it into a new buffer every step.
- **Flash attention** (`-fa on`): masks, GQA, logit softcap, ALiBi, attention sinks, per-stream K/V row lists (`kv_rows`) and indexed bias. SOFT_MAX also takes ALiBi and sinks. Fully masked rows give 0, as on the CPU.
- **MoE:** MUL_MAT_ID (selected experts gathered for decode, every expert per row chunk for prompts; expert id -1 skips), ARGSORT, TOP_K, ADD_ID, REPEAT, FILL, SOFTPLUS, SWIGLU_OAI.
- **Graph fingerprint** hashed while it is read instead of concatenated (about 1 MB of fields per token for a 4B model): 92.6 → 138.9 tok/s decode on its own. Each distinct tensor is then hashed once per graph, with a cheaper 128-bit mixer: 0.46 → 0.21 ms of host time per token, tg128 142.6 → 152.2 tok/s.
- **Split graphs:** once any op is turned down, every intermediate is kept, so later splits on the TPU can read what earlier ones computed. Empty (0-element) nodes are not lowered.
- **Defaults:** `GGML_TPU_PRECISION=DEFAULT` (bf16 operands, f32 accumulation); compiled programs cached in `~/.cache/ggml-tpu/programs`; `libtpu.so` found in the usual Python locations; `TPU_SKIP_MDS_QUERY=1` when `TPU_ACCELERATOR_TYPE` is set (otherwise each process waits on metadata-server timeouts, minutes on Colab); host-side weight conversion uses every core.
- **llama.cpp patches** (`scripts/patch-llama-cpp.py`, idempotent): `LLAMA_KV_PAD=pow2` (default) rounds the KV window to a power of two ≥ 256 (`full` = whole cache, as `LLAMA_KV_FULL=1`); `LLAMA_UBATCH_BUCKETS` (default `512,64,8,1`) cuts prompt ubatches at those sizes only; `libggml-tpu.so` next to the binaries loads with the in-tree backends, so no `GGML_BACKEND_PATH` or `-dev` flag.

### Build and use

```bash
bash scripts/build-llama-tpu.sh [llama.cpp source] [output]   # defaults: ~/.unsloth/llama.cpp -> ~/.unsloth/llama.cpp-tpu
~/.unsloth/llama.cpp-tpu/build/bin/llama-server -m model.gguf -fa on -c 8192   # runs on TPU0
```

Unsloth Studio: start it with `LLAMA_SERVER_PATH=~/.unsloth/llama.cpp-tpu/build/bin/llama-server`. Studio's own flags (`--flash-attn on --parallel 4 --kv-unified --fit on ...`) work unchanged. On Colab, start processes from the notebook kernel (or copy its `TPU_*` variables), so libtpu skips the metadata server.

### Measurements

Colab v5e-1, 2026-12-06, libtpu 0.0.50, llama.cpp = Unsloth Studio's source tree (upstream b13019 + Unsloth patches), Qwen3-4B-Instruct-2507 (Q8_0 `391c1e410fd9f4cf…`, Q4_K_M `3605803b982cb64a…`).

`llama-bench -ngl 99 -p 512 -n 128`, Q8_0:

| build | `GGML_TPU_QUANT` | fa | pp512 tok/s | tg128 tok/s |
| --- | --- | --: | --: | --: |
| upstream ggml-tpu 98107ca | bf16 | 0 | 2061 | 59.6 |
| int8c + KV donation | int8c | 0 | 2321 | 92.6 |
| + hashed fingerprint | int8c | 0 | 2504 | 138.9 |
| + flash attention | int8c | 1 | 18564 | 142.6 |
| + flash attention | bf16 | 1 | 17369 | 81.6 |
| + fingerprint hashes each tensor once | int8c | 1 | 19622 | 152.2 |

Through Unsloth Studio (its llama-server flags, `--parallel 4`), Q8_0: 141–162 tok/s decode (server timings, 300-token replies, programs cached), 0.29 s to first streamed token.

Where a decode step goes (`llama-completion`, `GGML_TPU_VERBOSE=1`, programs cached): 6.7 ms per token, of which about 5.5 ms is the device reading ~3.6 GB of int8 weights (~85% of the v5e's HBM bandwidth) and the rest host work (0.21 ms graph fingerprint, llama.cpp graph build and sampling).

Decode against context, same server flags, second pass (programs compiled): 141 tok/s at 15 tokens, 114 at 2k, 90 at 6k. Attention at long context, what was tried: contracting K/V in the cache's own row layout (no change); a bf16 cache (`-ctk bf16 -ctv bf16`: 102 against 95 tok/s at 7k, within noise); multiply-and-reduce instead of dots (57 against 95 tok/s at 7k, worse); a Pallas/Mosaic decode-attention kernel emitted as a `tpu_custom_call` from C++ (streams the cache at 745 GB/s in isolation against XLA's 372, and gives byte-identical greedy output, but in the model 103.7 ± 8 against 99.6 ± 9 tok/s at 7k, within noise, and it cannot serve Studio's `kv_rows` path, so it was not kept). Studio's `kv_rows` path keeps the cache in place (no whole-cache copies in the optimized HLO).

Compiles: every (ubatch bucket, KV window) pair is one XLA program, about 7 s to compile for this model. The first 1.7k-token prompt on an empty cache took 45 s, the first 2.7k-token one 38 s; after restarting the server, with the programs on disk, 5.4 s and 4.8 s. Within one server, the first time a reply's context crosses a window boundary (256, 512, 1024, ...) generation stalls once for that compile (21.6 tok/s for that 128-token reply, 114 the next time). `LLAMA_KV_PAD=full` needs one program per ubatch size only, at the cost of decode speed at short contexts (the whole cache is read every token).

Perplexity, `llama-perplexity -c 512 --chunks 16` on 685 kB of Markdown docs:

| model | CPU | TPU int8c | TPU bf16 |
| --- | --: | --: | --: |
| Q8_0 | 6.3870 | 6.4280 (+0.64%) | 6.3849 |
| Q4_K_M | 6.4553 | 6.4505 | 6.4347 |

`test-backend-ops -b TPU0` (`GGML_TPU_QUANT=bf16`): MUL_MAT 2986/2986, MUL_MAT_ID 1317/1317, FLASH_ATTN_EXT 3901/3901, SOFT_MAX 241/241, ARGSORT 101/101, TOP_K 550/550, ADD_ID 73/73, REPEAT 18/18, FILL 10/10, SWIGLU 36/36, SWIGLU_OAI 24/24, SOFTPLUS 29/29. GET_ROWS on quantized rows fails the 1e-7 tolerance by bf16 rounding, as upstream.

MoE, OLMoE-1B-7B-0924-Instruct Q4_K_M (`8c310f1435a12223…`) through Studio: whole graph on the TPU, 48.7 tok/s end to end (256-token reply), 0.64 s to first streamed token.

#### How it works

llama.cpp hands each backend a graph of tensor operations. Every other ggml backend executes that graph one operation at a time with hand-written kernels. This backend turns the whole graph into one StableHLO program, compiles it with XLA, caches the compiled program by its text, and runs it on device-resident tensors.

- **Weights and the KV cache stay on the device.** Each ggml buffer keeps a host copy of its bytes plus device arrays for the tensors that live on the device; a device array is downloaded only when llama.cpp reads it back.
- **Views are memory views.** ggml views (reshape, permute, KV cache slices) are offsets and strides into a parent tensor. They are lowered to reshape + slice + transpose when the strides allow it, and to gather/scatter otherwise. In-place writes (`SET_ROWS` into the KV cache, `CPY` into a view) update the parent tensor's value inside the program and come back as program outputs.
- **Program outputs** are the graph's final nodes, tensors llama.cpp flags as outputs, and every tensor the graph writes in place. So are the inputs of any operation this backend turns down, because llama.cpp's scheduler runs that operation on the CPU and reads its inputs from here afterwards. Other intermediates are dropped; reading one aborts with a message naming `GGML_TPU_MATERIALIZE_ALL=1`. Keeping every intermediate costs half the speed (below).
- **Q4_0 and Q8_0 weights** have three device formats, chosen with `GGML_TPU_QUANT`:
  - `bf16` (the upstream default; this fork defaults to `int8c`, above): dequantized to bf16 once, on upload. Fastest, but bf16 rounding changes most weights: on `gemma-4-E2B-it-q4_0-exact.gguf`, 70.7% of the file's 4,628,283,392 Q4_0 weights change value, by at most 0.39%. Takes 3.6x the device memory of the packed blocks.
  - `int8`: exact. Two arrays per weight, int8 codes and one f32 scale per 32-weight block, both stored column-major (K before M), which is the layout the TPU's int8 matrix multiply wants; in row-major order XLA transposed every weight in every program. Every weight is rebuilt exactly as code × scale inside the matrix multiply. The weights stay exact at any precision; the activations are rounded to bf16 below `GGML_TPU_PRECISION=HIGHEST`.
  - `packed`: ggml's 18- or 34-byte blocks as they are, dequantized exactly inside every program. Exact, and slower than `int8`.
- **The graph cache** is keyed by a fingerprint of the graph's tensors, so a graph llama.cpp reuses skips lowering; programs are also cached by their text.
- **Recompiles** happen when the graph's shape changes: once for the prompt batch size and once for single-token decode, and again when llama.cpp's KV window grows (it pads to 256). The release build patches llama.cpp (`scripts/llama.cpp-kv-full.patch`) so that `LLAMA_KV_FULL=1` keeps the window at the whole context; with `-ub 1` as well, every request runs one program. Colab v5e-1, 2026-11-22, eight chat turns at `-c 8192`: 0.2 to 9.6 s per turn and 104 to 108 tok/s decode with both, 6.4 to 73.5 s per turn without (same binary).

#### Two executors

The lowering is shared. What differs is how the compiled program reaches the device; `GGML_TPU_EXECUTOR` picks one at run time.

**Option 1 — `libtpu` directly (`GGML_TPU_EXECUTOR=pjrt`, `src/exec_pjrt.cpp`).** The backend loads `libtpu.so` with `dlopen`, calls its one exported function, `GetPjrtApi`, and drives the TPU through the PJRT C API (`third_party/pjrt_c_api.h`, from openxla/xla). The program text goes to `PJRT_Client_Compile` in the `"mlir"` format. Compile options are a serialized protobuf; the build generates XLA's defaults with Python once (`tools/gen_compile_options.py`) and embeds the bytes, so nothing runs Python at run time. Downloads ask for a dense row-major host layout, because PJRT otherwise copies out in the compiler's device layout.

- 🟢 No Python or JAX at run time; build with `-DGGML_TPU_JAX=OFF` and the library links only ggml and libc.
- 🟢 Faster on the TPU: 120.9 tok/s decode against 100.8 (below).
- ❌ Needs a PJRT plugin, so it only runs where there is one. This repo has been run with `libtpu` 0.0.17 (PJRT API 0.69) on a TPU v5e; there is no CPU plugin on a workstation, so every test of this path needs a TPU.
- ⚠️ `libtpu.so` is a separate download (the `libtpu` pip wheel, 354 MB) that llama.cpp could not bundle; its license terms are not checked here.

**Option 2 — JAX (`GGML_TPU_EXECUTOR=jax`, `src/exec_jax.cpp`, the default when built with `GGML_TPU_JAX=ON`).** The backend embeds the Python interpreter that has JAX installed and hands it the program text and the arrays.

- 🟢 Runs on any platform JAX has, including the CPU, so the lowering can be tested on a workstation against llama.cpp's CPU backend.
- 🟢 JAX finds `libtpu` and sets it up itself.
- ❌ Embeds Python: the build links `libpython`, and the Python found at build time must have `jax`, `numpy` and `ml_dtypes`.
- ❌ Slower on the TPU, by the Python work in every upload, download and run.

So, which one? `pjrt` on a TPU, and the only candidate for llama.cpp upstream; `jax` for developing the lowering on a machine without a TPU.

Library search for `pjrt`: `GGML_TPU_LIBTPU`, then `TPU_LIBRARY_PATH`, then `libtpu.so` on the loader path. On a TPU VM with `jax[tpu]` installed it is `~/.local/lib/python3.10/site-packages/libtpu/libtpu.so`. `GGML_TPU_COMPILE_OPTIONS_FILE` replaces the embedded compile options with a file's bytes.

#### Build

Needs a llama.cpp tree built with `BUILD_SHARED_LIBS=ON`. The JAX executor (on by default) also needs a Python 3 with `jax` and a shared `libpython3.x.so`; `-DGGML_TPU_JAX=OFF` builds the `libtpu` executor alone.

```bash
cd ~/llama.cpp
cmake -S . -B build-tpu -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-tpu -j --target llama-completion test-backend-ops

cd ~/ggml-tpu
cmake -S . -B build -DLLAMA_CPP_DIR=$HOME/llama.cpp -DLLAMA_CPP_BUILD=$HOME/llama.cpp/build-tpu
cmake --build build -j
```

#### Run

```bash
export GGML_BACKEND_PATH=$HOME/ggml-tpu/build/libggml-tpu.so
# local testing on the CPU through XLA:
export GGML_TPU_PLATFORM=cpu JAX_PLATFORMS=cpu

~/llama.cpp/build-tpu/bin/llama-completion -m model.gguf -dev TPU0 -ngl 99 -fa off \
    -p "The capital of France is" -n 16 --temp 0 -no-cnv
```

`-dev TPU0` is required: llama.cpp's command-line tools load out-of-tree backends only when a device option is parsed.

| Variable | Effect |
| --- | --- |
| `GGML_BACKEND_PATH` | path to `libggml-tpu.so` (read by ggml) |
| `GGML_TPU_EXECUTOR` | `pjrt` or `jax` (see above) |
| `GGML_TPU_LIBTPU` | path to `libtpu.so` for `pjrt` |
| `GGML_TPU_PLATFORM` | JAX platform to use (`cpu`, `tpu`); default is JAX's default |
| `GGML_TPU_PRECISION` | XLA dot precision: `DEFAULT`, `HIGH`, `HIGHEST` (default `HIGHEST`); below `HIGHEST`, matrix multiplies take bf16 operands with f32 accumulation |
| `GGML_TPU_QUANT` | `bf16` (default), `int8` or `packed`, see above |
| `GGML_TPU_INT8_MATMUL` | `blockwise` scales per-block partial sums instead of the weights; measured slower (48.3 against 51.3 tok/s) |
| `GGML_TPU_SYNC` | wait for the device after every program, so `GGML_TPU_VERBOSE=1` timings show device time |
| `GGML_TPU_VERBOSE` | `1` logs compiles and unsupported ops, `2` also dumps programs |
| `GGML_TPU_DUMP_DIR` | where `.mlir` dumps go |
| `GGML_TPU_MATERIALIZE_ALL` | keep every intermediate tensor on the device |
| `GGML_TPU_MEMORY_MB` | device memory to report when the platform reports none (default 8192) |
| `GGML_TPU_MAX_PROGRAMS` | compiled programs kept per backend; the least recently used is freed beyond it (default 64, `0` = no limit) |

#### Tests

`test-backend-ops -b TPU0 -o <OP>` compares each operation against llama.cpp's CPU backend. `tools/regress.cpp` (`build/tpu-regress`) runs whole graphs through `ggml_backend_sched` with the CPU as fallback, as llama.cpp does, and compares them with the CPU alone: an intermediate read by a CPU split, a read after an in-place write, a copy into a tensor nothing has written. `tools/compare.cpp` (`build/tpu-compare -m model.gguf`) loads one model twice, on the CPU and on this backend, feeds both the same tokens and compares the logits at every step.

Measured 2026-11-18 on the CPU through XLA (jax 0.11.0, llama.cpp `7182ef71e`):

| Operation | Tests passed |
| --- | --- |
| ADD, SUB, MUL, DIV | 156/156, 142/142, 143/143, 142/142 |
| MUL_MAT with f16, q4_0, q8_0 weights | 362/362, 111/111, 106/106 |
| ROPE, SOFT_MAX, RMS_NORM, NORM | 284/284, 67/67, 53/53, 61/61 |
| GET_ROWS (with `GGML_TPU_QUANT=packed`), SET_ROWS, CPY, CONT, CONCAT, PAD | 56/56, 126/126, 163/163, 78/78, 116/116, 26/26 |
| GET_ROWS with the default `GGML_TPU_QUANT=bf16` | 37/56 |
| GET_ROWS, MUL_MAT q4_0, MUL_MAT q8_0 with `GGML_TPU_QUANT=int8` | 56/56, 111/111, 106/106 (on the CPU and on the TPU) |
| 15 unary activations and 5 gated (GLU) activations | all |
| SCALE, SQR, SQRT, LOG, SIN, COS, CLAMP, SUM_ROWS, MEAN, DUP | all |
| SUM | 7/8 |

The SUM case that fails sums 8,448 random values of a transposed tensor; the total lands near zero and the CPU sums in double precision, so the relative difference is large and changes between runs (0.10 and 0.0034). The GET_ROWS cases that fail in bf16 mode are Q4_0 row lookups whose error, about 2e-6, is the bf16 rounding of the weights against a 1e-7 tolerance; MUL_MAT on the same weights passes.

| Model (`tpu-compare`, greedy, teacher-forced), CPU through XLA | Same top token | Worst normalized squared error of the logits |
| --- | --- | --- |
| llama.cpp test models, f32: llama, gemma, gemma2, gemma3, qwen2, qwen3 | 7 of 7 steps each | 6.0e-12 to 1.0e-9 |
| gemma3 and llama test models quantized to Q4_0 | 7 of 7 each | 6.5e-5 and 5.9e-6 |
| Gemma 4 E2B, Q4_0 (`gemma-4-E2B-it-q4_0-exact.gguf`), `packed` | 4 of 4 | 4.2e-4 at the prompt, rising to 1.2e-2 by step 3 |

On Gemma 4 E2B the whole model runs as one XLA program of 1,645 nodes, with only the token-embedding lookup on the CPU, and it completes "The capital of France is" with "Paris".

#### On a TPU

Measured 2026-11-19 on one Cloud TPU v5e chip (v5litepod-1, flex-start, us-west4-a), jax 0.6.2, llama.cpp `7182ef71e`, the same file (SHA-256 `419db9a6bf3bc15d…`). Every operation test listed above that was rerun on the TPU passed: ADD, MUL, RMS_NORM, SOFT_MAX, ROPE, GET_ROWS, SET_ROWS, CPY, CONT, GELU, SILU, GEGLU, SWIGLU, PAD, CONCAT, SCALE, and MUL_MAT with f16, q4_0 and q8_0 weights (run in `packed` mode).

`llama-bench`, Gemma 4 E2B Q4_0, `-ngl 99 -fa 0`, 3 repetitions:

| Setup | Prompt, 512 tokens | Decode, 128 tokens |
| --- | --- | --- |
| TPU, `GGML_TPU_QUANT=bf16`, `GGML_TPU_PRECISION=DEFAULT` | 7028 ± 796 tok/s | 101.19 ± 0.19 tok/s |
| TPU, `GGML_TPU_QUANT=packed`, `DEFAULT` | not run | 49.78 ± 0.04 tok/s |
| the TPU VM's own 24 vCPUs, `-ngl 0` | 154.47 ± 0.15 tok/s | 37.54 ± 0.24 tok/s |

With `GGML_TPU_SYNC=1` the device time per decode token is 7.03 ms in `bf16` mode and 17.27 ms in `packed` mode; the backend's host-side work (graph fingerprint, inputs, outputs) is about 4 ms per token. Compiling the decode program takes 4.7 s in `bf16` mode and 25.6 s in `packed` mode, once per graph shape.

`tpu-compare` on the TPU, 9 greedy steps:

| Weights | Same top token | Worst normalized squared error |
| --- | --- | --- |
| Q4_0, `bf16` mode, `DEFAULT` | 8 of 9 | 3.6e-2 |
| Q4_0, `bf16` mode, `HIGHEST` | 8 of 9 | 3.2e-2 |
| the same Q4_0 weights converted to an F32 GGUF (`llama-quantize --allow-requantize … F32`), `HIGHEST` | 9 of 9 | 1.1e-4 (most steps near 1e-6) |

Both executors on the same TPU, 2026-11-19, Gemma 4 E2B Q4_0, `GGML_TPU_QUANT=bf16`, `GGML_TPU_PRECISION=DEFAULT`, `llama-bench -ngl 99 -fa 0`, 3 repetitions:

| Executor | Prompt, 512 tokens | Decode, 128 tokens | `tpu-compare`, 9 steps |
| --- | --- | --- | --- |
| `pjrt` (`libtpu` 0.0.17) | 7638 ± 125 tok/s | 120.93 ± 0.07 tok/s | 8 of 9, worst 3.597e-2 |
| `jax` (jax 0.6.2) | 6980 ± 756 tok/s | 100.79 ± 0.17 tok/s | 8 of 9, worst 3.597e-2 |

The two give the same logits. Through `pjrt`, every operation test passed on the TPU: all the suites in the table above, with MUL_MAT (f16, q4_0, q8_0) and GET_ROWS run in `packed` mode.

Weight formats on the same TPU, 2026-11-19, `pjrt` executor, `llama-bench -ngl 99 -fa 0`, 3 repetitions:

| `GGML_TPU_QUANT`, `GGML_TPU_PRECISION` | Weights exact | Prompt, 512 tokens | Decode, 128 tokens | `tpu-compare`, 9 steps |
| --- | --- | --- | --- | --- |
| `bf16`, `DEFAULT` | no | 7651 ± 104 tok/s | 123.58 ± 0.08 tok/s | 8 of 9, worst 3.597e-2 |
| `bf16`, `HIGHEST` | no | 5729 ± 35 tok/s | 120.29 ± 0.08 tok/s | 8 of 9, worst 3.172e-2 |
| `int8`, `DEFAULT` | yes | 6829 ± 93 tok/s | 51.28 ± 0.01 tok/s | 8 of 9, worst 3.264e-2 |
| `int8`, `HIGHEST` | yes, and f32 activations | 4005 ± 3 tok/s | 51.32 ± 0.01 tok/s | 8 of 9, worst 3.225e-2 |

The `tpu-compare` rows for `int8` were measured with the row-major layout, which computes the same values. XLA's optimized decode program has no copies of the int8 weights and no weight-sized intermediate arrays, so the multiply consumes the int8 codes directly; the remaining gap to `bf16` is not explained here.

Keeping every intermediate on the same TPU, 2026-11-19, `pjrt`, `bf16`, `DEFAULT`, `llama-bench -ngl 99 -fa 0`, 3 repetitions:

| `GGML_TPU_MATERIALIZE_ALL` | Prompt, 512 tokens | Decode, 128 tokens |
| --- | --- | --- |
| unset (graph outputs, in-place writes and inputs of operations run elsewhere) | 7663.68 ± 118.77 tok/s | 123.98 ± 0.33 tok/s |
| `1` (every intermediate) | 3276.90 ± 14.69 tok/s | 57.33 ± 0.08 tok/s |

Partial offload works: with `-ngl 10`, `-ngl 25` and `-ngl 99`, `llama-completion` completes "The capital of France is" with "Paris." on the TPU. llama.cpp then hands the backend copies of permuted KV-cache views that keep the view's strides; those live on the device as their raw memory span.

#### Speculative decoding

`scripts/drafter-test.sh` serves Gemma 4 E2B through `llama-server` on the TPU, with and without the exact Q4_0 QAT drafter (`xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf`, SHA-256 `060f5a01…`, `--spec-type draft-mtp --spec-draft-n-max 2`, drafter also on `TPU0`), `bf16` weights, `pjrt`, 256 tokens at temperature 0. The server's own timings, second request for each prompt:

| Prompt | Without drafter | With drafter | Drafted tokens accepted |
| --- | --- | --- | --- |
| "Explain how a TPU differs from a GPU." | 111.29 tok/s | 141.15 tok/s (1.27x) | 121 of 267 |
| "Write a short story about a lighthouse keeper." | 111.17 tok/s | 122.84 tok/s (1.10x) | 99 of 309 |
| "List ten facts about Paris." | 110.75 tok/s | 152.81 tok/s (1.38x) | 132 of 244 |

#### Start-up time

Measured on the same runs:

| Step | Time |
| --- | --- |
| flex-start v5e-1 request, first status poll to `ACTIVE` | 2.1 min and 2.6 min (two requests) |
| `scripts/setup-tpu-vm.sh` (`jax[tpu]`, llama.cpp and backend builds) | 3.5 min |
| `llama-server` launch to `/health` answering | 14.7 s, 15.7 s with the drafter |
| first request, which compiles the prompt and decode programs | 22.5 s, 35.8 s with the drafter |
| the same request once compiled | 3.5 s, 2.8 s with the drafter |

**Program cache.** With `GGML_TPU_CACHE_DIR` set (`scripts/serve.sh` uses `~/.cache/ggml-tpu/programs`), the `pjrt` executor saves every compiled program with `PJRT_Executable_Serialize` and loads it back with `PJRT_Executable_DeserializeAndLoad`, keyed by program text, compile options, device kind and plugin version. `scripts/bootbench.sh`, 2026-11-19, same TPU, `pjrt`, `bf16`, `DEFAULT`, no drafter: launch `serve.sh`, then three chat turns of up to 256 tokens, each resending the history:

| Program cache | Launch to `/health` | Turn 1 | Turn 2 | Turn 3 | Launch to third answer | Programs compiled |
| --- | --- | --- | --- | --- | --- | --- |
| empty | 13.8 s | 26.7 s (256 tokens) | 25.9 s (134 tokens) | 16.2 s (20 tokens) | 82.8 s | 11 |
| filled by the run above | 8.6 s | 4.4 s | 2.9 s | 1.2 s | 17.3 s | 0 |

The 11 programs take 593 MB on disk; a gzip -1 tarball of them is 138 MB. A cache is only valid for the same device kind and plugin version.

Every new graph shape compiles once, and a new prompt length is a new shape: the second and third prompts' first requests took 3.9 s and 7.5 s against 3.7 s and 2.4 s once compiled. Compiles are cached only for the life of the process.

With identical f32 weights and f32 arithmetic on both sides the TPU tracks the CPU closely, so the larger error on Q4_0 comes from the quantized arithmetic paths: llama.cpp's CPU rounds activations to 8 bits before each Q4_0 matrix multiply, and `bf16` mode rounds the weights.

#### Not supported yet

Flash attention (run with `-fa off`), mixture-of-experts ops, quantized types other than Q4_0 and Q8_0, ALiBi, attention sinks, and multi-section RoPE.
