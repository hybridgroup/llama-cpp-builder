// yzma_wasm.cpp is the WebAssembly shim between llama.cpp and the yzma
// pkg/llamawasm Go package.
//
// A WebAssembly module cannot use dlopen or libffi, so the Go bindings that
// yzma uses on native platforms do not work here. The Go code instead calls
// this shim through JavaScript. The rules of the interface are:
//
//   - Every function uses scalar arguments only. No struct crosses the
//     boundary, so the Go code does not need the wasm32 layout of any
//     llama.cpp struct.
//   - Every object is a small positive int32 handle. The Go code never holds
//     a WebAssembly address of a live object.
//   - A negative return value is an error. Use yzma_last_error to read the
//     text of the error.
//
// Increase YZMA_ABI_VERSION each time you change this interface. The Go code
// compares the value at startup and refuses a module that does not match.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"
#include "llama-ext.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define YZMA_ABI_VERSION 17

// Error codes. These are also in the Go code.
enum {
    YZMA_OK             =  0,
    YZMA_ERR_GENERIC    = -1,
    YZMA_ERR_HANDLE     = -2,
    YZMA_ERR_ALLOC      = -3,
    YZMA_ERR_LOAD       = -4,
    YZMA_ERR_TOO_SMALL  = -5,
};

// YZMA_ERR_BAD_HANDLE is the error of a bad handle in a function whose normal
// result can also be negative. llama_tokenize returns the negative of the
// number of tokens that it needs, and a token identifier can be -1, so those
// functions cannot use YZMA_ERR_HANDLE.
#define YZMA_ERR_BAD_HANDLE (-1000000)

namespace {

std::string last_error;

void set_error(const char * fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    last_error = buf;
}

// table holds objects of one type and gives each one an int32 handle. Handle 0
// is never used, so 0 is always an invalid handle.
//
// A handle is borrowed if another object owns the item. yzma_sampler_chain_get
// makes one, because the chain frees the samplers in it. The shim must not free
// a borrowed item.
//
// A borrowed handle can name its owner, which is a handle in another table.
// drop_owned_by removes the handles of an owner when the owner is freed.
template <typename T>
struct table {
    std::vector<T *> items;
    std::vector<bool> borrowed;
    std::vector<int> owners;

    int add(T * item) {
        return insert(item, false, 0);
    }

    int add_borrowed(T * item, int owner = 0) {
        return insert(item, true, owner);
    }

    int insert(T * item, bool other_owner, int owner) {
        for (size_t i = 0; i < items.size(); i++) {
            if (items[i] == nullptr) {
                items[i] = item;
                borrowed[i] = other_owner;
                owners[i] = owner;
                return (int) i + 1;
            }
        }
        items.push_back(item);
        borrowed.push_back(other_owner);
        owners.push_back(owner);
        return (int) items.size();
    }

    std::vector<int> drop_owned_by(int owner) {
        std::vector<int> dropped;
        for (size_t i = 0; i < items.size(); i++) {
            if (items[i] != nullptr && borrowed[i] && owners[i] == owner) {
                items[i] = nullptr;
                borrowed[i] = false;
                owners[i] = 0;
                dropped.push_back((int) i + 1);
            }
        }
        return dropped;
    }

    T * get(int handle) const {
        if (handle < 1 || (size_t) handle > items.size()) {
            return nullptr;
        }
        return items[handle - 1];
    }

    bool is_borrowed(int handle) const {
        if (handle < 1 || (size_t) handle > items.size()) {
            return false;
        }
        return borrowed[handle - 1];
    }

    int handle_of(const T * item) const {
        for (size_t i = 0; i < items.size(); i++) {
            if (items[i] != nullptr && items[i] == item) {
                return (int) i + 1;
            }
        }
        return 0;
    }

    T * take(int handle) {
        T * item = get(handle);
        if (item != nullptr) {
            items[handle - 1] = nullptr;
            borrowed[handle - 1] = false;
            owners[handle - 1] = 0;
        }
        return item;
    }
};

table<llama_model>              models;
table<llama_context>            contexts;
table<const llama_vocab>        vocabs;
table<llama_sampler>            samplers;
table<mtmd_context>             mtmd_contexts;
table<mtmd_bitmap>              bitmaps;
table<mtmd_input_chunks>        chunk_lists;
table<mtmd_input_chunk>         chunks_one;
table<const mtmd_image_tokens>  image_tokens;
table<mtmd_batch>               mtmd_batches;

// abort_flag is in the memory of the module. The build with threads has that
// memory in a SharedArrayBuffer, so the page can set the flag during a decode.
alignas(4) int32_t abort_flag = 0;

bool abort_check(void * /* data */) {
    return __atomic_load_n(&abort_flag, __ATOMIC_RELAXED) != 0;
}

// drop_chunk_children removes the image tokens that a chunk handle owns.
void drop_chunk_children(int chunk) {
    image_tokens.drop_owned_by(chunk);
}

// split_strings makes a vector of pointers into a buffer that holds n strings
// with a NUL byte after each one. A pointer to an array of pointers cannot
// cross the boundary, thus the Go side sends a list of strings in this shape.
std::vector<const char *> split_strings(const char * blob, int n) {
    std::vector<const char *> out;
    if (blob == nullptr || n <= 0) {
        return out;
    }

    out.reserve((size_t) n);
    const char * p = blob;
    for (int i = 0; i < n; i++) {
        out.push_back(p);
        p += strlen(p) + 1;
    }
    return out;
}

// copy_text puts a string of llama.cpp into buf with a NUL byte after it. It
// gives the number of bytes of the text, or YZMA_ERR_TOO_SMALL if buf is too
// small.
int copy_text(const char * text, char * buf, int cap) {
    if (text == nullptr) {
        return 0;
    }

    const int n = (int) strlen(text);
    if (cap < n + 1) {
        return YZMA_ERR_TOO_SMALL;
    }
    memcpy(buf, text, (size_t) n + 1);
    return n;
}

// log_level holds the lowest level of message that goes to the console. A
// value more than GGML_LOG_LEVEL_ERROR stops all messages.
int log_level = GGML_LOG_LEVEL_WARN;

void log_callback(ggml_log_level level, const char * text, void * /* user_data */) {
    if ((int) level < log_level) {
        return;
    }
    fputs(text, stderr);
}

// mtmd_log_level is log_level for the messages of mtmd.
int mtmd_log_level = GGML_LOG_LEVEL_WARN;

void mtmd_log_callback(ggml_log_level level, const char * text, void * /* user_data */) {
    if ((int) level < mtmd_log_level) {
        return;
    }
    fputs(text, stderr);
}

// check_nmse is the normalized mean squared error of test against ref, which is
// mse(ref, test) divided by mse(ref, 0). The same measure that the
// test-backend-ops program of llama.cpp uses.
double check_nmse(const float * ref, const float * test, size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double) ref[i] - (double) test[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    if (den == 0.0) {
        return num == 0.0 ? 0.0 : 1.0;
    }
    return num / den;
}

// The shape of the graph of the self test. A matrix multiply of f16 weights by
// f32 activations is the op that a language model spends most of its time in,
// and the WebGPU backend needs f16 shaders, so this covers the path that
// matters.
enum {
    CHECK_K = 256, // length of a row
    CHECK_M = 64,  // rows of the weights
    CHECK_N = 8,   // columns of the activations
    CHECK_OUT = CHECK_M * CHECK_N,
};

// check_run builds the graph on one backend, fills it with the given values,
// and writes the result into out. It returns false if any step fails.
bool check_run(ggml_backend_t backend, const ggml_fp16_t * wdata, const float * adata, float * out) {
    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;

    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        set_error("self test cannot make a ggml context");
        return false;
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, CHECK_K, CHECK_M);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, CHECK_K, CHECK_N);
    ggml_tensor * r = ggml_mul_mat(ctx, w, a);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, r);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        set_error("self test cannot allocate the tensors of %s", ggml_backend_name(backend));
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(w, wdata, 0, ggml_nbytes(w));
    ggml_backend_tensor_set(a, adata, 0, ggml_nbytes(a));

    const bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_get(r, out, 0, ggml_nbytes(r));
    } else {
        set_error("self test cannot compute the graph on %s", ggml_backend_name(backend));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

} // namespace

extern "C" {

int yzma_abi_version(void) {
    return YZMA_ABI_VERSION;
}

// yzma_last_error copies the text of the last error into buf and returns the
// number of bytes copied, without the terminating zero byte. The return value
// is YZMA_ERR_TOO_SMALL if buf is too small.
int yzma_last_error(char * buf, int cap) {
    const int n = (int) last_error.size();
    if (cap < n + 1) {
        return YZMA_ERR_TOO_SMALL;
    }
    memcpy(buf, last_error.c_str(), (size_t) n + 1);
    return n;
}

void yzma_log_set_verbosity(int level) {
    log_level = level;
    llama_log_set(log_callback, nullptr);
}

void yzma_mtmd_log_set_verbosity(int level) {
    mtmd_log_level = level;
    mtmd_helper_log_set(mtmd_log_callback, nullptr);
}

// yzma_gpu_device copies the name of the first device that is not the CPU into
// buf and returns the number of bytes copied. The return value is 0 if
// llama.cpp has no device other than the CPU, which is what a build for the CPU
// always reports.
//
// A page can ask for WebGPU and still land on the CPU: the backend of llama.cpp
// gives no device if the adapter of the browser has no support for f16 shaders.
// This call says what llama.cpp really has, and not what the browser has.
int yzma_gpu_device(char * buf, int cap) {
    const size_t count = ggml_backend_dev_count();

    for (size_t i = 0; i < count; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }

        const char * name = ggml_backend_dev_name(dev);
        if (name == nullptr) {
            continue;
        }

        const int n = (int) strlen(name);
        if (cap < n + 1) {
            return YZMA_ERR_TOO_SMALL;
        }
        memcpy(buf, name, (size_t) n + 1);
        return n;
    }

    return 0;
}

// yzma_backend_check tests the device that is not the CPU. It runs one small
// matrix multiply on that device and the same one on the CPU, then compares the
// two results. The return value is 0 if the device agrees with the CPU, 1 if it
// gives wrong values, and a negative error code if the test cannot run.
//
// Some drivers give a WebGPU adapter that llama.cpp accepts and that then
// computes nonsense. A model on such a device answers with random tokens of the
// vocabulary. No property of the answer tells this apart from a weak model, so
// the only sure test is a comparison against the CPU.
//
// Call this after yzma_backend_init and before a model loads. The return value
// of 0 also comes back for a build that has only the CPU, because then there is
// nothing to test.
int yzma_backend_check(void) {
    ggml_backend_dev_t gpu = nullptr;

    const size_t count = ggml_backend_dev_count();
    for (size_t i = 0; i < count; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            gpu = dev;
            break;
        }
    }
    if (gpu == nullptr) {
        return 0;
    }

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        set_error("self test has no CPU device to compare against");
        return YZMA_ERR_GENERIC;
    }

    // The values stay in [-1,1] and come from a fixed sequence, so every run of
    // the test gives the same numbers.
    std::vector<ggml_fp16_t> wdata(CHECK_K * CHECK_M);
    std::vector<float>       adata(CHECK_K * CHECK_N);
    uint32_t seed = 1234567u;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return (float) ((double) (seed >> 8) / (double) (1u << 23)) - 1.0f;
    };
    for (size_t i = 0; i < wdata.size(); i++) {
        wdata[i] = ggml_fp32_to_fp16(next());
    }
    for (size_t i = 0; i < adata.size(); i++) {
        adata[i] = next();
    }

    ggml_backend_t gpu_backend = ggml_backend_dev_init(gpu, nullptr);
    if (gpu_backend == nullptr) {
        set_error("self test cannot start the %s backend", ggml_backend_dev_name(gpu));
        return YZMA_ERR_GENERIC;
    }
    ggml_backend_t cpu_backend = ggml_backend_dev_init(cpu, nullptr);
    if (cpu_backend == nullptr) {
        set_error("self test cannot start the CPU backend");
        ggml_backend_free(gpu_backend);
        return YZMA_ERR_GENERIC;
    }

    std::vector<float> got(CHECK_OUT);
    std::vector<float> want(CHECK_OUT);

    int result = YZMA_ERR_GENERIC;
    if (check_run(cpu_backend, wdata.data(), adata.data(), want.data()) &&
        check_run(gpu_backend, wdata.data(), adata.data(), got.data())) {

        // A correct f16 multiply on a GPU differs from the CPU only in the last
        // bits, which gives an error near 1e-6. Noise gives an error near 1.
        // The limit sits far from both, so a slow or an odd but correct driver
        // does not raise a false alarm.
        // A value that is not a number makes the error not a number, and an
        // infinite value makes it infinite. Neither is less than the limit,
        // thus this one test covers those results as well.
        const double err = check_nmse(want.data(), got.data(), want.size());

        result = err < 1e-2 ? 0 : 1;
        if (result == 1) {
            set_error("the %s backend gives wrong values, error %g", ggml_backend_dev_name(gpu), err);
        }
    }

    ggml_backend_free(cpu_backend);
    ggml_backend_free(gpu_backend);
    return result;
}

void yzma_backend_init(void) {
    llama_log_set(log_callback, nullptr);
    llama_backend_init();
}

void yzma_backend_free(void) {
    llama_backend_free();
}

//
// model
//

// yzma_model_load loads a model from a file in the filesystem of the module.
// llama_model_params has no use_mmap member: Emscripten has no mmap, so
// llama.cpp reads the file.
int yzma_model_load(const char * path, int n_gpu_layers) {
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(path, params);
    if (model == nullptr) {
        set_error("cannot load model from %s", path);
        return YZMA_ERR_LOAD;
    }
    return models.add(model);
}

// The fields of yzma_model_load_params, in this order. A new field goes at the
// end, so an older caller still works.
enum {
    MP_N_GPU_LAYERS,
    MP_VOCAB_ONLY,
    MP_CHECK_TENSORS,
    MP_COUNT,
};

// yzma_model_load_params loads a model with n fields in the order of the MP_
// values. A field past n keeps the default of llama.cpp.
int yzma_model_load_params(const char * path, const int32_t * values, int n) {
    if (n < 0 || (n > 0 && values == nullptr)) {
        set_error("invalid model parameters");
        return YZMA_ERR_GENERIC;
    }

    llama_model_params params = llama_model_default_params();
    if (n > MP_N_GPU_LAYERS) {
        params.n_gpu_layers = values[MP_N_GPU_LAYERS];
    }
    if (n > MP_VOCAB_ONLY) {
        params.vocab_only = values[MP_VOCAB_ONLY] != 0;
    }
    if (n > MP_CHECK_TENSORS) {
        params.check_tensors = values[MP_CHECK_TENSORS] != 0;
    }

    llama_model * model = llama_model_load_from_file(path, params);
    if (model == nullptr) {
        set_error("cannot load model from %s", path);
        return YZMA_ERR_LOAD;
    }
    return models.add(model);
}

void yzma_model_free(int model) {
    llama_model * m = models.take(model);
    if (m != nullptr) {
        llama_model_free(m);
    }
}

int yzma_model_get_vocab(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    const llama_vocab * vocab = llama_model_get_vocab(m);
    if (vocab == nullptr) {
        set_error("model %d has no vocab", model);
        return YZMA_ERR_GENERIC;
    }
    return vocabs.add(vocab);
}

int yzma_model_n_embd(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_n_embd(m);
}

int yzma_model_n_ctx_train(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_n_ctx_train(m);
}

// The calls that describe a model. Each one gives YZMA_ERR_HANDLE for a bad
// handle, except the two whose normal result can be negative.

int yzma_model_n_embd_inp(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_embd_inp(m);
}

int yzma_model_n_embd_out(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_embd_out(m);
}

int yzma_model_n_layer(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_layer(m);
}

int yzma_model_n_layer_nextn(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_layer_nextn(m);
}

int yzma_model_n_head(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_head(m);
}

int yzma_model_n_head_kv(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_head_kv(m);
}

int yzma_model_n_swa(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_swa(m);
}

int yzma_model_n_layer_swa(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_layer_swa(m);
}

// yzma_model_dflash_variant gives -1 for a model that is not a DFlash draft.
int yzma_model_dflash_variant(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_dflash_variant(m);
}

int yzma_model_dflash_selector_top_k(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_dflash_selector_top_k(m);
}

// yzma_model_target_layer_ids copies up to cap layer ids of the target model
// that a draft model reads into out, and gives the number of ids.
int yzma_model_target_layer_ids(int model, int * out, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    const int n = (int) llama_model_target_layer_ids_n(m);
    const int32_t * ids = llama_model_target_layer_ids(m);
    if (ids == nullptr) {
        return 0;
    }
    for (int i = 0; i < n && i < cap; i++) {
        out[i] = ids[i];
    }
    return n;
}

int yzma_model_n_cls_out(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_n_cls_out(m);
}

int yzma_model_ftype(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_ftype(m);
}

int yzma_model_has_encoder(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_has_encoder(m);
}

int yzma_model_has_decoder(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_has_decoder(m);
}

int yzma_model_is_recurrent(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_is_recurrent(m);
}

int yzma_model_is_hybrid(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_is_hybrid(m);
}

int yzma_model_is_diffusion(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_model_is_diffusion(m);
}

// A rope type and the start token of a decoder can be -1, thus a bad handle
// gives YZMA_ERR_BAD_HANDLE.
int yzma_model_rope_type(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_BAD_HANDLE;
    }
    return (int) llama_model_rope_type(m);
}

int yzma_model_decoder_start_token(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_model_decoder_start_token(m);
}

// A size and a number of parameters do not fit an int, thus these give a
// double. It holds every whole number to 2^53, which is far above the size of
// a model. A bad handle gives -1.
double yzma_model_size(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return -1;
    }
    return (double) llama_model_size(m);
}

double yzma_model_n_params(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return -1;
    }
    return (double) llama_model_n_params(m);
}

// A bad handle gives 0, which is not a scale that a model uses.
float yzma_model_rope_freq_scale_train(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return 0;
    }
    return llama_model_rope_freq_scale_train(m);
}

int yzma_model_desc(int model, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_desc(m, buf, (size_t) cap);
}

// yzma_model_chat_template copies the built-in chat template of the model into
// buf. The return value is 0 if the model has no template.
int yzma_model_chat_template(int model, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    const char * tmpl = llama_model_chat_template(m, nullptr);
    if (tmpl == nullptr) {
        return 0;
    }
    const int n = (int) strlen(tmpl);
    if (cap < n + 1) {
        return YZMA_ERR_TOO_SMALL;
    }
    memcpy(buf, tmpl, (size_t) n + 1);
    return n;
}

// yzma_model_decision_label copies the label of option index of a decision
// model into buf. The return value is 0 if the model has no such label.
int yzma_model_decision_label(int model, int index, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    if (index < 0) {
        return 0;
    }
    return copy_text(llama_model_decision_label(m, (uint32_t) index), buf, cap);
}

// yzma_chat_apply_template puts one message into the chat format of the model
// and copies the result into buf.
//
// One message is enough for a prompt with a question about an image, which is
// what the multimodal calls need. A chat with turns needs more than this.
int yzma_chat_apply_template(int model, const char * role, const char * content,
                             int add_assistant, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }

    const char * tmpl = llama_model_chat_template(m, nullptr);
    if (tmpl == nullptr) {
        set_error("model %d has no chat template", model);
        return YZMA_ERR_GENERIC;
    }

    llama_chat_message message = { role, content };
    const int32_t n = llama_chat_apply_template(tmpl, &message, 1, add_assistant != 0, buf, cap);
    if (n > cap) {
        return YZMA_ERR_TOO_SMALL;
    }
    if (n < 0) {
        set_error("llama_chat_apply_template returned %d", n);
        return YZMA_ERR_GENERIC;
    }
    return n;
}

// yzma_chat_apply_template_n puts n messages into a chat format and copies the
// result into buf. tmpl is the text or the name of a template. roles and
// contents each hold n strings with a NUL byte after each one.
int yzma_chat_apply_template_n(const char * tmpl, const char * roles, const char * contents, int n,
                               int add_assistant, char * buf, int cap) {
    if (tmpl == nullptr || n < 0 || (n > 0 && (roles == nullptr || contents == nullptr))) {
        set_error("a chat needs a template and %d roles and contents", n);
        return YZMA_ERR_GENERIC;
    }

    const std::vector<const char *> r = split_strings(roles, n);
    const std::vector<const char *> c = split_strings(contents, n);
    std::vector<llama_chat_message> chat((size_t) n);
    for (int i = 0; i < n; i++) {
        chat[(size_t) i] = { r[(size_t) i], c[(size_t) i] };
    }

    const int32_t got = llama_chat_apply_template(tmpl, chat.data(), chat.size(), add_assistant != 0, buf, cap);
    if (got < 0) {
        set_error("llama_chat_apply_template returned %d", got);
        return YZMA_ERR_GENERIC;
    }
    if (got > cap) {
        return YZMA_ERR_TOO_SMALL;
    }
    return got;
}

// yzma_chat_builtin_templates copies the names of the built-in chat templates
// into buf with a NUL byte after each one, and gives the number of bytes.
int yzma_chat_builtin_templates(char * buf, int cap) {
    const int32_t count = llama_chat_builtin_templates(nullptr, 0);
    if (count <= 0) {
        return 0;
    }

    std::vector<const char *> names((size_t) count);
    llama_chat_builtin_templates(names.data(), names.size());

    size_t n = 0;
    for (const char * name : names) {
        n += strlen(name) + 1;
    }
    if ((size_t) cap < n) {
        return YZMA_ERR_TOO_SMALL;
    }

    char * p = buf;
    for (const char * name : names) {
        const size_t len = strlen(name) + 1;
        memcpy(p, name, len);
        p += len;
    }
    return (int) n;
}

//
// context
//

// kv_unified below zero and n_outputs_max below one keep the defaults of llama.cpp.
static int context_new(int model, int n_ctx, int n_batch, int n_ubatch, int n_threads,
                       int embeddings, int pooling_type, int n_seq_max, int no_perf,
                       int kv_unified, int n_outputs_max) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }

    llama_context_params params = llama_context_default_params();
    if (n_seq_max > 0) {
        params.n_seq_max = (uint32_t) n_seq_max;
    }
    if (n_ctx > 0) {
        params.n_ctx = (uint32_t) n_ctx;
    }
    if (n_batch > 0) {
        params.n_batch = (uint32_t) n_batch;
    }
    if (n_ubatch > 0) {
        params.n_ubatch = (uint32_t) n_ubatch;
    }
    if (n_threads > 0) {
        params.n_threads       = n_threads;
        params.n_threads_batch = n_threads;
    }
    params.embeddings   = embeddings != 0;
    params.pooling_type = (enum llama_pooling_type) pooling_type;
    params.no_perf      = no_perf != 0;
    if (kv_unified >= 0) {
        params.kv_unified = kv_unified != 0;
    }
    if (n_outputs_max > 0) {
        params.n_outputs_max = (uint32_t) n_outputs_max;
    }

    llama_context * ctx = llama_init_from_model(m, params);
    if (ctx == nullptr) {
        set_error("cannot make a context for model %d", model);
        return YZMA_ERR_LOAD;
    }
    return contexts.add(ctx);
}

// yzma_context_new makes a context that holds one sequence.
int yzma_context_new(int model, int n_ctx, int n_batch, int n_ubatch, int n_threads,
                     int embeddings, int pooling_type) {
    return context_new(model, n_ctx, n_batch, n_ubatch, n_threads, embeddings, pooling_type, 1, 1, -1, 0);
}

// yzma_context_new_seq makes a context that holds n_seq_max sequences. A batch
// that carries more than one sequence needs it.
int yzma_context_new_seq(int model, int n_ctx, int n_batch, int n_ubatch, int n_threads,
                         int embeddings, int pooling_type, int n_seq_max) {
    return context_new(model, n_ctx, n_batch, n_ubatch, n_threads, embeddings, pooling_type, n_seq_max, 1, -1, 0);
}

// yzma_context_new_ext also takes no_perf. A context with no_perf 0 measures
// the time of each batch, which yzma_perf_context gives.
int yzma_context_new_ext(int model, int n_ctx, int n_batch, int n_ubatch, int n_threads,
                         int embeddings, int pooling_type, int n_seq_max, int no_perf) {
    return context_new(model, n_ctx, n_batch, n_ubatch, n_threads, embeddings, pooling_type, n_seq_max, no_perf, -1, 0);
}

// yzma_context_new_kv also takes kv_unified and n_outputs_max. With kv_unified
// the sequences share one cache, so each of them can hold the whole context.
// n_outputs_max bounds the outputs of one batch, and with it the buffer of the
// logits that the context reserves.
int yzma_context_new_kv(int model, int n_ctx, int n_batch, int n_ubatch, int n_threads,
                        int embeddings, int pooling_type, int n_seq_max, int no_perf,
                        int kv_unified, int n_outputs_max) {
    return context_new(model, n_ctx, n_batch, n_ubatch, n_threads, embeddings, pooling_type, n_seq_max, no_perf,
                       kv_unified, n_outputs_max);
}

// The fields of yzma_context_default_params and yzma_context_new_params, in
// this order. A new field goes at the end, so an older caller still works.
enum {
    CP_N_CTX,
    CP_N_BATCH,
    CP_N_UBATCH,
    CP_N_SEQ_MAX,
    CP_N_OUTPUTS_MAX,
    CP_N_THREADS,
    CP_N_THREADS_BATCH,
    CP_POOLING_TYPE,
    CP_FLASH_ATTN_TYPE,
    CP_TYPE_K,
    CP_TYPE_V,
    CP_EMBEDDINGS,
    CP_OFFLOAD_KQV,
    CP_NO_PERF,
    CP_OP_OFFLOAD,
    CP_SWA_FULL,
    CP_KV_UNIFIED,
    CP_COUNT,
};

// yzma_context_default_params writes up to n fields of the default context
// parameters into out, and gives the number of fields that the shim knows.
int yzma_context_default_params(int32_t * out, int n) {
    const llama_context_params p = llama_context_default_params();
    const int32_t values[CP_COUNT] = {
        (int32_t) p.n_ctx,
        (int32_t) p.n_batch,
        (int32_t) p.n_ubatch,
        (int32_t) p.n_seq_max,
        (int32_t) p.n_outputs_max,
        p.n_threads,
        p.n_threads_batch,
        (int32_t) p.pooling_type,
        (int32_t) p.flash_attn_type,
        (int32_t) p.type_k,
        (int32_t) p.type_v,
        p.embeddings ? 1 : 0,
        p.offload_kqv ? 1 : 0,
        p.no_perf ? 1 : 0,
        p.op_offload ? 1 : 0,
        p.swa_full ? 1 : 0,
        p.kv_unified ? 1 : 0,
    };
    for (int i = 0; i < n && i < CP_COUNT; i++) {
        out[i] = values[i];
    }
    return CP_COUNT;
}

// yzma_context_new_params makes a context from n fields in the order of the
// CP_ values. A field past n keeps the default of llama.cpp, and so does a
// size or a thread count below one.
int yzma_context_new_params(int model, const int32_t * values, int n) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    if (n < 0 || (n > 0 && values == nullptr)) {
        set_error("invalid context parameters");
        return YZMA_ERR_GENERIC;
    }

    int32_t v[CP_COUNT];
    yzma_context_default_params(v, CP_COUNT);
    for (int i = 0; i < n && i < CP_COUNT; i++) {
        v[i] = values[i];
    }

    for (int t : { CP_TYPE_K, CP_TYPE_V }) {
        if (v[t] < 0 || v[t] >= GGML_TYPE_COUNT) {
            set_error("invalid cache type %d", v[t]);
            return YZMA_ERR_GENERIC;
        }
    }

    llama_context_params params = llama_context_default_params();
    if (v[CP_N_CTX] > 0) {
        params.n_ctx = (uint32_t) v[CP_N_CTX];
    }
    if (v[CP_N_BATCH] > 0) {
        params.n_batch = (uint32_t) v[CP_N_BATCH];
    }
    if (v[CP_N_UBATCH] > 0) {
        params.n_ubatch = (uint32_t) v[CP_N_UBATCH];
    }
    if (v[CP_N_SEQ_MAX] > 0) {
        params.n_seq_max = (uint32_t) v[CP_N_SEQ_MAX];
    }
    if (v[CP_N_OUTPUTS_MAX] > 0) {
        params.n_outputs_max = (uint32_t) v[CP_N_OUTPUTS_MAX];
    }
    if (v[CP_N_THREADS] > 0) {
        params.n_threads       = v[CP_N_THREADS];
        params.n_threads_batch = v[CP_N_THREADS];
    }
    if (v[CP_N_THREADS_BATCH] > 0) {
        params.n_threads_batch = v[CP_N_THREADS_BATCH];
    }
    params.pooling_type    = (enum llama_pooling_type) v[CP_POOLING_TYPE];
    params.flash_attn_type = (enum llama_flash_attn_type) v[CP_FLASH_ATTN_TYPE];
    params.type_k          = (enum ggml_type) v[CP_TYPE_K];
    params.type_v          = (enum ggml_type) v[CP_TYPE_V];
    params.embeddings      = v[CP_EMBEDDINGS] != 0;
    params.offload_kqv     = v[CP_OFFLOAD_KQV] != 0;
    params.no_perf         = v[CP_NO_PERF] != 0;
    params.op_offload      = v[CP_OP_OFFLOAD] != 0;
    params.swa_full        = v[CP_SWA_FULL] != 0;
    params.kv_unified      = v[CP_KV_UNIFIED] != 0;

    llama_context * ctx = llama_init_from_model(m, params);
    if (ctx == nullptr) {
        set_error("cannot make a context for model %d", model);
        return YZMA_ERR_LOAD;
    }
    return contexts.add(ctx);
}

void yzma_context_free(int ctx) {
    llama_context * c = contexts.take(ctx);
    if (c != nullptr) {
        llama_free(c);
    }
}

int yzma_context_n_ctx(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_n_ctx(c);
}

int yzma_context_n_batch(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_n_batch(c);
}

int yzma_context_n_ubatch(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_n_ubatch(c);
}

int yzma_context_n_seq_max(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_n_seq_max(c);
}

int yzma_context_n_ctx_seq(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_n_ctx_seq(c);
}

int yzma_context_n_threads(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return llama_n_threads(c);
}

int yzma_context_n_threads_batch(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return llama_n_threads_batch(c);
}

int yzma_context_n_rs_seq(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_n_rs_seq(c);
}

// yzma_set_n_threads changes the threads of a context after it is made.
int yzma_set_n_threads(int ctx, int n_threads, int n_threads_batch) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_set_n_threads(c, n_threads, n_threads_batch);
    return YZMA_OK;
}

// yzma_context_pooling_type gives how the context pools the embeddings. A
// pooling type can be -1, thus a bad handle gives YZMA_ERR_BAD_HANDLE.
int yzma_context_pooling_type(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_BAD_HANDLE;
    }
    return (int) llama_pooling_type(c);
}

// yzma_set_embeddings says if a decode gives the embeddings in place of the
// logits.
int yzma_set_embeddings(int ctx, int embeddings) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_set_embeddings(c, embeddings != 0);
    return YZMA_OK;
}

// yzma_set_causal_attn says if the attention is causal. An embedding model
// needs the attention of every token to every other one.
int yzma_set_causal_attn(int ctx, int causal) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_set_causal_attn(c, causal != 0);
    return YZMA_OK;
}

// yzma_get_causal_attn gives 1 if the attention is causal.
int yzma_get_causal_attn(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return llama_get_causal_attn(c) ? 1 : 0;
}

// yzma_get_model gives the handle of the model of a context.
int yzma_get_model(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const int handle = models.handle_of(llama_get_model(c));
    if (handle == 0) {
        set_error("the model of context %d has no handle", ctx);
        return YZMA_ERR_HANDLE;
    }
    return handle;
}

// yzma_synchronize waits for the computation of the context to end.
int yzma_synchronize(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_synchronize(c);
    return YZMA_OK;
}

// memory_of gives the memory of a context, or nullptr with the error set.
static llama_memory_t memory_of(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return nullptr;
    }
    return llama_get_memory(c);
}

int yzma_memory_clear(int ctx, int clear_data) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    llama_memory_clear(mem, clear_data != 0);
    return YZMA_OK;
}

// yzma_memory_seq_rm removes the tokens of a sequence between p0 and p1. A
// negative p0 is the start of the sequence and a negative p1 is the end of it.
// The result is 1 if the memory removed the tokens and 0 if it cannot, which
// happens when the memory keeps only whole sequences.
int yzma_memory_seq_rm(int ctx, int seq_id, int p0, int p1) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    return llama_memory_seq_rm(mem, (llama_seq_id) seq_id, (llama_pos) p0, (llama_pos) p1) ? 1 : 0;
}

// yzma_memory_seq_cp copies the tokens of one sequence between p0 and p1 into
// another sequence.
int yzma_memory_seq_cp(int ctx, int seq_id_src, int seq_id_dst, int p0, int p1) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    llama_memory_seq_cp(mem, (llama_seq_id) seq_id_src, (llama_seq_id) seq_id_dst,
                        (llama_pos) p0, (llama_pos) p1);
    return YZMA_OK;
}

// yzma_memory_seq_keep removes every sequence except one.
int yzma_memory_seq_keep(int ctx, int seq_id) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    llama_memory_seq_keep(mem, (llama_seq_id) seq_id);
    return YZMA_OK;
}

// yzma_memory_seq_add moves the tokens of a sequence between p0 and p1 by
// delta positions. This is how a program shifts a context that is full.
int yzma_memory_seq_add(int ctx, int seq_id, int p0, int p1, int delta) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    llama_memory_seq_add(mem, (llama_seq_id) seq_id, (llama_pos) p0, (llama_pos) p1, (llama_pos) delta);
    return YZMA_OK;
}

// yzma_memory_seq_div divides the positions of the tokens of a sequence
// between p0 and p1 by d.
int yzma_memory_seq_div(int ctx, int seq_id, int p0, int p1, int d) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    llama_memory_seq_div(mem, (llama_seq_id) seq_id, (llama_pos) p0, (llama_pos) p1, d);
    return YZMA_OK;
}

// yzma_memory_seq_pos_min gives the smallest position of a sequence, and -1 if
// the sequence is empty. A position is a normal negative value here, thus a bad
// handle gives YZMA_ERR_BAD_HANDLE.
int yzma_memory_seq_pos_min(int ctx, int seq_id) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_BAD_HANDLE;
    }
    return (int) llama_memory_seq_pos_min(mem, (llama_seq_id) seq_id);
}

// yzma_memory_seq_pos_max gives the largest position of a sequence, and -1 if
// the sequence is empty.
int yzma_memory_seq_pos_max(int ctx, int seq_id) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_BAD_HANDLE;
    }
    return (int) llama_memory_seq_pos_max(mem, (llama_seq_id) seq_id);
}

// yzma_memory_can_shift tells if the memory accepts yzma_memory_seq_add.
int yzma_memory_can_shift(int ctx) {
    llama_memory_t mem = memory_of(ctx);
    if (mem == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    return llama_memory_can_shift(mem) ? 1 : 0;
}

//
// vocab
//

int yzma_tokenize(int vocab, const char * text, int text_len, int * out, int out_cap,
                  int add_special, int parse_special) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_tokenize(v, text, text_len, (llama_token *) out, out_cap,
                          add_special != 0, parse_special != 0);
}

int yzma_token_to_piece(int vocab, int token, char * buf, int cap, int lstrip, int special) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_token_to_piece(v, (llama_token) token, buf, cap, lstrip, special != 0);
}

// yzma_detokenize copies the text of n tokens into buf. A negative result is
// the negative of the number of bytes that buf needs.
int yzma_detokenize(int vocab, const int * tokens, int n_tokens, char * buf, int cap,
                    int remove_special, int unparse_special) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_detokenize(v, (const llama_token *) tokens, n_tokens, buf, cap,
                            remove_special != 0, unparse_special != 0);
}

int yzma_vocab_is_eog(int vocab, int token) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_is_eog(v, (llama_token) token) ? 1 : 0;
}

int yzma_vocab_bos(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_bos(v);
}

int yzma_vocab_eos(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_eos(v);
}

int yzma_vocab_n_tokens(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_n_tokens(v);
}

int yzma_vocab_get_add_bos(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_get_add_bos(v) ? 1 : 0;
}

// yzma_vocab_eot gives the token that ends a turn.
int yzma_vocab_eot(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_eot(v);
}

// yzma_vocab_sep gives the token that separates two sentences.
int yzma_vocab_sep(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_sep(v);
}

// yzma_vocab_nl gives the token of a new line.
int yzma_vocab_nl(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_nl(v);
}

// yzma_vocab_pad gives the token that fills a batch.
int yzma_vocab_pad(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_pad(v);
}

// yzma_vocab_mask gives the token that hides a position.
int yzma_vocab_mask(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_mask(v);
}

// yzma_vocab_fim_pre gives the token before the text of a fill in the middle prompt.
int yzma_vocab_fim_pre(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_fim_pre(v);
}

// yzma_vocab_fim_suf gives the token after the text of a fill in the middle prompt.
int yzma_vocab_fim_suf(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_fim_suf(v);
}

// yzma_vocab_fim_mid gives the token of the middle of a fill in the middle prompt.
int yzma_vocab_fim_mid(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_fim_mid(v);
}

// yzma_vocab_fim_pad gives the token that fills a fill in the middle prompt.
int yzma_vocab_fim_pad(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_fim_pad(v);
}

// yzma_vocab_fim_rep gives the token of the repository of a fill in the middle prompt.
int yzma_vocab_fim_rep(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_fim_rep(v);
}

// yzma_vocab_fim_sep gives the token that separates the files of a fill in the middle prompt.
int yzma_vocab_fim_sep(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_fim_sep(v);
}

int yzma_vocab_get_add_eos(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_get_add_eos(v) ? 1 : 0;
}

int yzma_vocab_get_add_sep(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_get_add_sep(v) ? 1 : 0;
}

int yzma_vocab_is_control(int vocab, int token) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_vocab_is_control(v, (llama_token) token) ? 1 : 0;
}

// yzma_vocab_get_attr gives the attributes of a token. Each value of
// llama_token_attr is 0 or more, thus YZMA_ERR_HANDLE is sufficient here.
int yzma_vocab_get_attr(int vocab, int token) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_vocab_get_attr(v, (llama_token) token);
}

// yzma_vocab_type gives the kind of the tokenizer. Each value of
// llama_vocab_type is 0 or more, thus YZMA_ERR_HANDLE is sufficient here.
int yzma_vocab_type(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_vocab_type(v);
}

// yzma_vocab_get_score gives the score of a token. A result of this shape
// cannot carry an error, thus a bad handle gives 0.0f.
float yzma_vocab_get_score(int vocab, int token) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return 0.0f;
    }
    return llama_vocab_get_score(v, (llama_token) token);
}

// yzma_vocab_get_text copies the text of a token into buf. The vocabulary owns
// the text of llama_vocab_get_text, thus this makes a copy.
//
// The text is the raw form in the vocabulary, which holds the marks of the
// tokenizer. Use yzma_token_to_piece for the text that a program prints.
int yzma_vocab_get_text(int vocab, int token, char * buf, int cap) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_HANDLE;
    }
    return copy_text(llama_vocab_get_text(v, (llama_token) token), buf, cap);
}

// yzma_vocab_get_suppress_tokens copies the tokens that the model suppresses
// into out. It gives the number of tokens, or the negative of the number that
// out needs.
int yzma_vocab_get_suppress_tokens(int vocab, int * out, int cap) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_BAD_HANDLE;
    }

    int32_t n = 0;
    const llama_token * tokens = llama_vocab_get_suppress_tokens(v, &n);
    if (tokens == nullptr || n <= 0) {
        return 0;
    }
    if (cap < n) {
        return -n;
    }

    memcpy(out, tokens, (size_t) n * sizeof(llama_token));
    return n;
}

//
// inference
//

// yzma_decode runs one batch of tokens through the model. The positions of the
// tokens come from the state of the context, the same as llama_batch_get_one.
int yzma_decode(int ctx, const int * tokens, int n_tokens) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_batch batch = llama_batch_get_one((llama_token *) tokens, n_tokens);
    const int rc = llama_decode(c, batch);
    if (rc != 0) {
        set_error("llama_decode returned %d", rc);
    }
    return rc;
}

int yzma_encode(int ctx, const int * tokens, int n_tokens) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_batch batch = llama_batch_get_one((llama_token *) tokens, n_tokens);
    const int rc = llama_encode(c, batch);
    if (rc != 0) {
        set_error("llama_encode returned %d", rc);
    }
    return rc;
}

// run_batch makes a llama_batch out of the parallel arrays that the Go side
// wrote into the memory of the module, and then decodes or encodes it.
//
// llama_batch keeps seq_id as an array of pointers, one for each token, and a
// pointer to an array of pointers cannot cross the boundary. The Go side thus
// sends one flat array of n_tokens * n_seq_max identifiers, and this makes the
// pointers into it. The arrays stay the property of the Go side: llama.cpp
// reads them during the call and keeps none of them.
static int run_batch(int ctx, const int * tokens, const int * pos, const int * n_seq_id,
                     const int * seq_ids, int n_seq_max, const signed char * logits,
                     int n_tokens, bool encode) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    if (n_tokens <= 0 || n_seq_max <= 0) {
        set_error("a batch needs a minimum of one token and one sequence, got %d and %d",
                  n_tokens, n_seq_max);
        return YZMA_ERR_GENERIC;
    }

    // llama_batch_init makes room for one pointer more than the number of
    // tokens and leaves the last one empty. Do the same here.
    std::vector<llama_seq_id *> seq_ptrs((size_t) n_tokens + 1, nullptr);
    for (int i = 0; i < n_tokens; i++) {
        seq_ptrs[(size_t) i] = (llama_seq_id *) seq_ids + (size_t) i * (size_t) n_seq_max;
    }

    llama_batch batch = {};
    batch.n_tokens = n_tokens;
    batch.token    = (llama_token *) tokens;
    batch.pos      = (llama_pos *) pos;
    batch.n_seq_id = (int32_t *) n_seq_id;
    batch.seq_id   = seq_ptrs.data();
    batch.logits   = (int8_t *) logits;

    const int rc = encode ? llama_encode(c, batch) : llama_decode(c, batch);
    if (rc != 0) {
        set_error("llama_%s returned %d", encode ? "encode" : "decode", rc);
    }
    return rc;
}

// yzma_decode_batch runs a batch that carries the position, the sequences, and
// the logit flag of each token. yzma_decode is the same call for a batch of one
// sequence whose positions continue from the state of the context.
int yzma_decode_batch(int ctx, const int * tokens, const int * pos, const int * n_seq_id,
                      const int * seq_ids, int n_seq_max, const signed char * logits,
                      int n_tokens) {
    return run_batch(ctx, tokens, pos, n_seq_id, seq_ids, n_seq_max, logits, n_tokens, false);
}

int yzma_encode_batch(int ctx, const int * tokens, const int * pos, const int * n_seq_id,
                      const int * seq_ids, int n_seq_max, const signed char * logits,
                      int n_tokens) {
    return run_batch(ctx, tokens, pos, n_seq_id, seq_ids, n_seq_max, logits, n_tokens, true);
}

// process_batch makes a llama_batch_ext and runs llama_process. pos has n_pos
// positions for each entry, 1 or 4. A token of -1 is an entry with no token.
// span is the pool span id of each entry, 0 is none. span_types[k - 1] is the
// type of span k. order, span, span_types, scope, embd and desc can be null.
// desc has 4 values for each entry:
// the offset and the length in embd of the token embedding, and then of the
// state embedding. A length of 0 is none.
static int process_batch(int ctx, int type, const int * tokens, const int * pos, int n_pos,
                         const int * n_seq_id, const int * seq_ids, int n_seq_max,
                         const signed char * outputs, const int * order, const int * span,
                         const int * span_types, int n_span_types, const int * scope,
                         const float * embd, const int * desc, int n_tokens) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    if (n_tokens <= 0 || n_seq_max <= 0) {
        set_error("a batch needs a minimum of one token and one sequence, got %d and %d",
                  n_tokens, n_seq_max);
        return YZMA_ERR_GENERIC;
    }
    if (n_pos != 1 && n_pos != 4) {
        set_error("an entry has 1 or 4 positions, got %d", n_pos);
        return YZMA_ERR_GENERIC;
    }
    if (n_span_types < 0 || (n_span_types > 0 && span_types == nullptr)) {
        set_error("bad span types, got %d", n_span_types);
        return YZMA_ERR_GENERIC;
    }
    for (int i = 0; order != nullptr && i < n_tokens; i++) {
        if (order[i] != 0) {
            set_error("the decision order is replaced by pool spans, use yzma_process_span");
            return YZMA_ERR_GENERIC;
        }
    }

    llama_batch_ext * batch = llama_batch_ext_init(c);
    if (batch == nullptr) {
        set_error("cannot make an extended batch for context %d", ctx);
        return YZMA_ERR_ALLOC;
    }

    for (int i = 0; i < n_tokens; i++) {
        const int * seqs = seq_ids + (size_t) i * (size_t) n_seq_max;
        const int * d = desc == nullptr ? nullptr : desc + (size_t) i * 4;
        if (n_seq_id[i] < 1 || n_seq_id[i] > n_seq_max) {
            llama_batch_ext_free(batch);
            set_error("entry %d has %d sequences, want 1 to %d", i, n_seq_id[i], n_seq_max);
            return YZMA_ERR_GENERIC;
        }
        if (d != nullptr && (d[0] < 0 || d[1] < 0 || d[2] < 0 || d[3] < 0 ||
                             (embd == nullptr && (d[1] > 0 || d[3] > 0)))) {
            llama_batch_ext_free(batch);
            set_error("entry %d has a bad embedding descriptor", i);
            return YZMA_ERR_GENERIC;
        }

        const int32_t idx = tokens[i] == LLAMA_TOKEN_NULL
            ? llama_batch_ext_add(batch, seqs[0])
            : llama_batch_ext_add_token(batch, seqs[0], tokens[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            set_error("the batch returned %d for entry %d", idx, i);
            return YZMA_ERR_GENERIC;
        }

        llama_pos p[4] = {};
        for (int k = 0; k < n_pos; k++) {
            p[k] = pos[(size_t) i * (size_t) n_pos + k];
        }

        bool ok = true;
        for (int s = 1; s < n_seq_id[i] && ok; s++) {
            ok = llama_batch_ext_add_seq(batch, idx, seqs[s]);
        }
        if (ok && d != nullptr && d[1] > 0) {
            ok = llama_batch_ext_set_embd_token(batch, idx, { embd + d[0], 1, (size_t) d[1] });
        }
        if (ok && d != nullptr && d[3] > 0) {
            ok = llama_batch_ext_set_embd_state(batch, idx, { embd + d[2], 1, (size_t) d[3] });
        }
        ok = ok && llama_batch_ext_set_pos(batch, idx, p);
        ok = ok && llama_batch_ext_set_output_logits(batch, idx, outputs[i] != 0);
        if (ok && span != nullptr && span[i] != 0) {
            ok = llama_batch_ext_set_pool_span(batch, idx, span[i]);
        }
        if (ok && scope != nullptr) {
            ok = llama_batch_ext_set_attn_scope(batch, idx, scope[i]);
        }
        if (!ok) {
            llama_batch_ext_free(batch);
            set_error("the batch rejected entry %d", i);
            return YZMA_ERR_GENERIC;
        }
    }

    for (int k = 0; k < n_span_types; k++) {
        if (!llama_batch_ext_set_pool_span_type(batch, k + 1, (enum llama_pool_span_type) span_types[k])) {
            llama_batch_ext_free(batch);
            set_error("the batch rejected type %d of span %d", span_types[k], k + 1);
            return YZMA_ERR_GENERIC;
        }
    }

    const int rc = llama_process(c, (enum llama_process_type) type, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        set_error("llama_process returned %d", rc);
    }
    return rc;
}

// yzma_process makes a llama_batch_ext out of the same arrays as yzma_decode_batch
// and runs llama_process. order must be 0 or all zero since ABI 16.
int yzma_process(int ctx, int type, const int * tokens, const int * pos, const int * n_seq_id,
                 const int * seq_ids, int n_seq_max, const signed char * outputs, const int * order,
                 int n_tokens) {
    return process_batch(ctx, type, tokens, pos, 1, n_seq_id, seq_ids, n_seq_max, outputs, order,
                         nullptr, nullptr, 0, nullptr, nullptr, nullptr, n_tokens);
}

// yzma_process_embd is yzma_process for entries that can have embeddings, with
// 4 positions for each entry. See process_batch for embd and desc.
int yzma_process_embd(int ctx, int type, const int * tokens, const int * pos, const int * n_seq_id,
                      const int * seq_ids, int n_seq_max, const signed char * outputs, const int * order,
                      const float * embd, const int * desc, int n_tokens) {
    return process_batch(ctx, type, tokens, pos, 4, n_seq_id, seq_ids, n_seq_max, outputs, order,
                         nullptr, nullptr, 0, nullptr, embd, desc, n_tokens);
}

// yzma_process_ext is yzma_process_embd with n_pos positions for each entry and
// the attention scope of each entry. group can be 0.
int yzma_process_ext(int ctx, int type, const int * tokens, const int * pos, int n_pos,
                     const int * n_seq_id, const int * seq_ids, int n_seq_max,
                     const signed char * outputs, const int * order, const int * group,
                     const float * embd, const int * desc, int n_tokens) {
    return process_batch(ctx, type, tokens, pos, n_pos, n_seq_id, seq_ids, n_seq_max, outputs, order,
                         nullptr, nullptr, 0, group, embd, desc, n_tokens);
}

// yzma_process_span is yzma_process_ext with the pool span of each entry and
// the type of each span. See process_batch.
int yzma_process_span(int ctx, int type, const int * tokens, const int * pos, int n_pos,
                      const int * n_seq_id, const int * seq_ids, int n_seq_max,
                      const signed char * outputs, const int * span, const int * span_types,
                      int n_span_types, const int * scope, const float * embd, const int * desc,
                      int n_tokens) {
    return process_batch(ctx, type, tokens, pos, n_pos, n_seq_id, seq_ids, n_seq_max, outputs, nullptr,
                         span, span_types, n_span_types, scope, embd, desc, n_tokens);
}

int yzma_n_spans_max(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_n_spans_max(c);
}

// yzma_get_embeddings_pool_span copies n float values of the result of a span
// of the last batch into out.
int yzma_get_embeddings_pool_span(int ctx, int span, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * embd = llama_get_embeddings_pool_span(c, span);
    if (embd == nullptr) {
        set_error("context %d has no embeddings for span %d", ctx, span);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, embd, (size_t) n * sizeof(float));
    return n;
}

// yzma_get_embeddings_seq copies n float values of the embedding of a sequence
// into out.
int yzma_get_embeddings_seq(int ctx, int seq_id, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * embd = llama_get_embeddings_seq(c, (llama_seq_id) seq_id);
    if (embd == nullptr) {
        set_error("context %d has no embeddings for sequence %d", ctx, seq_id);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, embd, (size_t) n * sizeof(float));
    return n;
}

// yzma_get_embeddings_ith copies n float values of the embedding of one token
// into out. An i of -1 takes the last token that has an embedding.
int yzma_get_embeddings_ith(int ctx, int i, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * embd = llama_get_embeddings_ith(c, i);
    if (embd == nullptr) {
        set_error("context %d has no embedding for token %d", ctx, i);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, embd, (size_t) n * sizeof(float));
    return n;
}

// yzma_get_embeddings copies n float values of the embeddings of the last
// batch into out. The embeddings of the tokens follow each other.
int yzma_get_embeddings(int ctx, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * embd = llama_get_embeddings(c);
    if (embd == nullptr) {
        set_error("context %d has no embeddings", ctx);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, embd, (size_t) n * sizeof(float));
    return n;
}

// yzma_get_logits_ith copies n float values of the logits of one token into
// out. An i of -1 takes the last token that has logits.
int yzma_get_logits_ith(int ctx, int i, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * logits = llama_get_logits_ith(c, i);
    if (logits == nullptr) {
        set_error("context %d has no logits for token %d", ctx, i);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, logits, (size_t) n * sizeof(float));
    return n;
}

// yzma_get_logits copies n float values of the logits of the last batch into
// out. The logits of the tokens follow each other, thus n is the number of
// tokens with logits times the size of the vocabulary.
int yzma_get_logits(int ctx, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * logits = llama_get_logits(c);
    if (logits == nullptr) {
        set_error("context %d has no logits", ctx);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, logits, (size_t) n * sizeof(float));
    return n;
}

//
// sampling
//

static int add_sampler(llama_sampler * smpl, const char * name) {
    if (smpl == nullptr) {
        set_error("cannot make the %s sampler", name);
        return YZMA_ERR_ALLOC;
    }
    return samplers.add(smpl);
}

int yzma_sampler_chain_new(int no_perf) {
    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    params.no_perf = no_perf != 0;
    return add_sampler(llama_sampler_chain_init(params), "chain");
}

// yzma_sampler_chain_add gives the sampler to the chain. The chain then owns
// the sampler, so the handle of the sampler becomes invalid.
int yzma_sampler_chain_add(int chain, int smpl) {
    llama_sampler * c = samplers.get(chain);
    llama_sampler * s = samplers.get(smpl);
    if (c == nullptr || s == nullptr) {
        set_error("invalid sampler handle: chain %d, sampler %d", chain, smpl);
        return YZMA_ERR_HANDLE;
    }
    if (samplers.is_borrowed(smpl)) {
        set_error("sampler %d is in a chain already", smpl);
        return YZMA_ERR_HANDLE;
    }
    llama_sampler_chain_add(c, s);

    // The chain now owns the sampler and frees it, so the handle goes away and
    // the shim does not free the sampler again.
    samplers.take(smpl);

    return YZMA_OK;
}

int yzma_sampler_greedy(void) {
    return add_sampler(llama_sampler_init_greedy(), "greedy");
}

int yzma_sampler_dist(unsigned int seed) {
    return add_sampler(llama_sampler_init_dist((uint32_t) seed), "dist");
}

int yzma_sampler_temp(float t) {
    return add_sampler(llama_sampler_init_temp(t), "temp");
}

int yzma_sampler_top_k(int k) {
    return add_sampler(llama_sampler_init_top_k(k), "top-k");
}

int yzma_sampler_top_p(float p, int min_keep) {
    return add_sampler(llama_sampler_init_top_p(p, (size_t) min_keep), "top-p");
}

int yzma_sampler_min_p(float p, int min_keep) {
    return add_sampler(llama_sampler_init_min_p(p, (size_t) min_keep), "min-p");
}

int yzma_sampler_penalties(int n_vocab, int last_n, float repeat, float freq, float present) {
    return add_sampler(llama_sampler_init_penalties(n_vocab, last_n, repeat, freq, present), "penalties");
}

int yzma_sampler_typical(float p, int min_keep) {
    return add_sampler(llama_sampler_init_typical(p, (size_t) min_keep), "typical");
}

int yzma_sampler_xtc(float p, float t, int min_keep, unsigned int seed) {
    return add_sampler(llama_sampler_init_xtc(p, t, (size_t) min_keep, (uint32_t) seed), "xtc");
}

int yzma_sampler_top_n_sigma(float n) {
    return add_sampler(llama_sampler_init_top_n_sigma(n), "top-n-sigma");
}

int yzma_sampler_temp_ext(float t, float delta, float exponent) {
    return add_sampler(llama_sampler_init_temp_ext(t, delta, exponent), "temp-ext");
}

int yzma_sampler_mirostat(int n_vocab, unsigned int seed, float tau, float eta, int m) {
    return add_sampler(llama_sampler_init_mirostat(n_vocab, (uint32_t) seed, tau, eta, m), "mirostat");
}

int yzma_sampler_mirostat_v2(unsigned int seed, float tau, float eta) {
    return add_sampler(llama_sampler_init_mirostat_v2((uint32_t) seed, tau, eta), "mirostat-v2");
}

int yzma_sampler_adaptive_p(float target, float decay, unsigned int seed) {
    return add_sampler(llama_sampler_init_adaptive_p(target, decay, (uint32_t) seed), "adaptive-p");
}

int yzma_sampler_infill(int vocab) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_HANDLE;
    }
    return add_sampler(llama_sampler_init_infill(v), "infill");
}

// yzma_sampler_grammar makes a sampler that permits only the text that a GBNF
// grammar describes.
int yzma_sampler_grammar(int vocab, const char * grammar, const char * root) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_HANDLE;
    }
    return add_sampler(llama_sampler_init_grammar(v, grammar, root), "grammar");
}

// yzma_sampler_grammar_lazy makes a grammar sampler that starts only after a
// pattern or a token of the trigger appears.
//
// patterns holds n_patterns strings with a NUL byte after each one. See
// split_strings.
int yzma_sampler_grammar_lazy(int vocab, const char * grammar, const char * root,
                              const char * patterns, int n_patterns,
                              const int * trigger_tokens, int n_trigger_tokens) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_HANDLE;
    }

    std::vector<const char *> pats = split_strings(patterns, n_patterns);
    if (n_trigger_tokens < 0) {
        n_trigger_tokens = 0;
    }

    return add_sampler(llama_sampler_init_grammar_lazy_patterns(
                           v, grammar, root,
                           pats.empty() ? nullptr : pats.data(), pats.size(),
                           n_trigger_tokens == 0 ? nullptr : (const llama_token *) trigger_tokens,
                           (size_t) n_trigger_tokens),
                       "lazy grammar");
}

// yzma_sampler_dry makes a DRY sampler. breakers holds n_breakers strings with
// a NUL byte after each one. See split_strings.
int yzma_sampler_dry(int vocab, float multiplier, float base, int allowed_length,
                     int penalty_last, const char * breakers, int n_breakers) {
    const llama_vocab * v = vocabs.get(vocab);
    if (v == nullptr) {
        set_error("invalid vocab handle %d", vocab);
        return YZMA_ERR_HANDLE;
    }

    std::vector<const char *> seq = split_strings(breakers, n_breakers);

    return add_sampler(llama_sampler_init_dry(v, multiplier, base, allowed_length, penalty_last,
                                              seq.empty() ? nullptr : seq.data(), seq.size()),
                       "dry");
}

// yzma_sampler_logit_bias makes a sampler that moves the logit of a token.
//
// llama_sampler_init_logit_bias takes an array of llama_logit_bias, which is a
// struct. Thus the tokens and the biases arrive as two arrays and this builds
// the array of structs.
int yzma_sampler_logit_bias(int n_vocab, const int * tokens, const float * biases, int n) {
    if (n < 0) {
        n = 0;
    }

    std::vector<llama_logit_bias> items((size_t) n);
    for (int i = 0; i < n; i++) {
        items[i].token = (llama_token) tokens[i];
        items[i].bias  = biases[i];
    }

    return add_sampler(llama_sampler_init_logit_bias(n_vocab, n, items.empty() ? nullptr : items.data()),
                       "logit-bias");
}

// yzma_sampler_name copies the name of a sampler into buf.
int yzma_sampler_name(int smpl, char * buf, int cap) {
    llama_sampler * s = samplers.get(smpl);
    if (s == nullptr) {
        set_error("invalid sampler handle %d", smpl);
        return YZMA_ERR_HANDLE;
    }
    return copy_text(llama_sampler_name(s), buf, cap);
}

// yzma_sampler_get_seed gives the seed of a sampler. The value of
// LLAMA_DEFAULT_SEED is 0xFFFFFFFF, thus the Go side reads the result as a
// uint32.
int yzma_sampler_get_seed(int smpl) {
    llama_sampler * s = samplers.get(smpl);
    if (s == nullptr) {
        set_error("invalid sampler handle %d", smpl);
        return YZMA_ERR_HANDLE;
    }
    return (int) llama_sampler_get_seed(s);
}

// yzma_sampler_clone makes a copy of a sampler. The caller owns the copy.
int yzma_sampler_clone(int smpl) {
    llama_sampler * s = samplers.get(smpl);
    if (s == nullptr) {
        set_error("invalid sampler handle %d", smpl);
        return YZMA_ERR_HANDLE;
    }
    return add_sampler(llama_sampler_clone(s), "clone");
}

int yzma_sampler_chain_n(int chain) {
    llama_sampler * c = samplers.get(chain);
    if (c == nullptr) {
        set_error("invalid sampler handle %d", chain);
        return YZMA_ERR_HANDLE;
    }
    return llama_sampler_chain_n(c);
}

// yzma_sampler_chain_get gives a handle to the sampler at position i of a
// chain. The chain keeps the sampler, thus the handle is borrowed and
// yzma_sampler_free of it frees nothing.
int yzma_sampler_chain_get(int chain, int i) {
    llama_sampler * c = samplers.get(chain);
    if (c == nullptr) {
        set_error("invalid sampler handle %d", chain);
        return YZMA_ERR_HANDLE;
    }

    llama_sampler * s = llama_sampler_chain_get(c, i);
    if (s == nullptr) {
        set_error("chain %d has no sampler at %d", chain, i);
        return YZMA_ERR_HANDLE;
    }
    return samplers.add_borrowed(s);
}

// yzma_sampler_chain_remove takes the sampler at position i out of a chain. The
// caller then owns the sampler.
int yzma_sampler_chain_remove(int chain, int i) {
    llama_sampler * c = samplers.get(chain);
    if (c == nullptr) {
        set_error("invalid sampler handle %d", chain);
        return YZMA_ERR_HANDLE;
    }

    llama_sampler * s = llama_sampler_chain_remove(c, i);
    if (s == nullptr) {
        set_error("chain %d has no sampler at %d", chain, i);
        return YZMA_ERR_HANDLE;
    }
    return samplers.add(s);
}

int yzma_sampler_sample(int smpl, int ctx, int idx) {
    llama_sampler * s = samplers.get(smpl);
    llama_context * c = contexts.get(ctx);
    if (s == nullptr || c == nullptr) {
        set_error("invalid handle: sampler %d, context %d", smpl, ctx);
        return YZMA_ERR_HANDLE;
    }
    return llama_sampler_sample(s, c, idx);
}

// yzma_sampler_apply runs a sampler on n candidates and gives the new number of
// candidates. The sampler changes ids, logits and p in place. state holds the
// selected index and the sorted flag, in and out.
int yzma_sampler_apply(int smpl, int * ids, float * logits, float * p, int * state, int n) {
    llama_sampler * s = samplers.get(smpl);
    if (s == nullptr) {
        set_error("invalid sampler handle %d", smpl);
        return YZMA_ERR_HANDLE;
    }
    if (n < 0) {
        set_error("a negative number of candidates %d", n);
        return YZMA_ERR_GENERIC;
    }

    std::vector<llama_token_data> data((size_t) n);
    for (int i = 0; i < n; i++) {
        data[i] = { ids[i], logits[i], p[i] };
    }
    llama_token_data_array cur = { data.data(), (size_t) n, state[0], state[1] != 0 };
    llama_sampler_apply(s, &cur);

    if (cur.size > (size_t) n) {
        set_error("the sampler gave %zu candidates from %d", cur.size, n);
        return YZMA_ERR_GENERIC;
    }
    for (size_t i = 0; i < cur.size; i++) {
        ids[i] = cur.data[i].id;
        logits[i] = cur.data[i].logit;
        p[i] = cur.data[i].p;
    }
    state[0] = (int) cur.selected;
    state[1] = cur.sorted ? 1 : 0;
    return (int) cur.size;
}

int yzma_sampler_accept(int smpl, int token) {
    llama_sampler * s = samplers.get(smpl);
    if (s == nullptr) {
        set_error("invalid sampler handle %d", smpl);
        return YZMA_ERR_HANDLE;
    }
    llama_sampler_accept(s, (llama_token) token);
    return YZMA_OK;
}

int yzma_sampler_reset(int smpl) {
    llama_sampler * s = samplers.get(smpl);
    if (s == nullptr) {
        set_error("invalid sampler handle %d", smpl);
        return YZMA_ERR_HANDLE;
    }
    llama_sampler_reset(s);
    return YZMA_OK;
}

// yzma_sampler_free frees a sampler. A borrowed handle, which
// yzma_sampler_chain_get gives, goes away and the sampler stays, because the
// chain owns it.
void yzma_sampler_free(int smpl) {
    const bool owned = !samplers.is_borrowed(smpl);
    llama_sampler * s = samplers.take(smpl);
    if (s != nullptr && owned) {
        llama_sampler_free(s);
    }
}

//
// backend sampling
//
// llama.cpp can put the sampler in the compute graph, thus the backend gives
// the token and the values that made it. This is experimental in llama.cpp.
//

// yzma_set_sampler attaches a sampler to a sequence of a context. It gives 1
// when the backend takes the sampler and 0 when it does not.
int yzma_set_sampler(int ctx, int seq_id, int smpl) {
    llama_context * c = contexts.get(ctx);
    llama_sampler * s = samplers.get(smpl);
    if (c == nullptr || s == nullptr) {
        set_error("invalid handle: context %d, sampler %d", ctx, smpl);
        return YZMA_ERR_HANDLE;
    }
    return llama_set_sampler(c, (llama_seq_id) seq_id, s) ? 1 : 0;
}

// yzma_get_sampled_token_ith gives the token that the backend sampled for the
// output at i. A token can be -1, thus a bad handle gives
// YZMA_ERR_BAD_HANDLE.
int yzma_get_sampled_token_ith(int ctx, int i) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_BAD_HANDLE;
    }
    return llama_get_sampled_token_ith(c, i);
}

// sampled_count gives the number of values of one of the three arrays that
// the backend sampler makes.
static int sampled_count(int ctx, int i, uint32_t (*count)(llama_context *, int32_t)) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    return (int) count(c, i);
}

int yzma_get_sampled_probs_count_ith(int ctx, int i) {
    return sampled_count(ctx, i, llama_get_sampled_probs_count_ith);
}

int yzma_get_sampled_logits_count_ith(int ctx, int i) {
    return sampled_count(ctx, i, llama_get_sampled_logits_count_ith);
}

int yzma_get_sampled_candidates_count_ith(int ctx, int i) {
    return sampled_count(ctx, i, llama_get_sampled_candidates_count_ith);
}

// yzma_get_sampled_probs_ith copies n probabilities of the output at i into
// out. The count call gives n.
int yzma_get_sampled_probs_ith(int ctx, int i, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * probs = llama_get_sampled_probs_ith(c, i);
    if (probs == nullptr) {
        set_error("context %d has no sampled probabilities for output %d", ctx, i);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, probs, (size_t) n * sizeof(float));
    return n;
}

// yzma_get_sampled_logits_ith copies n logits of the output at i into out.
int yzma_get_sampled_logits_ith(int ctx, int i, float * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const float * logits = llama_get_sampled_logits_ith(c, i);
    if (logits == nullptr) {
        set_error("context %d has no sampled logits for output %d", ctx, i);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, logits, (size_t) n * sizeof(float));
    return n;
}

// yzma_get_sampled_candidates_ith copies n token identifiers of the output at
// i into out.
int yzma_get_sampled_candidates_ith(int ctx, int i, int * out, int n) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const llama_token * tokens = llama_get_sampled_candidates_ith(c, i);
    if (tokens == nullptr) {
        set_error("context %d has no sampled candidates for output %d", ctx, i);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, tokens, (size_t) n * sizeof(int));
    return n;
}

//
// abort
//
// llama.cpp has no way to take a JavaScript function as the abort callback, so
// the callback of the shim reads abort_flag. The CPU backend reads it after
// each node of the graph. The WebGPU backend does not read it.
//

// yzma_set_abort_callback connects the flag to a context when on is not 0, and
// disconnects it when on is 0.
int yzma_set_abort_callback(int ctx, int on) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_set_abort_callback(c, on != 0 ? abort_check : nullptr, nullptr);
    return YZMA_OK;
}

// yzma_abort_flag gives the address of the flag. A page with the build that
// has threads can write 1 there with Atomics.store to stop a decode.
int yzma_abort_flag(void) {
    return (int) (intptr_t) &abort_flag;
}

void yzma_abort_set(int value) {
    __atomic_store_n(&abort_flag, value != 0 ? 1 : 0, __ATOMIC_RELAXED);
}

int yzma_abort_get(void) {
    return __atomic_load_n(&abort_flag, __ATOMIC_RELAXED);
}

//
// multimodal
//
// These calls follow the mtmd library of llama.cpp. A program makes a bitmap
// from the pixels of an image, puts the text and the bitmaps into a list of
// chunks, and runs the chunks through the model. After that the generation loop
// is the same as it is for text alone.
//
// The pixels must be RGB, three bytes for each one, with no padding between the
// rows. A browser gets them from a canvas. yzma_mtmd_helper_bitmap_init_from_buf
// decodes the bytes of a file instead, with the decoders that mtmd links.
//

// yzma_mtmd_init_from_file loads the projector of a multimodal model.
int yzma_mtmd_init_from_file(const char * mmproj_path, int model, int n_threads, int use_gpu,
                            int image_min_tokens, int image_max_tokens) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }

    mtmd_context_params params = mtmd_context_params_default();
    params.print_timings = false;
    params.use_gpu       = use_gpu != 0;

    // The default of mtmd is four threads whatever the machine has, and putting
    // an image through a projector is the slowest part of an answer, so a caller
    // that knows the number of cores should say so.
    if (n_threads > 0) {
        params.n_threads = n_threads;
    }

    // A model with a resolution that changes makes more tokens for a larger
    // image. Fewer tokens is less work.
    if (image_min_tokens > 0) {
        params.image_min_tokens = image_min_tokens;
    }
    if (image_max_tokens > 0) {
        params.image_max_tokens = image_max_tokens;
    }

    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, m, params);
    if (mctx == nullptr) {
        set_error("cannot load the projector from %s", mmproj_path);
        return YZMA_ERR_LOAD;
    }
    return mtmd_contexts.add(mctx);
}

void yzma_mtmd_free(int mctx) {
    mtmd_context * c = mtmd_contexts.take(mctx);
    if (c != nullptr) {
        mtmd_free(c);
    }
}

int yzma_mtmd_support_vision(int mctx) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    return mtmd_support_vision(c) ? 1 : 0;
}

int yzma_mtmd_support_audio(int mctx) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    return mtmd_support_audio(c) ? 1 : 0;
}

// yzma_mtmd_get_marker copies the marker that stands for a piece of media in
// the text of a prompt.
int yzma_mtmd_get_marker(int mctx, char * buf, int cap) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }

    const char * marker = mtmd_get_marker(c);
    if (marker == nullptr) {
        return 0;
    }

    const int n = (int) strlen(marker);
    if (cap < n + 1) {
        return YZMA_ERR_TOO_SMALL;
    }
    memcpy(buf, marker, (size_t) n + 1);
    return n;
}

// yzma_mtmd_bitmap_init makes a bitmap from RGB pixels, three bytes for each
// one.
int yzma_mtmd_bitmap_init(int nx, int ny, const unsigned char * data) {
    if (nx <= 0 || ny <= 0 || data == nullptr) {
        set_error("a bitmap needs a size and data: %d by %d", nx, ny);
        return YZMA_ERR_GENERIC;
    }

    mtmd_bitmap * bitmap = mtmd_bitmap_init((uint32_t) nx, (uint32_t) ny, data);
    if (bitmap == nullptr) {
        set_error("cannot make a bitmap of %d by %d", nx, ny);
        return YZMA_ERR_ALLOC;
    }
    return bitmaps.add(bitmap);
}

void yzma_mtmd_bitmap_free(int bitmap) {
    mtmd_bitmap * b = bitmaps.take(bitmap);
    if (b != nullptr) {
        mtmd_bitmap_free(b);
    }
}

// yzma_mtmd_helper_bitmap_init_from_buf makes a bitmap from the bytes of an
// image or audio file, such as a JPEG or a WAV. A placeholder bitmap has the
// size of the image and no pixels, which is enough to count tokens. Video is
// not supported.
int yzma_mtmd_helper_bitmap_init_from_buf(int mctx, const unsigned char * buf, int len, int placeholder) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    if (buf == nullptr || len <= 0) {
        set_error("no media data");
        return YZMA_ERR_GENERIC;
    }

    mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(c, buf, (size_t) len, placeholder != 0,
                                                                    mtmd_helper_init_opt_default());
    if (w.video_ctx != nullptr) {
        mtmd_helper_video_free(w.video_ctx);
        if (w.bitmap != nullptr) {
            mtmd_bitmap_free(w.bitmap);
        }
        set_error("video is not supported");
        return YZMA_ERR_GENERIC;
    }
    if (w.bitmap == nullptr) {
        set_error("cannot decode %d bytes of media", len);
        return YZMA_ERR_LOAD;
    }
    return bitmaps.add(w.bitmap);
}

// yzma_mtmd_bitmap_set_mergeable lets some models merge the bitmap with the
// next mergeable bitmap.
int yzma_mtmd_bitmap_set_mergeable(int bitmap, int mergeable) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }
    mtmd_bitmap_set_mergeable(b, mergeable != 0);
    return YZMA_OK;
}

int yzma_mtmd_input_chunks_init(void) {
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (chunks == nullptr) {
        set_error("cannot make a list of chunks");
        return YZMA_ERR_ALLOC;
    }
    return chunk_lists.add(chunks);
}

void yzma_mtmd_input_chunks_free(int chunks) {
    mtmd_input_chunks * c = chunk_lists.take(chunks);
    if (c != nullptr) {
        for (int chunk : chunks_one.drop_owned_by(chunks)) {
            drop_chunk_children(chunk);
        }
        mtmd_input_chunks_free(c);
    }
}

int yzma_mtmd_input_chunks_size(int chunks) {
    mtmd_input_chunks * c = chunk_lists.get(chunks);
    if (c == nullptr) {
        set_error("invalid chunks handle %d", chunks);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_input_chunks_size(c);
}

// yzma_mtmd_tokenize puts the text and the bitmaps into the list of chunks. The
// text must hold one marker for each bitmap. bitmap_handles points to n_bitmaps
// handles that came from yzma_mtmd_bitmap_init.
int yzma_mtmd_tokenize(int mctx, int chunks, const char * text, int text_len,
                       int add_special, int parse_special,
                       const int * bitmap_handles, int n_bitmaps) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    mtmd_input_chunks * out = chunk_lists.get(chunks);
    if (c == nullptr || out == nullptr) {
        set_error("invalid handle: mtmd %d, chunks %d", mctx, chunks);
        return YZMA_ERR_HANDLE;
    }

    std::vector<const mtmd_bitmap *> media;
    media.reserve((size_t) (n_bitmaps > 0 ? n_bitmaps : 0));
    for (int i = 0; i < n_bitmaps; i++) {
        mtmd_bitmap * b = bitmaps.get(bitmap_handles[i]);
        if (b == nullptr) {
            set_error("invalid bitmap handle %d", bitmap_handles[i]);
            return YZMA_ERR_HANDLE;
        }
        media.push_back(b);
    }

    mtmd_input_text input = {};
    input.text          = text;
    input.text_len      = (size_t) text_len;
    input.add_special   = add_special != 0;
    input.parse_special = parse_special != 0;

    const int rc = mtmd_tokenize(c, out, &input, media.data(), media.size());
    if (rc != 0) {
        set_error("mtmd_tokenize returned %d", rc);
    }
    return rc;
}

// yzma_mtmd_helper_eval_chunks runs every chunk through the model: the text
// with llama_decode, and the media through the projector first. It returns the
// position after the last chunk.
int yzma_mtmd_helper_eval_chunks(int mctx, int ctx, int chunks, int n_past, int seq_id,
                                 int n_batch, int logits_last) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    llama_context * lctx = contexts.get(ctx);
    mtmd_input_chunks * list = chunk_lists.get(chunks);
    if (c == nullptr || lctx == nullptr || list == nullptr) {
        set_error("invalid handle: mtmd %d, context %d, chunks %d", mctx, ctx, chunks);
        return YZMA_ERR_HANDLE;
    }

    llama_pos new_n_past = 0;
    const int rc = mtmd_helper_eval_chunks(c, lctx, list, (llama_pos) n_past,
                                           (llama_seq_id) seq_id, n_batch,
                                           logits_last != 0, &new_n_past);
    if (rc != 0) {
        set_error("mtmd_helper_eval_chunks returned %d", rc);
        return YZMA_ERR_GENERIC;
    }
    return (int) new_n_past;
}

// yzma_mtmd_default_marker copies the marker that mtmd uses when a projector
// does not set its own.
// yzma_mtmd_helper_get_n_tokens gives the number of tokens of a chunk list.
int yzma_mtmd_helper_get_n_tokens(int chunks) {
    mtmd_input_chunks * list = chunk_lists.get(chunks);
    if (list == nullptr) {
        set_error("invalid chunks handle %d", chunks);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_helper_get_n_tokens(list);
}

// yzma_mtmd_helper_get_n_pos gives the number of positions of a chunk list,
// which differs from the number of tokens with M-RoPE.
int yzma_mtmd_helper_get_n_pos(int chunks) {
    mtmd_input_chunks * list = chunk_lists.get(chunks);
    if (list == nullptr) {
        set_error("invalid chunks handle %d", chunks);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_helper_get_n_pos(list);
}

int yzma_mtmd_default_marker(char * buf, int cap) {
    return copy_text(mtmd_default_marker(), buf, cap);
}

int yzma_mtmd_decode_use_mrope(int mctx) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    return mtmd_decode_use_mrope(c) ? 1 : 0;
}

// yzma_mtmd_decode_use_non_causal takes a chunk handle of 0 for an image chunk.
int yzma_mtmd_decode_use_non_causal(int mctx, int chunk) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    const mtmd_input_chunk * ch = nullptr;
    if (chunk != 0) {
        ch = chunks_one.get(chunk);
        if (ch == nullptr) {
            set_error("invalid chunk handle %d", chunk);
            return YZMA_ERR_HANDLE;
        }
    }
    return mtmd_decode_use_non_causal(c, ch) ? 1 : 0;
}

int yzma_mtmd_get_audio_sample_rate(int mctx) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    return mtmd_get_audio_sample_rate(c);
}

//
// bitmaps
//

// yzma_mtmd_bitmap_init_from_audio makes a bitmap from PCM F32 samples at the
// sample rate of yzma_mtmd_get_audio_sample_rate.
int yzma_mtmd_bitmap_init_from_audio(int n_samples, const float * data) {
    if (n_samples <= 0 || data == nullptr) {
        set_error("an audio bitmap needs samples, got %d", n_samples);
        return YZMA_ERR_GENERIC;
    }

    mtmd_bitmap * bitmap = mtmd_bitmap_init_from_audio((size_t) n_samples, data);
    if (bitmap == nullptr) {
        set_error("cannot make an audio bitmap of %d samples", n_samples);
        return YZMA_ERR_ALLOC;
    }
    return bitmaps.add(bitmap);
}

int yzma_mtmd_bitmap_get_nx(int bitmap) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_bitmap_get_nx(b);
}

int yzma_mtmd_bitmap_get_ny(int bitmap) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_bitmap_get_ny(b);
}

int yzma_mtmd_bitmap_get_n_bytes(int bitmap) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_bitmap_get_n_bytes(b);
}

// yzma_mtmd_bitmap_get_data copies the bytes of a bitmap into out and gives the
// number of bytes.
int yzma_mtmd_bitmap_get_data(int bitmap, unsigned char * out, int cap) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }

    const unsigned char * data = mtmd_bitmap_get_data(b);
    const int n = (int) mtmd_bitmap_get_n_bytes(b);
    if (data == nullptr || n == 0) {
        return 0;
    }
    if (cap < n) {
        return YZMA_ERR_TOO_SMALL;
    }
    memcpy(out, data, (size_t) n);
    return n;
}

int yzma_mtmd_bitmap_is_audio(int bitmap) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }
    return mtmd_bitmap_is_audio(b) ? 1 : 0;
}

int yzma_mtmd_bitmap_get_id(int bitmap, char * buf, int cap) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }
    return copy_text(mtmd_bitmap_get_id(b), buf, cap);
}

int yzma_mtmd_bitmap_set_id(int bitmap, const char * id) {
    mtmd_bitmap * b = bitmaps.get(bitmap);
    if (b == nullptr) {
        set_error("invalid bitmap handle %d", bitmap);
        return YZMA_ERR_HANDLE;
    }
    mtmd_bitmap_set_id(b, id);
    return YZMA_OK;
}

//
// chunks
//
// yzma_mtmd_input_chunks_get gives a borrowed handle, and the list owns the
// chunk. Freeing the list makes the handle invalid. yzma_mtmd_input_chunk_copy
// gives a chunk that the caller owns and frees.
//

int yzma_mtmd_input_chunks_get(int chunks, int idx) {
    mtmd_input_chunks * list = chunk_lists.get(chunks);
    if (list == nullptr) {
        set_error("invalid chunks handle %d", chunks);
        return YZMA_ERR_HANDLE;
    }
    if (idx < 0 || (size_t) idx >= mtmd_input_chunks_size(list)) {
        set_error("chunk index %d is out of range", idx);
        return YZMA_ERR_GENERIC;
    }
    const mtmd_input_chunk * chunk = mtmd_input_chunks_get(list, (size_t) idx);
    return chunks_one.add_borrowed((mtmd_input_chunk *) chunk, chunks);
}

int yzma_mtmd_input_chunk_copy(int chunk) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_HANDLE;
    }
    mtmd_input_chunk * copy = mtmd_input_chunk_copy(c);
    if (copy == nullptr) {
        set_error("cannot copy chunk %d", chunk);
        return YZMA_ERR_ALLOC;
    }
    return chunks_one.add(copy);
}

// yzma_mtmd_input_chunk_get_placeholder gives a copy of a chunk without the
// image or audio data, which the caller owns and frees.
int yzma_mtmd_input_chunk_get_placeholder(int chunk) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_HANDLE;
    }
    mtmd_input_chunk * copy = mtmd_input_chunk_get_placeholder(c);
    if (copy == nullptr) {
        set_error("cannot make a placeholder of chunk %d", chunk);
        return YZMA_ERR_ALLOC;
    }
    return chunks_one.add(copy);
}

// yzma_mtmd_input_chunk_free frees a copy, and only drops the handle of a chunk
// that a list owns.
void yzma_mtmd_input_chunk_free(int chunk) {
    const bool borrowed = chunks_one.is_borrowed(chunk);
    mtmd_input_chunk * c = chunks_one.take(chunk);
    if (c == nullptr) {
        return;
    }
    drop_chunk_children(chunk);
    if (!borrowed) {
        mtmd_input_chunk_free(c);
    }
}

int yzma_mtmd_input_chunk_get_type(int chunk) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_input_chunk_get_type(c);
}

int yzma_mtmd_input_chunk_get_n_tokens(int chunk) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_input_chunk_get_n_tokens(c);
}

int yzma_mtmd_input_chunk_get_n_pos(int chunk) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_HANDLE;
    }
    return (int) mtmd_input_chunk_get_n_pos(c);
}

int yzma_mtmd_input_chunk_get_id(int chunk, char * buf, int cap) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_HANDLE;
    }
    return copy_text(mtmd_input_chunk_get_id(c), buf, cap);
}

// yzma_mtmd_input_chunk_get_tokens_text copies the tokens of a text chunk into
// out. A chunk that is not text gives 0. A small out gives the negative of the
// number of tokens.
int yzma_mtmd_input_chunk_get_tokens_text(int chunk, int * out, int cap) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_BAD_HANDLE;
    }

    size_t n = 0;
    const llama_token * tokens = mtmd_input_chunk_get_tokens_text(c, &n);
    if (tokens == nullptr || n == 0) {
        return 0;
    }
    if ((size_t) cap < n) {
        return -(int) n;
    }
    memcpy(out, tokens, n * sizeof(llama_token));
    return (int) n;
}

// yzma_mtmd_input_chunk_get_tokens_image gives a borrowed handle to the image
// tokens of a chunk, or 0 for a chunk that has none. Freeing the chunk makes the
// handle invalid.
int yzma_mtmd_input_chunk_get_tokens_image(int chunk) {
    mtmd_input_chunk * c = chunks_one.get(chunk);
    if (c == nullptr) {
        set_error("invalid chunk handle %d", chunk);
        return YZMA_ERR_HANDLE;
    }
    const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(c);
    if (it == nullptr) {
        return 0;
    }
    return image_tokens.add_borrowed(it, chunk);
}

//
// image tokens
//

static const mtmd_image_tokens * image_tokens_of(int handle) {
    const mtmd_image_tokens * it = image_tokens.get(handle);
    if (it == nullptr) {
        set_error("invalid image tokens handle %d", handle);
    }
    return it;
}

int yzma_mtmd_image_tokens_get_n_tokens(int handle) {
    const mtmd_image_tokens * it = image_tokens_of(handle);
    return it == nullptr ? YZMA_ERR_HANDLE : (int) mtmd_image_tokens_get_n_tokens(it);
}

// llama.cpp marks these deprecated, but they stay in yzma until llama.cpp
// removes them.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

int yzma_mtmd_image_tokens_get_nx(int handle) {
    const mtmd_image_tokens * it = image_tokens_of(handle);
    return it == nullptr ? YZMA_ERR_HANDLE : (int) mtmd_image_tokens_get_nx(it);
}

int yzma_mtmd_image_tokens_get_ny(int handle) {
    const mtmd_image_tokens * it = image_tokens_of(handle);
    return it == nullptr ? YZMA_ERR_HANDLE : (int) mtmd_image_tokens_get_ny(it);
}

#pragma GCC diagnostic pop

int yzma_mtmd_image_tokens_get_n_pos(int handle) {
    const mtmd_image_tokens * it = image_tokens_of(handle);
    return it == nullptr ? YZMA_ERR_HANDLE : (int) mtmd_image_tokens_get_n_pos(it);
}

int yzma_mtmd_image_tokens_get_id(int handle, char * buf, int cap) {
    const mtmd_image_tokens * it = image_tokens_of(handle);
    return it == nullptr ? YZMA_ERR_HANDLE : copy_text(mtmd_image_tokens_get_id(it), buf, cap);
}

// yzma_mtmd_image_tokens_get_decoder_pos writes t, x, y, and z into out and
// returns 4.
int yzma_mtmd_image_tokens_get_decoder_pos(int handle, int pos_0, int i, int * out) {
    const mtmd_image_tokens * it = image_tokens_of(handle);
    if (it == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, (llama_pos) pos_0, (size_t) i);
    out[0] = (int) p.t;
    out[1] = (int) p.x;
    out[2] = (int) p.y;
    out[3] = (int) p.z;
    return 4;
}

//
// encode
//
// The output of an encode is n_embd_inp floats for each token of the chunk.
// The caller gives that count as n, the same as the GetOutputEmbd of yzma.
//

int yzma_mtmd_encode_chunk(int mctx, int chunk) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    mtmd_input_chunk * ch = chunks_one.get(chunk);
    if (c == nullptr || ch == nullptr) {
        set_error("invalid handle: mtmd %d, chunk %d", mctx, chunk);
        return YZMA_ERR_HANDLE;
    }
    const int rc = mtmd_encode_chunk(c, ch);
    if (rc != 0) {
        set_error("mtmd_encode_chunk returned %d", rc);
        return YZMA_ERR_GENERIC;
    }
    return YZMA_OK;
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

int yzma_mtmd_encode(int mctx, int handle) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    const mtmd_image_tokens * it = image_tokens.get(handle);
    if (c == nullptr || it == nullptr) {
        set_error("invalid handle: mtmd %d, image tokens %d", mctx, handle);
        return YZMA_ERR_HANDLE;
    }
    const int rc = mtmd_encode(c, it);
    if (rc != 0) {
        set_error("mtmd_encode returned %d", rc);
        return YZMA_ERR_GENERIC;
    }
    return YZMA_OK;
}

#pragma GCC diagnostic pop

int yzma_mtmd_get_output_embd(int mctx, float * out, int n) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    const float * embd = mtmd_get_output_embd(c);
    if (embd == nullptr) {
        set_error("mtmd context %d has no output embeddings", mctx);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, embd, (size_t) n * sizeof(float));
    return n;
}

//
// batches of media chunks
//
// A batch keeps a pointer to each chunk that it gets, so a chunk must stay
// valid until the batch is encoded.
//

int yzma_mtmd_batch_init(int mctx) {
    mtmd_context * c = mtmd_contexts.get(mctx);
    if (c == nullptr) {
        set_error("invalid mtmd handle %d", mctx);
        return YZMA_ERR_HANDLE;
    }
    mtmd_batch * b = mtmd_batch_init(c);
    if (b == nullptr) {
        set_error("cannot make an mtmd batch");
        return YZMA_ERR_ALLOC;
    }
    return mtmd_batches.add(b);
}

void yzma_mtmd_batch_free(int batch) {
    mtmd_batch * b = mtmd_batches.take(batch);
    if (b != nullptr) {
        mtmd_batch_free(b);
    }
}

// yzma_mtmd_batch_add_chunk gives the result of mtmd_batch_add_chunk, which is
// 0 for success, 1 for an error, and 2 for a full batch.
int yzma_mtmd_batch_add_chunk(int batch, int chunk) {
    mtmd_batch * b = mtmd_batches.get(batch);
    mtmd_input_chunk * ch = chunks_one.get(chunk);
    if (b == nullptr || ch == nullptr) {
        set_error("invalid handle: batch %d, chunk %d", batch, chunk);
        return YZMA_ERR_HANDLE;
    }
    return mtmd_batch_add_chunk(b, ch);
}

int yzma_mtmd_batch_encode(int batch) {
    mtmd_batch * b = mtmd_batches.get(batch);
    if (b == nullptr) {
        set_error("invalid batch handle %d", batch);
        return YZMA_ERR_HANDLE;
    }
    const int rc = mtmd_batch_encode(b);
    if (rc != 0) {
        set_error("mtmd_batch_encode returned %d", rc);
        return YZMA_ERR_GENERIC;
    }
    return YZMA_OK;
}

int yzma_mtmd_batch_get_output_embd(int batch, int chunk, float * out, int n) {
    mtmd_batch * b = mtmd_batches.get(batch);
    mtmd_input_chunk * ch = chunks_one.get(chunk);
    if (b == nullptr || ch == nullptr) {
        set_error("invalid handle: batch %d, chunk %d", batch, chunk);
        return YZMA_ERR_HANDLE;
    }
    const float * embd = mtmd_batch_get_output_embd(b, ch);
    if (embd == nullptr) {
        set_error("batch %d has no output embeddings for chunk %d", batch, chunk);
        return YZMA_ERR_GENERIC;
    }
    memcpy(out, embd, (size_t) n * sizeof(float));
    return n;
}

//
// metadata
//

// copy_string copies s into buf and returns the number of bytes copied. A null
// s gives 0.
static int copy_string(const char * s, char * buf, int cap) {
    if (s == nullptr) {
        return 0;
    }
    const int n = (int) strlen(s);
    if (cap < n + 1) {
        return YZMA_ERR_TOO_SMALL;
    }
    memcpy(buf, s, (size_t) n + 1);
    return n;
}

int yzma_model_meta_count(int model) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_meta_count(m);
}

// The meta calls give the length of the whole value, as snprintf does. A length
// that is not less than cap tells that buf holds only the start of the value.
// A key that is not in the model gives -1.
int yzma_model_meta_key_by_index(int model, int i, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_meta_key_by_index(m, i, buf, (size_t) cap);
}

int yzma_model_meta_val_str_by_index(int model, int i, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_meta_val_str_by_index(m, i, buf, (size_t) cap);
}

int yzma_model_meta_val_str(int model, const char * key, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_meta_val_str(m, key, buf, (size_t) cap);
}

// yzma_model_meta_arr_n gives the number of elements of the metadata string
// array key, or -1 if there is no such array.
int yzma_model_meta_arr_n(int model, const char * key) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return llama_model_meta_arr_n(m, key);
}

// yzma_model_meta_arr_str copies element i of the metadata string array key into
// buf. No such array or element gives -1.
int yzma_model_meta_arr_str(int model, const char * key, int i, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    const char * s = llama_model_meta_arr_str(m, key, i);
    if (s == nullptr) {
        return -1;
    }
    return copy_string(s, buf, cap);
}

// yzma_model_meta_key_str copies the name of a key of llama_model_meta_key into
// buf. A key that is not known gives 0.
int yzma_model_meta_key_str(int key, char * buf, int cap) {
    return copy_string(llama_model_meta_key_str((enum llama_model_meta_key) key), buf, cap);
}

// yzma_model_cls_label copies the label of output i of a classifier into buf. A
// model with no label for i gives 0.
int yzma_model_cls_label(int model, int i, char * buf, int cap) {
    llama_model * m = models.get(model);
    if (m == nullptr) {
        set_error("invalid model handle %d", model);
        return YZMA_ERR_HANDLE;
    }
    return copy_string(llama_model_cls_label(m, (uint32_t) i), buf, cap);
}

//
// state
//
// A state can be larger than an int, thus these give a double. A bad handle
// gives -1 and a failure of llama.cpp gives 0, as the C API does.
//

double yzma_state_get_size(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return -1;
    }
    return (double) llama_state_get_size(c);
}

double yzma_state_get_data(int ctx, uint8_t * dst, double size) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return -1;
    }
    return (double) llama_state_get_data(c, dst, (size_t) size);
}

double yzma_state_set_data(int ctx, const uint8_t * src, double size) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return -1;
    }
    return (double) llama_state_set_data(c, src, (size_t) size);
}

double yzma_state_seq_get_size_ext(int ctx, int seq_id, int flags) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return -1;
    }
    return (double) llama_state_seq_get_size_ext(c, seq_id, (llama_state_seq_flags) flags);
}

double yzma_state_seq_get_data_ext(int ctx, uint8_t * dst, double size, int seq_id, int flags) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return -1;
    }
    return (double) llama_state_seq_get_data_ext(c, dst, (size_t) size, seq_id, (llama_state_seq_flags) flags);
}

double yzma_state_seq_set_data_ext(int ctx, const uint8_t * src, double size, int dest_seq_id, int flags) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return -1;
    }
    return (double) llama_state_seq_set_data_ext(c, src, (size_t) size, dest_seq_id, (llama_state_seq_flags) flags);
}

//
// performance
//

// yzma_perf_context writes t_start_ms, t_load_ms, t_p_eval_ms, t_eval_ms,
// n_p_eval, n_eval, and n_reused into out, in that order, and returns 7. The
// times stay 0 for a context that has no_perf.
int yzma_perf_context(int ctx, double * out) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    const llama_perf_context_data data = llama_perf_context(c);
    out[0] = data.t_start_ms;
    out[1] = data.t_load_ms;
    out[2] = data.t_p_eval_ms;
    out[3] = data.t_eval_ms;
    out[4] = data.n_p_eval;
    out[5] = data.n_eval;
    out[6] = data.n_reused;
    return 7;
}

int yzma_perf_context_reset(int ctx) {
    llama_context * c = contexts.get(ctx);
    if (c == nullptr) {
        set_error("invalid context handle %d", ctx);
        return YZMA_ERR_HANDLE;
    }
    llama_perf_context_reset(c);
    return YZMA_OK;
}

// chain_of gives the sampler of a handle if it is a chain. llama.cpp stops the
// program when the perf calls get a sampler that is not a chain.
static llama_sampler * chain_of(int chain) {
    llama_sampler * s = samplers.get(chain);
    if (s == nullptr) {
        set_error("invalid sampler handle %d", chain);
        return nullptr;
    }
    if (strcmp(llama_sampler_name(s), "chain") != 0) {
        set_error("sampler %d is not a chain", chain);
        return nullptr;
    }
    return s;
}

// yzma_perf_sampler writes t_sample_ms and n_sample into out and returns 2.
int yzma_perf_sampler(int chain, double * out) {
    llama_sampler * s = chain_of(chain);
    if (s == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    const llama_perf_sampler_data data = llama_perf_sampler(s);
    out[0] = data.t_sample_ms;
    out[1] = data.n_sample;
    return 2;
}

int yzma_perf_sampler_reset(int chain) {
    llama_sampler * s = chain_of(chain);
    if (s == nullptr) {
        return YZMA_ERR_HANDLE;
    }
    llama_perf_sampler_reset(s);
    return YZMA_OK;
}

//
// system
//

int yzma_version(char * buf, int cap) {
    return copy_string(llama_version(), buf, cap);
}

int yzma_print_system_info(char * buf, int cap) {
    return copy_string(llama_print_system_info(), buf, cap);
}

int yzma_ftype_name(int ftype, char * buf, int cap) {
    return copy_string(llama_ftype_name((enum llama_ftype) ftype), buf, cap);
}

// A time in microseconds does not fit an int, thus this gives a double.
double yzma_time_us(void) {
    return (double) llama_time_us();
}

int yzma_max_devices(void) {
    return (int) llama_max_devices();
}

int yzma_max_parallel_sequences(void) {
    return (int) llama_max_parallel_sequences();
}

int yzma_supports_gpu_offload(void) {
    return (int) llama_supports_gpu_offload();
}

int yzma_supports_mmap(void) {
    return (int) llama_supports_mmap();
}

int yzma_supports_mlock(void) {
    return (int) llama_supports_mlock();
}

int yzma_supports_rpc(void) {
    return (int) llama_supports_rpc();
}

int yzma_flash_attn_type_name(int type, char * buf, int cap) {
    return copy_string(llama_flash_attn_type_name((enum llama_flash_attn_type) type), buf, cap);
}

} // extern "C"
