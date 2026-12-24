// WarpGrid Android JNI Bridge for com.warpgrid.android.WarpGridNative.
//
// Compiled ONLY when building libwarpgrid_android.so (ANDROID=1 ANDROID_JNI=1).
// Zero bytes added to desktop or standalone CLI binaries.
//
// Kotlin/Java declaration:
//   package com.warpgrid.android
//   object WarpGridNative {
//       init { System.loadLibrary("warpgrid_android") }
//       fun interface TokenCallback { fun onToken(piece: String): Boolean }
//       external fun nativeInit(): Int
//       external fun nativeLoadModel(modelPath: String, maxSeq: Int, threads: Int, useVulkan: Boolean, kvQ8: Int): Int
//       external fun nativeGenerate(prompt: String, maxTokens: Int, temp: Float, callback: TokenCallback?): Int
//       external fun nativeCancel()
//       external fun nativeUnload()
//       external fun nativeIsLoaded(): Boolean
//       external fun nativeHwInfoJson(): String
//       external fun nativeMetricsJson(): String
//       external fun nativeLastError(): String
//   }

#define WARPGRID_MOBILE_API_IMPLEMENTATION
#include "warpgrid_mobile_api.h"

#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

// Strict RFC 3629 UTF-8 -> UTF-16 jstring conversion.
// Rejects overlong encodings, encoded surrogates (U+D800..U+DFFF), > U+10FFFF, and invalid
// continuations by emitting U+FFFD. Avoids JNI NewStringUTF Modified-UTF-8 aborts on 4-byte emoji.
static jstring utf8_to_jstring(JNIEnv* env, const char* utf8) {
    if (!utf8) {
        static const jchar kEmpty = 0;
        return env->NewString(&kEmpty, 0);
    }
    const auto* data = reinterpret_cast<const unsigned char*>(utf8);
    const size_t n = std::strlen(utf8);
    std::vector<jchar> out;
    out.reserve(n);
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        const int r = warpgrid::mobile::detail::utf8_classify_one(data + i, n - i, cp);
        if (r > 0) {
            if (cp <= 0xFFFFu) {
                out.push_back(static_cast<jchar>(cp));
            } else {
                cp -= 0x10000u;
                out.push_back(static_cast<jchar>(0xD800u | (cp >> 10)));
                out.push_back(static_cast<jchar>(0xDC00u | (cp & 0x3FFu)));
            }
            i += static_cast<size_t>(r);
        } else if (r == 0) {
            out.push_back(static_cast<jchar>(0xFFFDu));
            break;
        } else {
            out.push_back(static_cast<jchar>(0xFFFDu));
            i += static_cast<size_t>(-r);
        }
    }
    return env->NewString(out.data(), static_cast<jsize>(out.size()));
}

// Strict UTF-16 jstring -> RFC 3629 UTF-8 conversion.
// Replaces unpaired high/low surrogates with U+FFFD and preserves JNI exceptions on failure.
static bool jstring_to_utf8(JNIEnv* env, jstring jstr, std::string& out) {
    out.clear();
    if (!jstr) return true;
    const jsize len = env->GetStringLength(jstr);
    if (env->ExceptionCheck()) return false;
    if (len <= 0) return true;
    const jchar* chars = env->GetStringChars(jstr, nullptr);
    if (!chars || env->ExceptionCheck()) return false;

    out.reserve(static_cast<size_t>(len) * 2);
    for (jsize i = 0; i < len; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            // High surrogate: must pair with a following low surrogate, else U+FFFD.
            if (i + 1 < len && chars[i + 1] >= 0xDC00u && chars[i + 1] <= 0xDFFFu) {
                const uint32_t lo = chars[i + 1];
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                ++i;
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            // Unpaired low surrogate -> U+FFFD.
            cp = 0xFFFDu;
        }

        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    env->ReleaseStringChars(jstr, chars);
    return !env->ExceptionCheck();
}

struct JniCallbackCtx {
    JNIEnv* env = nullptr;
    jobject callback_obj = nullptr;
    jmethodID on_token_bool = nullptr;
};

static int jni_token_trampoline(const char* utf8_piece, void* user_data) {
    auto* ctx = static_cast<JniCallbackCtx*>(user_data);
    if (!ctx || !ctx->env || !ctx->callback_obj || !ctx->on_token_bool) return 0;
    if (ctx->env->ExceptionCheck()) return 1;
    jstring jpiece = utf8_to_jstring(ctx->env, utf8_piece);
    if (!jpiece || ctx->env->ExceptionCheck()) return 1;
    const jboolean keep_going = ctx->env->CallBooleanMethod(ctx->callback_obj, ctx->on_token_bool, jpiece);
    ctx->env->DeleteLocalRef(jpiece);
    if (ctx->env->ExceptionCheck() || keep_going == JNI_FALSE) return 1;
    return 0;
}

struct JniEnvScope {
    JavaVM* jvm = nullptr;
    JNIEnv* env = nullptr;
    bool attached = false;

    explicit JniEnvScope(JavaVM* vm) : jvm(vm) {
        if (!jvm) return;
        const jint rc = jvm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
        if (rc == JNI_OK) return;
        if (rc == JNI_EDETACHED) {
            if (jvm->AttachCurrentThread(&env, nullptr) == JNI_OK) {
                attached = true;
            } else {
                env = nullptr;
            }
        } else {
            env = nullptr;
        }
    }

    ~JniEnvScope() {
        if (attached && jvm) {
            jvm->DetachCurrentThread();
        }
    }
};

struct JniExternalDrafterState {
    JavaVM* jvm = nullptr;
    jobject callback_ref = nullptr;
    jmethodID draft_mid = nullptr;
    jmethodID sync_mid = nullptr;
    jmethodID reset_mid = nullptr;

    ~JniExternalDrafterState() {
        if (jvm && callback_ref) {
            JniEnvScope scope(jvm);
            if (scope.env) {
                scope.env->DeleteGlobalRef(callback_ref);
            }
            callback_ref = nullptr;
        }
    }
};

static std::mutex g_jni_drafter_mu;
static std::shared_ptr<JniExternalDrafterState> g_jni_drafter;

static std::shared_ptr<JniExternalDrafterState> acquire_jni_drafter(void* user_data) {
    std::lock_guard<std::mutex> lk(g_jni_drafter_mu);
    if (g_jni_drafter && g_jni_drafter.get() == user_data) {
        return g_jni_drafter;
    }
    return nullptr;
}

static int jni_draft_trampoline(void* user_data,
                                const int32_t* context_tokens,
                                int32_t context_len,
                                int32_t max_draft_k,
                                int32_t* out_draft_tokens,
                                int32_t* out_draft_len) {
    if (out_draft_len) *out_draft_len = 0;
    auto st = acquire_jni_drafter(user_data);
    if (!st || !st->jvm || !st->callback_ref || !st->draft_mid || !out_draft_tokens || !out_draft_len || max_draft_k <= 0) {
        return -1;
    }
    JniEnvScope scope(st->jvm);
    JNIEnv* env = scope.env;
    if (!env || env->ExceptionCheck()) return -1;
    jintArray jctx = env->NewIntArray(static_cast<jsize>(context_len));
    if (!jctx || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return -1;
    }
    if (context_len > 0 && context_tokens) {
        env->SetIntArrayRegion(jctx, 0, static_cast<jsize>(context_len), reinterpret_cast<const jint*>(context_tokens));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            env->DeleteLocalRef(jctx);
            return -1;
        }
    }
    jobject jres_obj = env->CallObjectMethod(st->callback_ref, st->draft_mid, jctx, static_cast<jint>(max_draft_k));
    env->DeleteLocalRef(jctx);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        if (jres_obj) env->DeleteLocalRef(jres_obj);
        return -1;
    }
    if (!jres_obj) {
        *out_draft_len = 0;
        return 0;
    }
    auto jres = static_cast<jintArray>(jres_obj);
    const jsize arr_len = env->GetArrayLength(jres);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        env->DeleteLocalRef(jres);
        return -1;
    }
    const int32_t copy_n = std::min<int32_t>(static_cast<int32_t>(arr_len), max_draft_k);
    if (copy_n > 0) {
        env->GetIntArrayRegion(jres, 0, static_cast<jsize>(copy_n), reinterpret_cast<jint*>(out_draft_tokens));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            env->DeleteLocalRef(jres);
            return -1;
        }
    }
    env->DeleteLocalRef(jres);
    *out_draft_len = copy_n;
    return 0;
}

static void jni_sync_trampoline(void* user_data,
                                const int32_t* accepted_tokens,
                                int32_t accepted_len) {
    if (!accepted_tokens || accepted_len <= 0) return;
    auto st = acquire_jni_drafter(user_data);
    if (!st || !st->jvm || !st->callback_ref || !st->sync_mid) return;
    JniEnvScope scope(st->jvm);
    JNIEnv* env = scope.env;
    if (!env || env->ExceptionCheck()) return;
    jintArray jacc = env->NewIntArray(static_cast<jsize>(accepted_len));
    if (!jacc || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return;
    }
    env->SetIntArrayRegion(jacc, 0, static_cast<jsize>(accepted_len), reinterpret_cast<const jint*>(accepted_tokens));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        env->DeleteLocalRef(jacc);
        return;
    }
    env->CallVoidMethod(st->callback_ref, st->sync_mid, jacc);
    env->DeleteLocalRef(jacc);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}

static void jni_reset_trampoline(void* user_data) {
    auto st = acquire_jni_drafter(user_data);
    if (!st || !st->jvm || !st->callback_ref || !st->reset_mid) return;
    JniEnvScope scope(st->jvm);
    JNIEnv* env = scope.env;
    if (!env || env->ExceptionCheck()) return;
    env->CallVoidMethod(st->callback_ref, st->reset_mid);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeInit(JNIEnv* /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(wg_mobile_init());
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeLoadModel(JNIEnv* env,
                                                         jobject /*thiz*/,
                                                         jstring model_path,
                                                         jint max_seq,
                                                         jint threads,
                                                         jboolean use_vulkan,
                                                         jint kv_q8) {
    std::string path;
    if (!jstring_to_utf8(env, model_path, path)) return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    return static_cast<jint>(wg_mobile_load_model(
        path.c_str(), static_cast<int>(max_seq), static_cast<int>(threads),
        use_vulkan == JNI_TRUE ? 1 : 0, static_cast<int>(kv_q8)));
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeGenerate(JNIEnv* env,
                                                        jobject /*thiz*/,
                                                        jstring prompt,
                                                        jint max_tokens,
                                                        jfloat temp,
                                                        jobject callback) {
    std::string prompt_utf8;
    if (!jstring_to_utf8(env, prompt, prompt_utf8)) return static_cast<jint>(WG_MOBILE_ERR_INVALID);

    JniCallbackCtx ctx;
    wg_mobile_token_cb cb = nullptr;
    if (callback != nullptr) {
        jclass cls = env->GetObjectClass(callback);
        if (!cls || env->ExceptionCheck()) return static_cast<jint>(WG_MOBILE_ERR_INVALID);
        // Exact declared contract: fun onToken(piece: String): Boolean (never swallows Java exceptions).
        jmethodID mid = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)Z");
        env->DeleteLocalRef(cls);
        if (!mid || env->ExceptionCheck()) return static_cast<jint>(WG_MOBILE_ERR_INVALID);
        ctx.env = env;
        ctx.callback_obj = callback;
        ctx.on_token_bool = mid;
        cb = &jni_token_trampoline;
    }

    return static_cast<jint>(wg_mobile_generate(
        prompt_utf8.c_str(), static_cast<int>(max_tokens), static_cast<float>(temp), cb, &ctx));
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeCancel(JNIEnv* /*env*/, jobject /*thiz*/) {
    wg_mobile_cancel();
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeUnload(JNIEnv* /*env*/, jobject /*thiz*/) {
    wg_mobile_unload();
    std::shared_ptr<JniExternalDrafterState> old_state;
    {
        std::lock_guard<std::mutex> lk(g_jni_drafter_mu);
        const int rc = wg_mobile_clear_external_drafter();
        if (rc == WG_MOBILE_ERR_BUSY) {
            warpgrid::mobile::detail::engine().clear_drafter_pending.store(true, std::memory_order_release);
        }
        old_state = std::move(g_jni_drafter);
    }
    old_state.reset();
}

JNIEXPORT jboolean JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeIsLoaded(JNIEnv* /*env*/, jobject /*thiz*/) {
    return wg_mobile_is_loaded() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeHwInfoJson(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_hw_info_json());
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeMetricsJson(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_metrics_json());
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeLastError(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_last_error());
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeServerStart(JNIEnv* env,
                                                           jobject,
                                                           jstring bind_host,
                                                           jint port,
                                                           jstring api_key,
                                                           jint max_slots) {
    std::string host_utf8;
    if (bind_host != nullptr && !jstring_to_utf8(env, bind_host, host_utf8)) {
        return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    }
    if (host_utf8.find('\0') != std::string::npos) {
        warpgrid::mobile::detail::engine().set_error("bind_host contains embedded NUL character");
        return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    }
    std::string key_utf8;
    if (api_key != nullptr && !jstring_to_utf8(env, api_key, key_utf8)) {
        return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    }
    if (key_utf8.find('\0') != std::string::npos) {
        warpgrid::mobile::detail::engine().set_error("api_key contains embedded NUL character");
        return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    }
    return static_cast<jint>(wg_mobile_server_start(
        bind_host != nullptr ? host_utf8.c_str() : nullptr,
        static_cast<int>(port),
        api_key != nullptr ? key_utf8.c_str() : nullptr,
        static_cast<int>(max_slots)));
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeServerStop(JNIEnv*, jobject) {
    wg_mobile_server_stop();
}

JNIEXPORT jboolean JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeServerIsRunning(JNIEnv*, jobject) {
    return wg_mobile_server_is_running() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeServerStatusJson(JNIEnv* env, jobject) {
    return utf8_to_jstring(env, wg_mobile_server_status_json());
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeOnMemoryPressure(JNIEnv*, jobject, jint trim_level) {
    return static_cast<jint>(wg_mobile_on_memory_pressure(static_cast<int>(trim_level)));
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeClearMemoryPressure(JNIEnv*, jobject) {
    wg_mobile_clear_memory_pressure();
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeSetThermalState(JNIEnv*, jobject, jint thermal_status) {
    wg_mobile_set_thermal_state(static_cast<int>(thermal_status));
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeSetMemoryBudgetOverride(JNIEnv*, jobject, jlong budget_bytes) {
    wg_mobile_set_memory_budget_override(budget_bytes > 0 ? static_cast<uint64_t>(budget_bytes) : 0ull);
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeProbeLiteRtNpu(JNIEnv* env,
                                                              jobject,
                                                              jstring runtime_lib_path,
                                                              jstring dispatch_dir) {
    std::string lib_utf8;
    std::string dir_utf8;
    if (runtime_lib_path != nullptr && !jstring_to_utf8(env, runtime_lib_path, lib_utf8)) {
        return utf8_to_jstring(env, "{\"available\":false,\"fallback_reason\":\"invalid runtime_lib_path\"}");
    }
    if (dispatch_dir != nullptr && !jstring_to_utf8(env, dispatch_dir, dir_utf8)) {
        return utf8_to_jstring(env, "{\"available\":false,\"fallback_reason\":\"invalid dispatch_dir\"}");
    }
    return utf8_to_jstring(env, wg_mobile_probe_litert_npu(
        runtime_lib_path != nullptr ? lib_utf8.c_str() : nullptr,
        dispatch_dir != nullptr ? dir_utf8.c_str() : nullptr));
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeSetKvSpillDir(JNIEnv* env,
                                                             jobject,
                                                             jstring dir_path,
                                                             jdouble max_gb) {
    std::string dir_utf8;
    if (dir_path != nullptr && jstring_to_utf8(env, dir_path, dir_utf8)) {
        wg_mobile_set_kv_spill_dir(dir_utf8.c_str(), static_cast<double>(max_gb));
    } else {
        wg_mobile_set_kv_spill_dir(nullptr, 0.0);
    }
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeSetSpecNgram(JNIEnv*,
                                                            jobject,
                                                            jboolean enabled,
                                                            jint draft_k) {
    return static_cast<jint>(wg_mobile_set_spec_ngram(enabled == JNI_TRUE ? 1 : 0, static_cast<int>(draft_k)));
}

JNIEXPORT jboolean JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeGetSpecNgramEnabled(JNIEnv*, jobject) {
    return wg_mobile_get_spec_ngram(nullptr) != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeGetSpecNgramDraftK(JNIEnv*, jobject) {
    int draft_k = 5;
    (void)wg_mobile_get_spec_ngram(&draft_k);
    return static_cast<jint>(draft_k);
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeSetExternalDrafter(JNIEnv* env,
                                                                  jobject,
                                                                  jobject callback_obj,
                                                                  jint draft_k) {
    if (!env || !callback_obj) return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    JavaVM* jvm = nullptr;
    if (env->GetJavaVM(&jvm) != JNI_OK || !jvm) return static_cast<jint>(WG_MOBILE_ERR_INVALID);

    jclass cls = env->GetObjectClass(callback_obj);
    if (!cls || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    }
    jmethodID draft_mid = env->GetMethodID(cls, "draft", "([II)[I");
    if (!draft_mid || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        env->DeleteLocalRef(cls);
        return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    }
    jmethodID sync_mid = env->GetMethodID(cls, "onSync", "([I)V");
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        sync_mid = nullptr;
    }
    jmethodID reset_mid = env->GetMethodID(cls, "onReset", "()V");
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        reset_mid = nullptr;
    }
    env->DeleteLocalRef(cls);

    jobject global_ref = env->NewGlobalRef(callback_obj);
    if (!global_ref || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return static_cast<jint>(WG_MOBILE_ERR_RUNTIME);
    }

    auto next_state = std::make_shared<JniExternalDrafterState>();
    next_state->jvm = jvm;
    next_state->callback_ref = global_ref;
    next_state->draft_mid = draft_mid;
    next_state->sync_mid = sync_mid;
    next_state->reset_mid = reset_mid;

    std::shared_ptr<JniExternalDrafterState> old_state;
    int rc = WG_MOBILE_OK;
    {
        std::lock_guard<std::mutex> lk(g_jni_drafter_mu);
        rc = wg_mobile_set_external_drafter(
            &jni_draft_trampoline,
            sync_mid ? &jni_sync_trampoline : nullptr,
            reset_mid ? &jni_reset_trampoline : nullptr,
            next_state.get(),
            static_cast<int>(draft_k));
        if (rc == WG_MOBILE_OK) {
            old_state = std::move(g_jni_drafter);
            g_jni_drafter = std::move(next_state);
        }
    }
    old_state.reset();
    next_state.reset();
    return static_cast<jint>(rc);
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeClearExternalDrafter(JNIEnv*, jobject) {
    std::shared_ptr<JniExternalDrafterState> old_state;
    int rc = WG_MOBILE_OK;
    {
        std::lock_guard<std::mutex> lk(g_jni_drafter_mu);
        rc = wg_mobile_clear_external_drafter();
        if (rc == WG_MOBILE_OK) {
            old_state = std::move(g_jni_drafter);
        }
    }
    old_state.reset();
    return static_cast<jint>(rc);
}

JNIEXPORT jintArray JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeTokenizeDraftText(JNIEnv* env,
                                                                 jobject,
                                                                 jstring text) {
    if (!env) return nullptr;
    std::string utf8;
    if (!jstring_to_utf8(env, text, utf8)) return nullptr;
    if (utf8.empty()) {
        return env->NewIntArray(0);
    }
    size_t cap = std::max<size_t>(1024, utf8.size() + 16);
    std::vector<int32_t> buf;
    int n = 0;
    while (true) {
        if (cap > static_cast<size_t>(INT32_MAX)) cap = static_cast<size_t>(INT32_MAX);
        buf.resize(cap);
        n = wg_mobile_tokenize_draft_text(utf8.c_str(), buf.data(), static_cast<int32_t>(buf.size()));
        if (n < 0) return env->NewIntArray(0);
        if (static_cast<size_t>(n) < buf.size() || cap == static_cast<size_t>(INT32_MAX)) break;
        cap *= 2;
    }
    if (n == 0) {
        return env->NewIntArray(0);
    }
    jintArray out = env->NewIntArray(static_cast<jsize>(n));
    if (!out || env->ExceptionCheck()) return nullptr;
    env->SetIntArrayRegion(out, 0, static_cast<jsize>(n), reinterpret_cast<const jint*>(buf.data()));
    if (env->ExceptionCheck()) {
        env->DeleteLocalRef(out);
        return nullptr;
    }
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeDetokenizeTokens(JNIEnv* env,
                                                                jobject,
                                                                jintArray tokens) {
    if (!env || !tokens) return utf8_to_jstring(env, "");
    const jsize len = env->GetArrayLength(tokens);
    if (env->ExceptionCheck() || len <= 0) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return utf8_to_jstring(env, "");
    }
    std::vector<int32_t> ids(static_cast<size_t>(len));
    env->GetIntArrayRegion(tokens, 0, len, reinterpret_cast<jint*>(ids.data()));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return utf8_to_jstring(env, "");
    }
    std::vector<char> buf(std::max<size_t>(4096, static_cast<size_t>(len) * 16));
    const int n = wg_mobile_detokenize_tokens(
        ids.data(), static_cast<int32_t>(len), buf.data(), static_cast<int32_t>(buf.size()));
    if (n <= 0) {
        return utf8_to_jstring(env, "");
    }
    return utf8_to_jstring(env, buf.data());
}

}  // extern "C"
