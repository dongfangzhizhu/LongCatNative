#include "lcat_internal.h"

#ifdef _WIN32
#  include <windows.h>
#endif

/* Safetensors layout: 8 bytes little-endian header length, then a UTF-8 JSON
 * object describing every tensor. We only parse the header (never the weight
 * payload) so discovery is instant even for 15 GB files. */
static int parse_safetensors_header(const char *path, int *tensor_count,
                                    char *dtype_out, size_t dtype_size) {
    if (!tensor_count || !path) return 0;
    *tensor_count = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    unsigned char len_buf[8];
    if (fread(len_buf, 1, 8, fp) != 8) { fclose(fp); return 0; }

    uint64_t hlen = lcat_read_u64le(len_buf);
    if (hlen == 0 || hlen > (64u << 20)) { fclose(fp); return 0; }

    char *json_text = (char *)malloc((size_t)hlen + 1);
    if (!json_text) { fclose(fp); return 0; }
    if (fread(json_text, 1, (size_t)hlen, fp) != (size_t)hlen) {
        free(json_text);
        fclose(fp);
        return 0;
    }
    json_text[hlen] = 0;
    fclose(fp);

    cJSON *root = cJSON_Parse(json_text);
    free(json_text);
    if (!root) return 0;

    int count = 0;
    const char *first_dtype = NULL;
    cJSON *entry = root->child;
    while (entry) {
        if (!cJSON_IsNull(entry)) {
            count++;
            cJSON *dt = cJSON_GetObjectItemCaseSensitive(entry, "dtype");
            if (!first_dtype && dt && cJSON_IsString(dt)) first_dtype = dt->valuestring;
        }
        entry = entry->next;
    }
    *tensor_count = count;
    if (dtype_out && first_dtype)
        snprintf(dtype_out, dtype_size, "%s", first_dtype);
    else if (dtype_out)
        dtype_out[0] = 0;
    cJSON_Delete(root);
    return 1;
}

static void set_entry(lcat_weight_entry *e, const char *full_path,
                      const char *name) {
    snprintf(e->name, sizeof(e->name), "%s", name);
    snprintf(e->path, sizeof(e->path), "%s", full_path ? full_path : "");
    e->bytes = 0;
#ifdef _WIN32
    /* MinGW's stat() uses 32-bit off_t in this toolchain; a 15 GB safetensors
     * overflows. GetFileAttributesExA carries a full 64-bit size. */
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (full_path && GetFileAttributesExA(full_path, GetFileExInfoStandard, &fad)) {
        if (!(fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
            ULARGE_INTEGER size;
            size.LowPart = fad.nFileSizeLow;
            size.HighPart = fad.nFileSizeHigh;
            e->bytes = (int64_t)size.QuadPart;
            e->present = 1;
        }
    } else {
        e->present = 0;
    }
#else
    struct stat st;
    if (full_path && stat(full_path, &st) == 0) {
        e->bytes = (int64_t)st.st_size;
        e->present = S_ISREG(st.st_mode) ? 1 : 0;
    } else {
        e->present = 0;
    }
#endif
}

/* Find a single .safetensors whose file name contains any of the needles. */
static char *find_in_dir(const char *dir, const char *const *needles, int nneedle) {
    if (!lcat_dir_exists(dir)) return NULL;
#ifdef _WIN32
    char *pattern = lcat_path_join(dir, "*.safetensors");
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(pattern, &fd);
    free(pattern);
    if (hFind == INVALID_HANDLE_VALUE) return NULL;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        for (int i = 0; i < nneedle; ++i) {
            if (strstr(fd.cFileName, needles[i])) {
                char *found = lcat_path_join(dir, fd.cFileName);
                FindClose(hFind);
                return found;
            }
        }
    } while (FindNextFileA(hFind, &fd));
    FindClose(hFind);
    return NULL;
#else
    /* Portable fallback without dirent: probe common exact names via a shell
     * glob. The caller quotes the directory, so spaces are safe. */
    char *qdir = lcat_shell_quote(dir);
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "ls -1 %s/*.safetensors 2>/dev/null", qdir);
    free(qdir);
    char *out = NULL;
    lcat_run_capture(cmd, &out);
    if (!out) return NULL;
    char *line = strtok(out, "\n");
    char *result = NULL;
    while (line) {
        for (int i = 0; i < nneedle; ++i) {
            if (strstr(line, needles[i])) { result = lcat_strdup(line); break; }
        }
        if (result) break;
        line = strtok(NULL, "\n");
    }
    free(out);
    return result;
#endif
}

int lcat_models_discover(lcatrt_handle *h) {
    if (!h) return 0;
    lcat_model_catalog *c = &h->models;
    memset(c, 0, sizeof(*c));

    const char *md = h->model_dir;
    char *diffusion = lcat_path_join(md, "diffusion_models");
    char *text = lcat_path_join(md, "text_encoders");
    char *audio = lcat_path_join(md, "audio_encoders");
    char *loras = lcat_path_join(md, "loras");
    char *vae = lcat_path_join(md, "vae");

    static const char *longcat[] = { "longcat", "long_cat" };
    static const char *umt5[] = { "umt5", "umt" };
    static const char *whisper[] = { "whisper" };
    static const char *dmd[] = { "dmd" };
    static const char *opsd[] = { "opsd" };
    static const char *wanvae[] = { "wan_2.1_vae", "wan2.1_vae", "wan_vae" };

    char *p;
    p = find_in_dir(diffusion, longcat, 2);
    set_entry(&c->diffusion, p, "diffusion_models/longcat-avatar-1.6");
    if (p) {
        parse_safetensors_header(p, &c->tensor_count_diffusion,
                                 c->diffusion_dtype, sizeof(c->diffusion_dtype));
        free(p);
    }

    p = find_in_dir(text, umt5, 2);
    set_entry(&c->text_encoder, p, "text_encoders/umt5_xxl");
    if (p) {
        int text_tensors = 0;
        parse_safetensors_header(p, &text_tensors,
                                 c->text_dtype, sizeof(c->text_dtype));
        free(p);
    }

    p = find_in_dir(audio, whisper, 1);
    set_entry(&c->audio_encoder, p, "audio_encoders/whisper_large_v3");
    free(p);

    p = find_in_dir(loras, dmd, 1);
    set_entry(&c->lora_dmd, p, "loras/dmd_lora_rank128");
    free(p);

    p = find_in_dir(loras, opsd, 1);
    set_entry(&c->lora_opsd, p, "loras/opsd_lora_rank128");
    free(p);

    p = find_in_dir(vae, wanvae, 3);
    set_entry(&c->vae, p, "vae/wan_2.1_vae");
    free(p);

    /* Super-resolution model: CUDA C: drive copy first, then local models. */
    p = find_in_dir("C:/AI_Models/LongCat/upscale_models",
                    (const char *[]){ "RealESRGAN", "realesrgan" }, 2);
    if (!p) {
        char *up = lcat_path_join(md, "upscale_models");
        p = find_in_dir(up, (const char *[]){ "RealESRGAN", "realesrgan" }, 2);
        free(up);
    }
    set_entry(&c->upscale, p, "upscale_models/RealESRGAN_x2plus");
    free(p);

    char *mt = lcat_path_join(h->musetalk_dir, "musetalkV15");
    char *unet = lcat_path_join(mt, "unet.pth");
    set_entry(&c->musetalk_unet, lcat_file_exists(unet) ? unet : NULL,
              "MuseTalk/musetalkV15/unet.pth");
    free(unet);
    free(mt);

    free(diffusion); free(text); free(audio); free(loras); free(vae);
    return 1;
}

static cJSON *entry_json(const lcat_weight_entry *e) {
    cJSON *o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "name", e->name);
    cJSON_AddStringToObject(o, "path", e->path);
    cJSON_AddNumberToObject(o, "bytes", (double)e->bytes);
    cJSON_AddBoolToObject(o, "present", e->present);
    return o;
}

cJSON *lcat_models_to_json(const lcat_model_catalog *c) {
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "status", "ok");
    cJSON *w = cJSON_CreateObject();
    cJSON_AddItemToObject(w, "diffusion",   entry_json(&c->diffusion));
    cJSON_AddItemToObject(w, "text_encoder",entry_json(&c->text_encoder));
    cJSON_AddItemToObject(w, "audio_encoder",entry_json(&c->audio_encoder));
    cJSON_AddItemToObject(w, "lora_dmd",    entry_json(&c->lora_dmd));
    cJSON_AddItemToObject(w, "lora_opsd",   entry_json(&c->lora_opsd));
    cJSON_AddItemToObject(w, "vae",         entry_json(&c->vae));
    cJSON_AddItemToObject(w, "upscale",     entry_json(&c->upscale));
    cJSON_AddItemToObject(w, "musetalk_unet", entry_json(&c->musetalk_unet));
    cJSON_AddItemToObject(root, "weights", w);
    cJSON_AddNumberToObject(root, "diffusion_tensor_count", c->tensor_count_diffusion);
    cJSON_AddStringToObject(root, "diffusion_dtype", c->diffusion_dtype);

    int present = c->diffusion.present && c->text_encoder.present && c->vae.present;
    cJSON_AddBoolToObject(root, "core_ready", present);
    cJSON_AddBoolToObject(root, "lora_ready", c->lora_dmd.present && c->lora_opsd.present);
    cJSON_AddBoolToObject(root, "sr_ready", c->upscale.present);
    cJSON_AddBoolToObject(root, "musetalk_ready", c->musetalk_unet.present);
    return root;
}
