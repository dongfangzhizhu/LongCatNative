#include "lcat_internal.h"

/* Device discovery intentionally avoids linking CUDA at runtime. We query
 * nvidia-smi when available (cross-platform, exact same numbers the Python UI
 * displayed) and otherwise report a CPU-only environment. This keeps the DLL
 * loadable on machines without a driver. */
cJSON *lcat_device_json(lcatrt_handle *h) {
    (void)h;
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "status", "ok");
    cJSON_AddStringToObject(root, "backend", "native-c");

    char *out = NULL;
    int rc = lcat_run_capture(
#ifdef _WIN32
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>NUL"
#else
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null"
#endif
        , &out);

    if (rc == 0 && out && *out) {
        char *line = strtok(out, "\r\n");
        if (line) {
            char *name = strtok(line, ",");
            char *mem = strtok(NULL, ",");
            char *drv = strtok(NULL, ",");
            while (name && isspace((unsigned char)*name)) name++;
            if (name && *name) {
                cJSON_AddBoolToObject(root, "cuda_available", 1);
                cJSON_AddStringToObject(root, "name", name);
                double total_mb = mem ? atof(mem) : 0.0;
                cJSON_AddNumberToObject(root, "vram_total_bytes", total_mb * 1048576.0);
                cJSON_AddNumberToObject(root, "vram_total_mb", total_mb);
                cJSON_AddStringToObject(root, "driver", drv ? drv : "unknown");
                cJSON_AddStringToObject(root, "device_type", "cuda");
                cJSON_AddStringToObject(root, "note",
                    "GPU reported by nvidia-smi; inference kernels are native C/CUDA.");
            } else {
                cJSON_AddBoolToObject(root, "cuda_available", 0);
                cJSON_AddStringToObject(root, "device_type", "cpu");
            }
        } else {
            cJSON_AddBoolToObject(root, "cuda_available", 0);
            cJSON_AddStringToObject(root, "device_type", "cpu");
        }
    } else {
        cJSON_AddBoolToObject(root, "cuda_available", 0);
        cJSON_AddStringToObject(root, "device_type", "cpu");
        cJSON_AddStringToObject(root, "note", "nvidia-smi not available; CPU-only.");
    }
    free(out);
    return root;
}
