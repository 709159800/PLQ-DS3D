#include <torch/extension.h>

#include "knnquery_cuda_kernel.h"


PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def(
        "knnquery_cuda",
        &knnquery_cuda,
        "Exact batched KNN query (CUDA)"
    );
}
