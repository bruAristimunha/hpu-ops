#include <cstring>
#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

namespace api = tpc_lib_api;
namespace {
constexpr char bf16_gaudi[] = "exact_quotient_bf16_gaudi";
constexpr char bf16_gaudi2[] = "exact_quotient_bf16_gaudi2";
constexpr char fp16_gaudi2[] = "exact_quotient_f16_gaudi2";
}

extern "C" {
extern const char _binary_g1_o_start[], _binary_g1_o_end[];
extern const char _binary_bf_o_start[], _binary_bf_o_end[];
extern const char _binary_hf_o_start[], _binary_hf_o_end[];

api::GlueCodeReturn GetKernelGuids(api::DeviceId device, uint32_t* count, api::GuidInfo* guids)
{
    const bool first_gen = device == api::DEVICE_ID_GAUDI;
    const bool second_gen = device == api::DEVICE_ID_GAUDI2;
    if (count) *count = second_gen ? 2 : static_cast<unsigned>(first_gen);
    if (guids && first_gen) std::strcpy(guids[0].name, bf16_gaudi);
    if (guids && second_gen) {
        std::strcpy(guids[0].name, bf16_gaudi2);
        std::strcpy(guids[1].name, fp16_gaudi2);
    }
    return api::GLUE_SUCCESS;
}

api::GlueCodeReturn InstantiateTpcKernel(api::HabanaKernelParams* in, api::HabanaKernelInstantiation* out)
{
    const bool first_gen = std::strcmp(in->guid.name, bf16_gaudi) == 0;
    const bool half = std::strcmp(in->guid.name, fp16_gaudi2) == 0;
    if (!first_gen && !half && std::strcmp(in->guid.name, bf16_gaudi2))
        return api::GLUE_NODE_NOT_FOUND;
    if (in->inputTensorNr != 2) {
        in->inputTensorNr = 2;
        return api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in->outputTensorNr != 1) {
        in->outputTensorNr = 1;
        return api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }

    const auto type = half ? api::DATA_F16 : api::DATA_BF16;
    const auto& result = in->outputTensors[0].geometry;
    if (result.dims > 5) return api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    if (result.dataType != type) return api::GLUE_INCOMPATIBLE_DATA_TYPE;

    out->indexSpaceRank = 5;
    for (unsigned dim = 0; dim < 5; ++dim) {
        const auto size = dim < result.dims ? result.maxSizes[dim] : 1;
        const unsigned step = dim == 0 ? 128 : 1;
        out->indexSpaceGeometry[dim] = (size + step - 1) / step;
        for (unsigned arg = 0; arg < 3; ++arg) {
            const auto& geom = arg == 2 ? result : in->inputTensors[arg].geometry;
            if (geom.dataType != type) return api::GLUE_INCOMPATIBLE_DATA_TYPE;
            const auto width = dim < geom.dims ? geom.maxSizes[dim] : 1;
            if (geom.dims > 5 || (width != 1 && width != size))
                return api::GLUE_INCOMPATIBLE_INPUT_SIZE;
            auto& pattern = arg == 2 ? out->outputTensorAccessPattern[0] : out->inputTensorAccessPattern[arg];
            auto& mapping = pattern.mapping[dim];
            mapping.indexSpaceDim = dim;
            mapping.a = width == 1 ? 0 : step;
            mapping.start_b = 0;
            mapping.end_b = width == 1 ? 0 : step - 1;
        }
    }

    const char* start = first_gen ? _binary_g1_o_start : (half ? _binary_hf_o_start : _binary_bf_o_start);
    const char* end = first_gen ? _binary_g1_o_end : (half ? _binary_hf_o_end : _binary_bf_o_end);
    const auto bytes = static_cast<unsigned>(end - start);
    if (out->kernel.elfSize < bytes) {
        out->kernel.elfSize = bytes;
        return api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    out->kernel.elfSize = bytes;
    std::memcpy(out->kernel.kernelElf, start, bytes);
    return api::GLUE_SUCCESS;
}

api::GlueCodeReturn GetShapeInference(api::DeviceId, const api::ShapeInferenceParams*, api::ShapeInferenceOutput*)
{
    return api::GLUE_SUCCESS;
}
}
