#include <ATen/ATen.h>
#include <ATen/ExpandUtils.h>
#include <torch/library.h>
#include <limits>
#ifdef HPU_OPS_LAZY_DIVISION
#include "hpu_custom_op.h"
#else
#include "hpu_custom_op_pt2.h"
#endif

namespace {
constexpr char bf16_gaudi[] = "custom_op::hpu_ops_div_bf16_gaudi";
constexpr char bf16_gaudi2[] = "custom_op::hpu_ops_div_bf16_gaudi2";
constexpr char fp16_gaudi2[] = "custom_op::hpu_ops_div_f16_gaudi2";

auto output_shape(const at::Stack& inputs)
{
    return at::infer_size(inputs[0].toTensor().sizes(), inputs[1].toTensor().sizes());
}

template<const char* Name, at::ScalarType Type>
void register_division(const char* guid)
{
    using namespace habana::custom_op;
#ifdef HPU_OPS_LAZY_DIVISION
    std::vector<InputDesc> inputs{{input_type::TENSOR, 0}, {input_type::TENSOR, 1}};
    std::vector<OutputDesc> outputs{{0, Type, output_shape}};
    REGISTER_CUSTOM_OP_ATTRIBUTES(Name, guid, inputs, outputs, nullptr);
#else
    auto meta = [](const at::Stack& inputs) -> habana::PartialOutputMetaDataVector {
        return {{Type, output_shape(inputs)}};
    };
    registerUserCustomOp(Name, guid, meta, nullptr);
#endif
}

at::Tensor meta(const at::Tensor& a, const at::Tensor& b)
{
    return a.new_empty_symint(at::infer_size_symint(a.sym_sizes(), b.sym_sizes()));
}

template<const char* Name, at::ScalarType Type>
at::Tensor divide(const at::Tensor& a, const at::Tensor& b)
{
    TORCH_CHECK(a.scalar_type() == Type && b.scalar_type() == Type && a.device() == b.device(),
                "expected two tensors of the same reduced-precision type and device");
    TORCH_CHECK(a.dim() <= 5 && b.dim() <= 5 && a.is_contiguous() && b.is_contiguous(),
                "expected contiguous operands with at most five dimensions");
    const auto sizes = at::infer_size(a.sizes(), b.sizes());
    for (const auto size : sizes)
        TORCH_CHECK(size <= std::numeric_limits<int>::max(), "dimension exceeds the TPC coordinate range");
    if (!a.numel() || !b.numel()) return a.new_empty(sizes);
    std::vector<c10::IValue> inputs{a, b};
#ifdef HPU_OPS_LAZY_DIVISION
    auto op = habana::custom_op::HabanaCustomOpDescriptor::getCustomOpDescriptor(Name);
#else
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(Name);
#endif
    return op.execute(inputs)[0];
}
}

TORCH_LIBRARY_FRAGMENT(custom_op, m)
{
    register_division<bf16_gaudi, at::kBFloat16>("exact_quotient_bf16_gaudi");
    register_division<bf16_gaudi2, at::kBFloat16>("exact_quotient_bf16_gaudi2");
    register_division<fp16_gaudi2, at::kHalf>("exact_quotient_f16_gaudi2");
    m.def("hpu_ops_div_bf16_gaudi(Tensor a, Tensor b) -> Tensor");
    m.def("hpu_ops_div_bf16_gaudi2(Tensor a, Tensor b) -> Tensor");
    m.def("hpu_ops_div_f16_gaudi2(Tensor a, Tensor b) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m)
{
    m.impl("hpu_ops_div_bf16_gaudi", &divide<bf16_gaudi, at::kBFloat16>);
    m.impl("hpu_ops_div_bf16_gaudi2", &divide<bf16_gaudi2, at::kBFloat16>);
    m.impl("hpu_ops_div_f16_gaudi2", &divide<fp16_gaudi2, at::kHalf>);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m)
{
    m.impl("hpu_ops_div_bf16_gaudi", meta);
    m.impl("hpu_ops_div_bf16_gaudi2", meta);
    m.impl("hpu_ops_div_f16_gaudi2", meta);
}
