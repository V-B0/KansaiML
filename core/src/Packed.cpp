#include "kansai/Packed.hpp"

#include <cstring>
#include <stdexcept>

namespace kan {

cpu::QFormat parse_qformat(const std::string& n) {
    if (n == "f16" || n == "float16" || n == "fp16") return cpu::QFormat::F16;
    if (n == "bf16" || n == "bfloat16") return cpu::QFormat::BF16;
    if (n == "q8" || n == "int8") return cpu::QFormat::Q8;
    if (n == "q4" || n == "int4") return cpu::QFormat::Q4;
    if (n == "q4nl" || n == "nf4") return cpu::QFormat::Q4NL;
    if (n == "gguf_q2_k") return cpu::QFormat::Q2K;
    if (n == "gguf_q3_k") return cpu::QFormat::Q3K;
    if (n == "gguf_q4_k") return cpu::QFormat::Q4K;
    if (n == "gguf_q5_k") return cpu::QFormat::Q5K;
    if (n == "gguf_q6_k") return cpu::QFormat::Q6K;
    if (n == "gguf_q8_0") return cpu::QFormat::Q80;
    throw std::runtime_error("unknown packed format '" + n + "' (expected f16, bf16, q8, q4, q4nl, gguf_q2_k/q3_k/q4_k/q5_k/q6_k, gguf_q8_0)");
}

const char* qformat_name(cpu::QFormat fmt) {
    switch (fmt) {
        case cpu::QFormat::F16: return "f16";
        case cpu::QFormat::BF16: return "bf16";
        case cpu::QFormat::Q8: return "q8";
        case cpu::QFormat::Q4: return "q4";
        case cpu::QFormat::Q4NL: return "q4nl";
        case cpu::QFormat::Q2K: return "gguf_q2_k";
        case cpu::QFormat::Q3K: return "gguf_q3_k";
        case cpu::QFormat::Q4K: return "gguf_q4_k";
        case cpu::QFormat::Q5K: return "gguf_q5_k";
        case cpu::QFormat::Q6K: return "gguf_q6_k";
        case cpu::QFormat::Q80: return "gguf_q8_0";
    }
    return "?";
}


namespace {

cpu::Elem elem_for(DType dt) { return static_cast<cpu::Elem>(dt); }

StoragePtr make_storage(size_t nbytes) { return std::make_shared<Storage>(nbytes ? nbytes : 1); }

}  // namespace

PackedWeight PackedWeight::quantize(const Tensor& w, cpu::QFormat fmt, int group, bool clip_search) {
    if (w.ndim() != 2) throw std::runtime_error("PackedWeight::quantize: expected a 2-D weight (rows x cols)");
    DType dt = w.dtype();
    if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16)
        throw std::runtime_error(std::string("PackedWeight::quantize: source must be float32/float16/bfloat16, got ") +
                                 dtype_name(dt));
    int64_t rows = w.shape()[0], cols = w.shape()[1];
    if (const char* err = cpu::packed_check(fmt, cols, group))
        throw std::runtime_error(std::string("PackedWeight::quantize: ") + err + " (cols=" + std::to_string(cols) +
                                 ", group=" + std::to_string(group) + ")");
    auto impl = std::make_shared<Impl>();
    impl->fmt = fmt;
    impl->rows = rows;
    impl->cols = cols;
    impl->group = cpu::qformat_has_scales(fmt) ? group : 0;
    impl->data = make_storage(static_cast<size_t>(rows * cpu::packed_row_bytes(fmt, cols)));
    int64_t nscales = cpu::packed_scale_count(fmt, rows, cols, group);
    impl->scales = nscales ? make_storage(static_cast<size_t>(nscales) * 2) : nullptr;
    cpu::quantize_rows(w.raw_data(), elem_for(dt), rows, cols, fmt, group, clip_search,
                       static_cast<uint8_t*>(impl->data->data()),
                       impl->scales ? static_cast<uint16_t*>(impl->scales->data()) : nullptr);
    PackedWeight pw;
    pw.impl_ = std::move(impl);
    return pw;
}

PackedWeight PackedWeight::from_buffers(cpu::QFormat fmt, int64_t rows, int64_t cols, int group, StoragePtr data,
                                        StoragePtr scales) {
    if (const char* err = cpu::packed_check(fmt, cols, group))
        throw std::runtime_error(std::string("PackedWeight::from_buffers: ") + err);
    size_t need_data = static_cast<size_t>(rows * cpu::packed_row_bytes(fmt, cols));
    size_t need_scales = static_cast<size_t>(cpu::packed_scale_count(fmt, rows, cols, group)) * 2;
    if (!data || data->nbytes() < need_data)
        throw std::runtime_error("PackedWeight::from_buffers: data buffer too small");
    if (need_scales && (!scales || scales->nbytes() < need_scales))
        throw std::runtime_error("PackedWeight::from_buffers: scales buffer too small");
    auto impl = std::make_shared<Impl>();
    impl->fmt = fmt;
    impl->rows = rows;
    impl->cols = cols;
    impl->group = cpu::qformat_has_scales(fmt) ? group : 0;
    impl->data = std::move(data);
    impl->scales = need_scales ? std::move(scales) : nullptr;
    PackedWeight pw;
    pw.impl_ = std::move(impl);
    return pw;
}

PackedWeight PackedWeight::concat(const std::vector<PackedWeight>& parts) {
    if (parts.empty()) throw std::runtime_error("PackedWeight::concat: no parts");
    auto impl = std::make_shared<Impl>();
    impl->fmt = parts[0].format();
    impl->cols = parts[0].cols();
    impl->group = parts[0].group();
    impl->rows = 0;
    for (const auto& p : parts) {
        if (p.cols() != impl->cols) throw std::runtime_error("PackedWeight::concat: parts must share the column count");
        if (p.is_composite()) {
            for (const auto& q : p.parts()) impl->parts.push_back(q);
        } else {
            impl->parts.push_back(p);
        }
        impl->rows += p.rows();
    }
    PackedWeight pw;
    pw.impl_ = std::move(impl);
    return pw;
}

PackedWeight PackedWeight::take_rows(const std::vector<int64_t>& ids) const {
    if (is_composite()) throw std::runtime_error("take_rows: composite weights are not supported");
    const int64_t n = static_cast<int64_t>(ids.size());
    const int64_t rb = cpu::packed_row_bytes(impl_->fmt, impl_->cols);
    const int64_t ng = cpu::qformat_has_scales(impl_->fmt) ? impl_->cols / impl_->group : 0;
    auto data = make_storage(static_cast<size_t>(n * rb));
    StoragePtr scales = ng ? make_storage(static_cast<size_t>(n * ng) * 2) : nullptr;
    auto v = view();
    for (int64_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= impl_->rows) throw std::runtime_error("take_rows: row index out of range");
        std::memcpy(static_cast<uint8_t*>(data->data()) + i * rb, v.data + ids[i] * rb, static_cast<size_t>(rb));
        if (ng) std::memcpy(static_cast<uint16_t*>(scales->data()) + i * ng, v.scales + ids[i] * ng, static_cast<size_t>(ng) * 2);
    }
    return from_buffers(impl_->fmt, n, impl_->cols, impl_->group, data, scales);
}

Tensor PackedWeight::gather_rows(const std::vector<int64_t>& ids) const {
    Tensor out = Tensor::zeros({static_cast<int64_t>(ids.size()), impl_->cols}, false);
    for (size_t i = 0; i < ids.size(); ++i) {
        int64_t r = ids[i];
        if (r < 0 || r >= impl_->rows) throw std::runtime_error("gather_rows: row index out of range");
        const PackedWeight* w = this;
        if (is_composite()) {
            for (const auto& p : impl_->parts) {
                if (r < p.rows()) { w = &p; break; }
                r -= p.rows();
            }
        }
        cpu::dequantize_rows(w->view(), r, 1, out.data_ptr() + static_cast<int64_t>(i) * impl_->cols);
    }
    return out;
}

cpu::PackedView PackedWeight::view() const {
    if (!impl_->parts.empty()) throw std::runtime_error("PackedWeight::view: composite weight has no single view");
    cpu::PackedView v;
    v.fmt = impl_->fmt;
    v.rows = impl_->rows;
    v.cols = impl_->cols;
    v.group = impl_->group;
    v.data = static_cast<const uint8_t*>(impl_->data->data());
    v.scales = impl_->scales ? static_cast<const uint16_t*>(impl_->scales->data()) : nullptr;
    return v;
}

size_t PackedWeight::nbytes() const {
    if (!impl_->parts.empty()) {
        size_t n = 0;
        for (const auto& p : impl_->parts) n += p.nbytes();
        return n;
    }
    size_t n = static_cast<size_t>(impl_->rows * cpu::packed_row_bytes(impl_->fmt, impl_->cols));
    n += static_cast<size_t>(cpu::packed_scale_count(impl_->fmt, impl_->rows, impl_->cols, impl_->group)) * 2;
    return n;
}

double PackedWeight::bits_per_weight() const {
    return 8.0 * static_cast<double>(nbytes()) / static_cast<double>(impl_->rows * impl_->cols);
}

Tensor PackedWeight::dequantize() const {
    Tensor out = Tensor::zeros({impl_->rows, impl_->cols}, false);
    if (!impl_->parts.empty()) {
        int64_t off = 0;
        for (const auto& p : impl_->parts) {
            cpu::dequantize_rows(p.view(), 0, p.rows(), out.data_ptr() + off * impl_->cols);
            off += p.rows();
        }
        return out;
    }
    cpu::dequantize_rows(view(), 0, impl_->rows, out.data_ptr());
    return out;
}

Tensor PackedWeight::matmul(const Tensor& x_in) const {
    Tensor x = x_in.dtype() == DType::Float32 ? x_in : x_in.to(DType::Float32);
    if (x.ndim() < 1 || x.shape().back() != impl_->cols)
        throw std::runtime_error("PackedWeight::matmul: last dim of x is " +
                                 std::to_string(x.ndim() ? x.shape().back() : 0) + " but the weight has " +
                                 std::to_string(impl_->cols) + " input features");
    int64_t S = x.numel() / impl_->cols;
    auto out_shape = x.shape();
    out_shape.back() = impl_->rows;
    Tensor out = Tensor::zeros(out_shape, false);
    if (!impl_->parts.empty()) {
        int64_t off = 0;
        for (const auto& p : impl_->parts) {
            cpu::packed_gemm(p.view(), x.data_ptr(), S, out.data_ptr() + off, impl_->rows);
            off += p.rows();
        }
    } else {
        cpu::packed_gemm(view(), x.data_ptr(), S, out.data_ptr());
    }

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "packed_matmul";
        node->inputs = {x};
        PackedWeight self = *this;   // shares the immutable buffers; no cycle back to `out`
        auto x_shape = x.shape();
        node->backward_fn = [self, x_shape, S](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x_shape, false);
            if (self.is_composite()) {
                int64_t off = 0;
                for (const auto& p : self.parts()) {
                    cpu::packed_gemm_t(p.view(), grad_output.data_ptr() + off, S, grad_x.data_ptr(), self.rows(), true);
                    off += p.rows();
                }
            } else {
                cpu::packed_gemm_t(self.view(), grad_output.data_ptr(), S, grad_x.data_ptr());
            }
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor PackedWeight::data_tensor() const {
    if (!impl_->parts.empty()) throw std::runtime_error("data_tensor: composite weight has no single buffer");
    size_t n = static_cast<size_t>(impl_->rows * cpu::packed_row_bytes(impl_->fmt, impl_->cols));
    return Tensor::from_storage(impl_->data, DType::UInt8, {static_cast<int64_t>(n)});
}

Tensor PackedWeight::scales_tensor() const {
    if (!impl_->parts.empty()) throw std::runtime_error("scales_tensor: composite weight has no single buffer");
    int64_t n = cpu::packed_scale_count(impl_->fmt, impl_->rows, impl_->cols, impl_->group);
    if (n == 0) return Tensor::empty({0}, DType::Float16);
    return Tensor::from_storage(impl_->scales, DType::Float16, {n});
}

}  // namespace kan
