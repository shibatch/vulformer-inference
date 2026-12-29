#pragma once

#include <stdexcept>
#include <string>

namespace vulformer {

enum class PagedAttentionExecutionDomainKind {
    CpuNuma,
    Gpu,
};

struct PagedAttentionExecutionDomain {
    PagedAttentionExecutionDomainKind kind = PagedAttentionExecutionDomainKind::CpuNuma;
    int index = 0;

    void validate() const;
    std::string to_string() const;

    bool operator==(const PagedAttentionExecutionDomain& other) const {
        return kind == other.kind && index == other.index;
    }
    bool operator!=(const PagedAttentionExecutionDomain& other) const {
        return !(*this == other);
    }
    bool operator<(const PagedAttentionExecutionDomain& other) const {
        if (kind != other.kind) return kind < other.kind;
        return index < other.index;
    }
};

inline constexpr const char* paged_attention_execution_domain_kind_name(PagedAttentionExecutionDomainKind kind) {
    switch (kind) {
        case PagedAttentionExecutionDomainKind::CpuNuma: return "CpuNuma";
        case PagedAttentionExecutionDomainKind::Gpu: return "Gpu";
    }
    return "Unknown";
}

inline void PagedAttentionExecutionDomain::validate() const {
    if (kind != PagedAttentionExecutionDomainKind::CpuNuma &&
        kind != PagedAttentionExecutionDomainKind::Gpu) {
        throw std::runtime_error("PagedAttentionExecutionDomain: unknown kind");
    }
    if (index < 0) {
        throw std::runtime_error("PagedAttentionExecutionDomain: index must be non-negative");
    }
}

inline std::string PagedAttentionExecutionDomain::to_string() const {
    return std::string(paged_attention_execution_domain_kind_name(kind)) + "(" + std::to_string(index) + ")";
}

} // namespace vulformer
