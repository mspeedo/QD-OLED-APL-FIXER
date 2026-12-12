#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace bench12 {
// Same primitive order as each BLAS geometry. The first six records are
// offsets indexed by InstanceID + GeometryIndex (terrain, rock, two tree LODs
// with separate bark and leaf sections). All instances share the same data.
struct RtNormals {
    using Triangle = std::array<uint32_t, 3>;
    std::vector<Triangle> records = std::vector<Triangle>(6);
    static uint32_t pack(const float* n) {
        auto quantize = [](float x) {
            return uint32_t(std::clamp(x * 0.5f + 0.5f, 0.f, 1.f) * 1023.f + 0.5f);
        };
        return quantize(n[0]) | (quantize(n[1]) << 10) | (quantize(n[2]) << 20);
    }
    template<class Vertex>
    void append(unsigned section, const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices) {
        records.at(section)[0] = uint32_t(records.size());
        for (size_t i = 0; i + 2 < indices.size(); i += 3)
            records.push_back({ pack(vertices[indices[i]].norm), pack(vertices[indices[i+1]].norm),
                                pack(vertices[indices[i+2]].norm) });
    }
};
static_assert(sizeof(RtNormals::Triangle) == 12, "Match StructuredBuffer<uint3>");
}
