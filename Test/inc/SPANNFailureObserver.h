// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "inc/FailureTestAPI.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ExtraDynamicSearcher.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace SPTAG::FailureTest {

// Plain-vector fixtures only. Caller establishes a no-writer boundary and
// supplies the original backend, not its fault-injecting decorator.
template <typename T>
nlohmann::json ObserveSPANN(SPANN::Index<T>& index, SPANN::ExtraDynamicSearcher<T>& extra,
                            Helper::KeyValueIO& storage, DimensionType dimension,
                            const char* boundary, bool includePhysicalKV = false) {
    using Json = nlohmann::json;
    if (dimension <= 0 || boundary == nullptr || *boundary == '\0')
        throw std::invalid_argument("SPANN observation requires dimension and boundary");
    const auto check = [](ErrorCode code) {
        if (code != ErrorCode::Success)
            throw std::runtime_error("SPANN observation failed: " + std::to_string(int(code)));
    };
    std::vector<SizeType> heads;
    check(index.GetHeadIndexMapping(1, heads));
    std::sort(heads.begin(), heads.end());
    Json result{{"boundary", boundary}, {"heads", heads},
                {"head_mapping", Json::array()}, {"metadata", Json::array()},
                {"postings", Json::object()}};
    for (const auto& head : index.InspectHeadsForTest())
        result["head_mapping"].push_back({{"local_id", head.localID}, {"global_id", head.globalID},
                                          {"alive", head.alive}, {"vector", Hex(head.vector)}});
    if (auto* metadata = index.GetMetadata()) {
        for (SizeType i = 0; i < metadata->Count(); ++i) {
            auto bytes = metadata->GetMetadataCopy(i);
            result["metadata"].push_back(Hex(std::string(
                reinterpret_cast<const char*>(bytes.Data()), bytes.Length())));
        }
    }
    if (includePhysicalKV) {
        auto snapshot = InspectState(boundary, [&] {
            std::vector<std::pair<std::string, std::string>> values;
            check(storage.ScanPrefix("", values));
            return values;
        });
        result["kv"] = Json::array();
        for (const auto& kv : snapshot.values)
            result["kv"].push_back({Hex(kv.first), Hex(kv.second)});
    }
    const size_t recordSize = sizeof(SizeType) + 1 + dimension * sizeof(T);
    for (auto head : heads) {
        std::string posting;
        auto ec = storage.Get(extra.DBKey(head), &posting, MaxTimeout, nullptr);
        if (ec == ErrorCode::Key_NotFound) {
            result["missing_postings"].push_back(head);
            result["postings"][std::to_string(head)] = Json::array();
            continue;
        }
        check(ec);
        if (posting.size() % recordSize != 0) throw std::runtime_error("misaligned posting");
        Json records = Json::array();
        for (size_t offset = 0; offset < posting.size(); offset += recordSize) {
            SizeType vid;
            std::memcpy(&vid, posting.data() + offset, sizeof(vid));
            auto version = static_cast<std::uint8_t>(posting[offset + sizeof(vid)]);
            records.push_back({{"vid", vid}, {"version", version},
                {"current_version", extra.InspectVersionForTest(vid)},
                {"deleted", extra.InspectDeletedForTest(vid)},
                {"record", Hex(posting.substr(offset, recordSize))}});
        }
        result["postings"][std::to_string(head)] = std::move(records);
    }
    return result;
}
} // namespace SPTAG::FailureTest
