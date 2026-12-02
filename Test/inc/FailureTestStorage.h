// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "inc/FailureTestAPI.h"
#include "inc/Helper/KeyValueIO.h"

#include <memory>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace SPTAG::FailureTest {

// Decorates a real backend. Unarmed calls retain the backend's batching,
// atomicity and error codes; this is not an in-memory replacement store.
class FaultStorage final : public Helper::KeyValueIO {
    using Timeout = const std::chrono::microseconds&;
    using Requests = std::vector<Helper::AsyncReadRequest>*;
    using Buffer = Helper::PageBuffer<std::uint8_t>;
    std::shared_ptr<Helper::KeyValueIO> m_inner;
    bool m_partialBatch;

    template <typename F>
    ErrorCode Invoke(const char* operation, std::int64_t subject, F call) {
        const std::string point = std::string("storage.") + operation;
        if (Hit((point + ".before").c_str(), subject)) return ErrorCode::DiskIOFail;
        auto ec = call();
        if (ec == ErrorCode::Success && Hit((point + ".after").c_str(), subject))
            return ErrorCode::DiskIOFail;
        return ec;
    }

public:
    explicit FaultStorage(std::shared_ptr<Helper::KeyValueIO> inner, bool partialBatch = false)
        : m_inner(std::move(inner)), m_partialBatch(partialBatch) {
        if (!m_inner) throw std::invalid_argument("FaultStorage requires a real backend");
    }
    void ShutDown() override { m_inner->ShutDown(); }
    bool Available() override { return m_inner->Available(); }
    ErrorCode Get(const std::string& k, std::string* v, Timeout t, Requests r) override {
        return Invoke("get-string", -1, [&] { return m_inner->Get(k, v, t, r); });
    }
    ErrorCode Get(SizeType k, std::string* v, Timeout t, Requests r) override {
        return Invoke("get", k, [&] { return m_inner->Get(k, v, t, r); });
    }
    ErrorCode Get(SizeType k, Buffer& v, Timeout t, Requests r, bool cache = true) override {
        return Invoke("get", k, [&] { return m_inner->Get(k, v, t, r, cache); });
    }
    ErrorCode MultiGet(const std::vector<SizeType>& k, std::vector<Buffer>& v,
                       Timeout t, Requests r) override {
        return Invoke("multiget", -1, [&] { return m_inner->MultiGet(k, v, t, r); });
    }
    ErrorCode MultiGet(const std::vector<SizeType>& k, std::vector<std::string>* v,
                       Timeout t, Requests r) override {
        return Invoke("multiget", -1, [&] { return m_inner->MultiGet(k, v, t, r); });
    }
    ErrorCode MultiGet(const std::vector<std::string>& k, std::vector<std::string>* v,
                       Timeout t, Requests r) override {
        return Invoke("multiget-string", -1, [&] { return m_inner->MultiGet(k, v, t, r); });
    }
    ErrorCode Put(const std::string& k, const std::string& v, Timeout t, Requests r) override {
        return Invoke("put-string", -1, [&] { return m_inner->Put(k, v, t, r); });
    }
    ErrorCode Put(SizeType k, const std::string& v, Timeout t, Requests r) override {
        return Invoke("put", k, [&] { return m_inner->Put(k, v, t, r); });
    }
    ErrorCode MultiPut(const std::vector<std::string>& k, const std::vector<std::string>& v,
                       Timeout t, Requests r) override {
        return Invoke("multiput", -1, [&] { return m_inner->MultiPut(k, v, t, r); });
    }
    ErrorCode MultiDelete(const std::vector<std::string>& k, Timeout t) override {
        return Invoke("multidelete", -1, [&] { return m_inner->MultiDelete(k, t); });
    }
    ErrorCode CompareAndSwap(const std::string& k, const std::string& v, bool absent,
                             const std::string& previous, Timeout t, Requests r,
                             bool* swapped, bool* actualAbsent, std::string* actual) override {
        if (k == "vm:0" && v.size() == sizeof(SizeType)) {
            SizeType watermark;
            std::memcpy(&watermark, v.data(), sizeof(watermark));
            if (Hit("storage.version-max-cas.before", watermark)) return ErrorCode::DiskIOFail;
        }
        return Invoke("cas", -1, [&] {
            return m_inner->CompareAndSwap(k, v, absent, previous, t, r,
                                           swapped, actualAbsent, actual);
        });
    }
    ErrorCode Merge(SizeType k, const std::string& v, Timeout t, Requests r, int& size) override {
        return Invoke("merge", k, [&] { return m_inner->Merge(k, v, t, r, size); });
    }
    ErrorCode MergeWithCAS(SizeType k, const std::string& v, Timeout t, Requests r, int& size) override {
        return Invoke("merge-cas", k, [&] { return m_inner->MergeWithCAS(k, v, t, r, size); });
    }
    ErrorCode MultiMerge(const std::vector<SizeType>& k, const std::vector<std::string>& v,
                         Timeout t, Requests r, std::vector<int>& sizes) override {
        return Invoke("multimerge", -1, [&] {
            // Explicit partial-commit model, not a claim about backend atomicity.
            if (k.size() >= 2 && k.size() == v.size() &&
                (m_partialBatch || Hit("storage.multimerge.partial"))) {
                sizes.assign(k.size(), 0);
                auto ec = m_inner->Merge(k.front(), v.front(), t, r, sizes.front());
                if (ec != ErrorCode::Success) return ec;
                Hit("storage.multimerge.partial-written", k.front());
                return ErrorCode::Fail;
            }
            return m_inner->MultiMerge(k, v, t, r, sizes);
        });
    }
    ErrorCode Delete(SizeType k) override {
        return Invoke("delete", k, [&] { return m_inner->Delete(k); });
    }
    ErrorCode DeleteRange(SizeType first, SizeType last) override {
        return Invoke("delete-range", first, [&] { return m_inner->DeleteRange(first, last); });
    }
    ErrorCode Checkpoint(std::string prefix) override {
        return Invoke("checkpoint", -1, [&] { return m_inner->Checkpoint(prefix); });
    }
    ErrorCode ScanPrefix(const std::string& prefix,
                         std::vector<std::pair<std::string, std::string>>& out,
                         std::size_t maximum = 0) override {
        return m_inner->ScanPrefix(prefix, out, maximum);
    }
    ErrorCode StartToScan(SizeType& k, std::string* v) override { return m_inner->StartToScan(k, v); }
    ErrorCode NextToScan(SizeType& k, std::string* v) override { return m_inner->NextToScan(k, v); }
    ErrorCode Check(SizeType k, std::vector<std::uint8_t>* visited) override {
        return m_inner->Check(k, visited);
    }
    void ForceCompaction() override { m_inner->ForceCompaction(); }
    void GetStat() override { m_inner->GetStat(); }
    std::int64_t GetNumBlocks() override { return m_inner->GetNumBlocks(); }
    std::int64_t GetApproximateMemoryUsage() override { return m_inner->GetApproximateMemoryUsage(); }
    void LogAsyncWaitStatsAndReset(int layer) override { m_inner->LogAsyncWaitStatsAndReset(layer); }
};
} // namespace SPTAG::FailureTest
