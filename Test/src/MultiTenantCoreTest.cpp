// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Core/Common/FineGrainedLock.h"
#include "inc/Core/Common/ResidentHashMap.h"
#include "inc/Core/Common/ResidentMemory.h"
#include "inc/Core/Common/WorkerSizeClassPool.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ReadEpoch.h"
#include "inc/Test.h"

#include <atomic>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace
{
class InMemoryPostingStore : public SPTAG::Helper::KeyValueIO
{
    mutable std::shared_mutex m_mutex;
    std::map<SPTAG::SizeType, std::string> m_data;

  public:
    void ShutDown() override
    {
    }
    bool Available() override
    {
        return true;
    }
    bool CompletesRequestsBeforeReturn() const override
    {
        return true;
    }
    SPTAG::Storage GetStorageType() const override
    {
        return SPTAG::Storage::FILEIO;
    }
    SPTAG::ErrorCode Get(const SPTAG::SizeType key, std::string *value, const std::chrono::microseconds &,
                         std::vector<SPTAG::Helper::AsyncReadRequest> * = nullptr) override
    {
        std::shared_lock<std::shared_mutex> lock(m_mutex);
        auto it = m_data.find(key);
        if (it == m_data.end())
            return SPTAG::ErrorCode::Key_NotFound;
        if (value)
            *value = it->second;
        return SPTAG::ErrorCode::Success;
    }
    SPTAG::ErrorCode Get(const SPTAG::SizeType key, SPTAG::Helper::PageBuffer<std::uint8_t> &value,
                         const std::chrono::microseconds &, std::vector<SPTAG::Helper::AsyncReadRequest> * = nullptr,
                         bool = false) override
    {
        std::shared_lock<std::shared_mutex> lock(m_mutex);
        auto it = m_data.find(key);
        if (it == m_data.end())
        {
            value.SetAvailableSize(0);
            return SPTAG::ErrorCode::Key_NotFound;
        }
        value.ReservePageBuffer(it->second.size());
        if (!it->second.empty())
            std::memcpy(value.GetBuffer(), it->second.data(), it->second.size());
        value.SetAvailableSize(it->second.size());
        return SPTAG::ErrorCode::Success;
    }
    SPTAG::ErrorCode MultiGet(const std::vector<SPTAG::SizeType> &keys, std::vector<std::string> *values,
                              const std::chrono::microseconds &,
                              std::vector<SPTAG::Helper::AsyncReadRequest> * = nullptr) override
    {
        if (!values)
            return SPTAG::ErrorCode::Fail;
        std::shared_lock<std::shared_mutex> lock(m_mutex);
        values->assign(keys.size(), std::string());
        for (size_t i = 0; i < keys.size(); ++i)
        {
            auto it = m_data.find(keys[i]);
            if (it != m_data.end())
                (*values)[i] = it->second;
        }
        return SPTAG::ErrorCode::Success;
    }
    SPTAG::ErrorCode MultiGet(const std::vector<SPTAG::SizeType> &keys,
                              std::vector<SPTAG::Helper::PageBuffer<std::uint8_t>> &values,
                              const std::chrono::microseconds &,
                              std::vector<SPTAG::Helper::AsyncReadRequest> * = nullptr) override
    {
        std::shared_lock<std::shared_mutex> lock(m_mutex);
        if (values.size() < keys.size())
            values.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i)
        {
            auto it = m_data.find(keys[i]);
            if (it == m_data.end())
            {
                values[i].SetAvailableSize(0);
                continue;
            }
            values[i].ReservePageBuffer(it->second.size());
            if (!it->second.empty())
                std::memcpy(values[i].GetBuffer(), it->second.data(), it->second.size());
            values[i].SetAvailableSize(it->second.size());
        }
        return SPTAG::ErrorCode::Success;
    }
    SPTAG::ErrorCode Put(const SPTAG::SizeType key, const std::string &value, const std::chrono::microseconds &,
                         std::vector<SPTAG::Helper::AsyncReadRequest> * = nullptr) override
    {
        std::unique_lock<std::shared_mutex> lock(m_mutex);
        m_data[key] = value;
        return SPTAG::ErrorCode::Success;
    }
    SPTAG::ErrorCode MergeWithCAS(const SPTAG::SizeType key, const std::string &value,
                                  const std::chrono::microseconds &timeout,
                                  std::vector<SPTAG::Helper::AsyncReadRequest> *reqs, int &size) override
    {
        return Merge(key, value, timeout, reqs, size);
    }
    SPTAG::ErrorCode Merge(const SPTAG::SizeType key, const std::string &value, const std::chrono::microseconds &,
                           std::vector<SPTAG::Helper::AsyncReadRequest> *, int &size) override
    {
        std::unique_lock<std::shared_mutex> lock(m_mutex);
        auto &entry = m_data[key];
        entry.append(value);
        size = static_cast<int>(entry.size());
        return SPTAG::ErrorCode::Success;
    }
    SPTAG::ErrorCode Delete(SPTAG::SizeType key) override
    {
        std::unique_lock<std::shared_mutex> lock(m_mutex);
        m_data.erase(key);
        return SPTAG::ErrorCode::Success;
    }
};
} // namespace

BOOST_AUTO_TEST_SUITE(MultiTenantCoreTest)

BOOST_AUTO_TEST_CASE(ResidentMemoryLocksAndEpochsBehaveCorrectly)
{
    using namespace SPTAG;
    using namespace SPTAG::COMMON;

    ResidentMemory pool(2ULL << 20);
    auto account = pool.CreateAccount();

    {
        ResidentMemory::Scope scope(account);
        FineGrainedLock mutexes;
        FineGrainedRWLock rwLocks;
        BOOST_CHECK_EQUAL(account->GetStats().allocatedBytes, 0U);
        BOOST_CHECK_GT(mutexes.ResidentGrowthBytes(), 0U);
        BOOST_CHECK_GT(rwLocks.ResidentGrowthBytes(64), 0U);

        {
            std::lock_guard<std::mutex> g(mutexes[7]);
            std::unique_lock<std::shared_timed_mutex> wg(rwLocks[42]);
        }
        BOOST_CHECK_EQUAL(mutexes.ResidentGrowthBytes(), 0U);
        BOOST_CHECK_GT(account->GetStats().allocatedBytes, 0U);

        ResidentHashMap<SizeType, int> map;
        for (SizeType i = 0; i < 128; ++i)
            map.Set(i, i * 3);
        int value = -1;
        BOOST_CHECK(map.Get(17, value));
        BOOST_CHECK_EQUAL(value, 51);
        BOOST_CHECK(map.erase(17));
        BOOST_CHECK(!map.Get(17, value));
    }
    BOOST_CHECK_EQUAL(account->GetStats().allocatedBytes, 0U);

    SPANN::ReadEpoch epochs;
    int token = 0;
    {
        auto guard = std::make_unique<SPANN::ReadEpoch::Guard>(epochs);
        guard->SetOwner(&token);
        BOOST_CHECK(epochs.Active(&token));
        const auto retired = epochs.Advance();
        std::atomic<bool> drained{false};
        std::thread waiter([&] {
            epochs.Wait(retired);
            drained.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        BOOST_CHECK(!drained.load());
        guard.reset();
        waiter.join();
        BOOST_CHECK(drained.load());
    }
}

BOOST_AUTO_TEST_CASE(ManagedSPANNIndexReloadAndUpdatesRespectResidentScope)
{
    using namespace SPTAG;
    const auto tempRoot = std::filesystem::temp_directory_path() /
                          ("sptag-mt-core-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(tempRoot);
    struct Cleanup
    {
        std::filesystem::path dir;
        ~Cleanup()
        {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{tempRoot};

    auto store = std::make_shared<InMemoryPostingStore>();
    const DimensionType dim = 4;
    const SizeType baseCount = 64;
    std::vector<float> seed(static_cast<size_t>(baseCount) * dim);
    for (SizeType i = 0; i < baseCount; ++i)
        for (DimensionType d = 0; d < dim; ++d)
            seed[static_cast<size_t>(i) * dim + d] = static_cast<float>(i * 10 + d);

    {
        auto index = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        BOOST_REQUIRE(index != nullptr);
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("IndexAlgoType", "BKT", "Base")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("ValueType", "Float", "Base")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("Dim", "4", "Base")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("DistCalcMethod", "L2", "Base")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("IndexDirectory", tempRoot.string().c_str(), "Base")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("DataBlockSize", "128", "Base")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("DataCapacity", "512", "Base")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("isExecute", "true", "SelectHead")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("isExecute", "true", "BuildHead")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("DataBlockSize", "128", "BuildHead")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("DataCapacity", "512", "BuildHead")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("isExecute", "true", "BuildSSDIndex")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetParameter("TmpDir", tempRoot.string().c_str(), "BuildSSDIndex")),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SetPostingStore(store)), static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->BuildIndex(seed.data(), baseCount, dim)),
                          static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(static_cast<int>(index->SaveIndex(tempRoot.string())), static_cast<int>(ErrorCode::Success));
    }

    COMMON::ResidentMemory memory(32ULL << 20);
    auto account = memory.CreateAccount();
    {
        COMMON::ResidentMemory::Scope scope(account);
        std::shared_ptr<VectorIndex> loaded;
        BOOST_REQUIRE_EQUAL(static_cast<int>(VectorIndex::LoadIndex(tempRoot.string(), loaded, store)),
                            static_cast<int>(ErrorCode::Success));
        BOOST_REQUIRE(loaded != nullptr);
        BOOST_CHECK_EQUAL(static_cast<int>(loaded->PrepareResidentReads()), static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_GT(account->GetStats().allocatedBytes, 0U);

        std::vector<float> inserted{999.0f, 999.0f, 999.0f, 999.0f};
        COMMON::ResidentMemory::Reservation reservation;
        const auto needed = loaded->ResidentGrowthBytes(1);
        BOOST_REQUIRE_EQUAL(
            static_cast<int>(account->Reserve(needed, std::chrono::milliseconds(0), reservation)),
            static_cast<int>(COMMON::ResidentMemory::Admission::Success));
        {
            COMMON::ResidentMemory::Scope creditScope(account, &reservation);
            BOOST_CHECK_EQUAL(static_cast<int>(loaded->PrepareResidentGrowth(1)),
                              static_cast<int>(ErrorCode::Success));
            SizeType first = -1;
            BOOST_CHECK_EQUAL(static_cast<int>(loaded->ReserveVectorIDs(1, 512, first)),
                              static_cast<int>(ErrorCode::Success));
            BOOST_CHECK_EQUAL(first, baseCount);
            BOOST_CHECK_EQUAL(static_cast<int>(loaded->InsertAt(inserted.data(), 1, dim, first)),
                              static_cast<int>(ErrorCode::Success));
            BOOST_CHECK_EQUAL(static_cast<int>(loaded->DrainUpdates()), static_cast<int>(ErrorCode::Success));
        }

        QueryResult query(inserted.data(), 3, false);
        BOOST_CHECK_EQUAL(static_cast<int>(loaded->SearchIndex(query)), static_cast<int>(ErrorCode::Success));
        BOOST_CHECK_EQUAL(query.GetResult(0)->VID, baseCount);
    }
    BOOST_CHECK_EQUAL(account->GetStats().allocatedBytes, 0U);
}

BOOST_AUTO_TEST_SUITE_END()
