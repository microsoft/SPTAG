// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Core/Common/FineGrainedLock.h"
#include "inc/Core/Common/ResidentHashMap.h"
#include "inc/Core/Common/ResidentMemory.h"
#include "inc/Core/Common/WorkerSizeClassPool.h"
#include "inc/Core/ResultIterator.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ReadEpoch.h"
#include "inc/Test.h"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#ifndef _MSC_VER
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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

BOOST_AUTO_TEST_CASE(AdaptiveKnnEmptySeedSearchFilterIteratorAndSaveLoad)
{
    using namespace SPTAG;

    const auto tempRoot =
        std::filesystem::temp_directory_path() /
        ("sptag-adaptive-knn-empty-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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

    const DimensionType dim = 4;
    auto makeMeta = [](std::int64_t tag) {
        auto bytes = ByteArray::Alloc(sizeof(tag));
        std::memcpy(bytes.Data(), &tag, sizeof(tag));
        std::uint64_t offsets[2] = {0, sizeof(tag)};
        auto offArr = ByteArray::Alloc(sizeof(offsets));
        std::memcpy(offArr.Data(), offsets, sizeof(offsets));
        return std::shared_ptr<MetadataSet>(new MemMetadataSet(bytes, offArr, 1));
    };

    auto index = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
    BOOST_REQUIRE(index != nullptr);
    BOOST_REQUIRE(index->SetParameter("IndexAlgoType", "BKT", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("ValueType", "Float", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Dim", "4", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("DistCalcMethod", "Cosine", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("IndexDirectory", tempRoot.string().c_str(), "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "SelectHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Storage", "FILEIO", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Update", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("KnnThreshold", "100", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("TmpDir", tempRoot.string().c_str(), "BuildSSDIndex") == ErrorCode::Success);

    auto emptyVecs = std::make_shared<BasicVectorSet>(ByteArray::c_empty, VectorValueType::Float, dim, 0);
    auto emptyMeta = std::shared_ptr<MetadataSet>(new MemMetadataSet(1024, 1024, sizeof(std::int64_t)));

    BOOST_REQUIRE(index->BuildIndex(emptyVecs, emptyMeta, false) == ErrorCode::Success);
    BOOST_CHECK(index->IsInKnnStage());
    BOOST_CHECK_EQUAL(index->GetNumSamples(), 0);
    BOOST_CHECK_EQUAL(index->GetNumDeleted(), 0);

    std::vector<float> probe{1.0f, 0.0f, 0.0f, 0.0f};
    QueryResult emptyRes(probe.data(), 3, false);
    BOOST_REQUIRE(index->SearchIndex(emptyRes) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(emptyRes.GetResult(0)->VID, -1);
    BOOST_REQUIRE(index->SaveIndex(tempRoot.string()) == ErrorCode::Success);

    const std::vector<std::vector<float>> vecs = {
        {10.0f, 0.0f, 0.0f, 0.0f}, // VID 0: angle 0
        {5.0f, 5.0f, 0.0f, 0.0f},  // VID 1: 45 deg
        {0.0f, 8.0f, 0.0f, 0.0f},  // VID 2: 90 deg
        {-3.0f, 0.0f, 0.0f, 0.0f}, // VID 3: 180 deg
        {9.0f, 1.0f, 0.0f, 0.0f},  // VID 4: small angle
    };
    for (size_t i = 0; i < vecs.size(); ++i)
        BOOST_REQUIRE(index->AddIndex(vecs[i].data(), 1, dim, makeMeta(static_cast<std::int64_t>(100 + i))) ==
                      ErrorCode::Success);

    BOOST_CHECK(index->IsInKnnStage());
    BOOST_CHECK_EQUAL(index->GetNumSamples(), 5);
    BOOST_REQUIRE(index->DeleteIndex(0) == ErrorCode::Success);
    BOOST_CHECK(!index->ContainSample(0));
    BOOST_CHECK_EQUAL(index->GetNumSamples(), 4);
    BOOST_CHECK_EQUAL(index->GetNumDeleted(), 0);

    // Delete by vector value (VID 1) and reset VID 0 back to live
    BOOST_REQUIRE(index->DeleteIndex(vecs[1].data(), 1) == ErrorCode::Success);
    BOOST_CHECK(!index->ContainSample(1));
    auto* spannTyped = dynamic_cast<SPANN::Index<float>*>(index.get());
    BOOST_REQUIRE(spannTyped != nullptr);
    BOOST_REQUIRE(spannTyped->ResetIndex(0) == ErrorCode::Success);
    BOOST_CHECK(index->ContainSample(0));
    BOOST_CHECK_EQUAL(index->GetNumSamples(), 4);

    QueryResult topRes(probe.data(), 3, true, true);
    BOOST_REQUIRE(index->SearchIndex(topRes) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(topRes.GetResult(0)->VID, 0);
    BOOST_CHECK_EQUAL(topRes.GetResult(1)->VID, 4);
    BOOST_CHECK_EQUAL(topRes.GetResult(2)->VID, 2);

    QueryResult filtRes(probe.data(), 2, true);
    BOOST_REQUIRE(index->SearchIndexWithFilter(filtRes, [](const ByteArray& meta) {
        std::int64_t tag = 0;
        if (meta.Length() != sizeof(tag))
            return false;
        std::memcpy(&tag, meta.Data(), sizeof(tag));
        return tag >= 102;
    }) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(filtRes.GetResult(0)->VID, 4);
    BOOST_CHECK_EQUAL(filtRes.GetResult(1)->VID, 2);

    auto iter = index->GetIterator(probe.data(), false);
    BOOST_REQUIRE(iter != nullptr);
    std::vector<SizeType> iterVIDs;
    for (;;)
    {
        auto batch = iter->Next(2);
        if (!batch || batch->GetResultNum() == 0)
            break;
        for (int b = 0; b < batch->GetResultNum(); ++b)
            iterVIDs.push_back(batch->GetResult(b)->VID);
    }
    iter->Close();
    const std::vector<SizeType> expectedIter{0, 4, 2, 3};
    BOOST_CHECK_EQUAL_COLLECTIONS(iterVIDs.begin(), iterVIDs.end(), expectedIter.begin(), expectedIter.end());

    BOOST_REQUIRE(index->SaveIndex(tempRoot.string()) == ErrorCode::Success);
    index.reset();

    std::shared_ptr<VectorIndex> reloaded;
    BOOST_REQUIRE(VectorIndex::LoadIndex(tempRoot.string(), reloaded) == ErrorCode::Success);
    BOOST_REQUIRE(reloaded != nullptr);
    BOOST_CHECK(reloaded->IsInKnnStage());
    BOOST_CHECK_EQUAL(reloaded->GetNumSamples(), 4);
    QueryResult reloadRes(probe.data(), 3, true);
    BOOST_REQUIRE(reloaded->SearchIndex(reloadRes) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(reloadRes.GetResult(0)->VID, 0);
    BOOST_CHECK_EQUAL(reloadRes.GetResult(1)->VID, 4);
    BOOST_CHECK_EQUAL(reloadRes.GetResult(2)->VID, 2);
}

#ifndef _MSC_VER
BOOST_AUTO_TEST_CASE(AdaptiveKnnWalCrashRecoveryAndTornTailTruncate)
{
    using namespace SPTAG;

    const auto tempRoot =
        std::filesystem::temp_directory_path() /
        ("sptag-adaptive-knn-crash-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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

    const DimensionType dim = 4;
    auto makeVec = [&](SizeType idx) {
        return std::vector<float>{static_cast<float>(idx * 10), 1.0f, 2.0f, 3.0f};
    };

    std::vector<float> initial(10 * dim);
    for (SizeType i = 0; i < 10; ++i)
    {
        auto v = makeVec(i);
        std::copy(v.begin(), v.end(), initial.begin() + static_cast<size_t>(i) * dim);
    }

    {
        auto index = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        BOOST_REQUIRE(index != nullptr);
        BOOST_REQUIRE(index->SetParameter("IndexAlgoType", "BKT", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("ValueType", "Float", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("Dim", "4", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("DistCalcMethod", "L2", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("IndexDirectory", tempRoot.string().c_str(), "Base") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("isExecute", "true", "SelectHead") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildHead") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("Storage", "FILEIO", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("Update", "true", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("KnnThreshold", "120", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(index->SetParameter("TmpDir", tempRoot.string().c_str(), "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(index->BuildIndex(initial.data(), 10, dim) == ErrorCode::Success);
        BOOST_REQUIRE(index->SaveIndex(tempRoot.string()) == ErrorCode::Success);
    }

    const pid_t child = ::fork();
    BOOST_REQUIRE_GE(child, 0);
    if (child == 0)
    {
        std::shared_ptr<VectorIndex> crashed;
        if (VectorIndex::LoadIndex(tempRoot.string(), crashed) != ErrorCode::Success || !crashed)
            ::_exit(2);
        for (SizeType i = 10; i < 25; ++i)
        {
            auto v = makeVec(i);
            if (crashed->AddIndex(v.data(), 1, dim, nullptr) != ErrorCode::Success)
                ::_exit(3);
        }
        if (crashed->DeleteIndex(2) != ErrorCode::Success || crashed->DeleteIndex(12) != ErrorCode::Success)
            ::_exit(4);
        // Simulate hard process crash without SaveIndex or destructors.
        ::_exit(0);
    }

    int status = 0;
    BOOST_REQUIRE_EQUAL(::waitpid(child, &status, 0), child);
    BOOST_REQUIRE(WIFEXITED(status));
    BOOST_REQUIRE_EQUAL(WEXITSTATUS(status), 0);

    // Append torn/corrupt tail bytes to knn_wal.bin to simulate power loss mid-record.
    {
        std::ofstream walOut(tempRoot / "knn_wal.bin", std::ios::binary | std::ios::app);
        BOOST_REQUIRE(walOut.good());
        const char tornBytes[7] = {'S', 'K', 'W', '1', 0x01, 0x00, 0x7f};
        walOut.write(tornBytes, sizeof(tornBytes));
    }

    std::shared_ptr<VectorIndex> recovered;
    BOOST_REQUIRE(VectorIndex::LoadIndex(tempRoot.string(), recovered) == ErrorCode::Success);
    BOOST_REQUIRE(recovered != nullptr);
    BOOST_CHECK(recovered->IsInKnnStage());
    BOOST_CHECK_EQUAL(recovered->GetNumSamples(), 23); // 25 inserted - 2 deleted
    BOOST_CHECK(!recovered->ContainSample(2));
    BOOST_CHECK(!recovered->ContainSample(12));

    for (SizeType i = 0; i < 25; ++i)
    {
        auto q = makeVec(i);
        QueryResult res(q.data(), 1, false);
        BOOST_REQUIRE(recovered->SearchIndex(res) == ErrorCode::Success);
        if (i == 2 || i == 12)
            BOOST_CHECK_NE(res.GetResult(0)->VID, i);
        else
            BOOST_CHECK_EQUAL(res.GetResult(0)->VID, i);
    }

    // Verify new appends after torn-WAL truncation persist cleanly too.
    auto v25 = makeVec(25);
    BOOST_REQUIRE(recovered->AddIndex(v25.data(), 1, dim, nullptr) == ErrorCode::Success);
    recovered.reset();

    std::shared_ptr<VectorIndex> recovered2;
    BOOST_REQUIRE(VectorIndex::LoadIndex(tempRoot.string(), recovered2) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(recovered2->GetNumSamples(), 24);
    QueryResult q25(v25.data(), 1, false);
    BOOST_REQUIRE(recovered2->SearchIndex(q25) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(q25.GetResult(0)->VID, 25);
}
#endif

BOOST_AUTO_TEST_CASE(AdaptiveKnnConcurrentPromotionAndNoDowngradeOnDelete)
{
    using namespace SPTAG;

    const auto tempRoot =
        std::filesystem::temp_directory_path() /
        ("sptag-adaptive-knn-promote-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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
    const DimensionType dim = 8;
    auto makeVec = [&](SizeType idx) {
        std::vector<float> v(dim);
        for (DimensionType d = 0; d < dim; ++d)
            v[d] = static_cast<float>(idx * 17 + d) + (d == (idx % dim) ? 25.0f : 0.0f);
        return v;
    };

    const SizeType seedCount = 16;
    std::vector<float> seed(static_cast<size_t>(seedCount) * dim);
    for (SizeType i = 0; i < seedCount; ++i)
    {
        auto v = makeVec(i);
        std::copy(v.begin(), v.end(), seed.begin() + static_cast<size_t>(i) * dim);
    }

    auto index = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
    BOOST_REQUIRE(index != nullptr);
    BOOST_REQUIRE(index->SetParameter("IndexAlgoType", "BKT", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("ValueType", "Float", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Dim", "8", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("DistCalcMethod", "L2", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("IndexDirectory", tempRoot.string().c_str(), "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "SelectHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Ratio", "0.2", "SelectHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Update", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("ReplicaCount", "4", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("InternalResultNum", "32", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("SearchInternalResultNum", "32", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("MaxCheck", "1024", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("KnnThreshold", "96", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("TmpDir", tempRoot.string().c_str(), "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetPostingStore(store) == ErrorCode::Success);
    BOOST_REQUIRE(index->BuildIndex(seed.data(), seedCount, dim) == ErrorCode::Success);
    BOOST_CHECK(index->IsInKnnStage());
    BOOST_CHECK_EQUAL(index->TopologyGeneration(), 0U);

    std::atomic<bool> stopReaders{false};
    std::atomic<bool> failed{false};
    std::vector<std::thread> readers;
    for (int r = 0; r < 3; ++r)
    {
        readers.emplace_back([&, r]() {
            SizeType step = 0;
            while (!stopReaders.load(std::memory_order_acquire))
            {
                auto q = makeVec((r * 7 + step++) % seedCount);
                QueryResult res(q.data(), 5, false);
                if (index->SearchIndex(res) != ErrorCode::Success)
                {
                    failed.store(true, std::memory_order_release);
                    break;
                }
                if ((step % 4) == 0)
                {
                    auto it = index->GetIterator(q.data(), false);
                    if (!it)
                    {
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                    for (int pulled = 0; pulled < 2; ++pulled)
                    {
                        auto batch = it->Next(2);
                        if (!batch || batch->GetResultNum() == 0)
                            break;
                    }
                    it->Close();
                }
            }
        });
    }

    const SizeType totalInserted = 160;
    for (SizeType i = seedCount; i < totalInserted; ++i)
    {
        auto v = makeVec(i);
        SizeType assigned = -1;
        {
            auto guard = index->AcquireMutationScope();
            BOOST_REQUIRE(index->ReserveVectorIDs(1, 1024, assigned) == ErrorCode::Success);
            BOOST_CHECK_EQUAL(assigned, i);
            BOOST_REQUIRE(index->InsertAt(v.data(), 1, dim, assigned) == ErrorCode::Success);
        }
        if (i % 15 == 0)
        {
            auto guard = index->AcquireMutationScope();
            BOOST_REQUIRE(index->DeleteIndex(i - 5) == ErrorCode::Success);
        }
    }

    BOOST_REQUIRE(index->DrainUpdates() == ErrorCode::Success);
    stopReaders.store(true, std::memory_order_release);
    for (auto& t : readers)
        t.join();

    BOOST_CHECK(!failed.load());
    BOOST_CHECK(!index->IsInKnnStage());
    BOOST_CHECK_EQUAL(index->TopologyGeneration(), 1U);

    SizeType hits = 0;
    SizeType liveChecked = 0;
    for (SizeType i = 0; i < totalInserted; ++i)
    {
        const bool wasDeleted = (i + 5 >= seedCount) && ((i + 5) < totalInserted) && (((i + 5) % 15) == 0);
        auto q = makeVec(i);
        QueryResult res(q.data(), 5, false);
        BOOST_REQUIRE(index->SearchIndex(res) == ErrorCode::Success);
        if (wasDeleted)
        {
            for (int k = 0; k < 5; ++k)
                BOOST_CHECK_NE(res.GetResult(k)->VID, i);
        }
        else
        {
            ++liveChecked;
            if (res.GetResult(0)->VID == i)
                ++hits;
        }
    }
    BOOST_CHECK_GE(static_cast<double>(hits) / static_cast<double>(liveChecked), 0.95);

    // Delete 100 live vectors so live count drops well below KnnThreshold=96; verify NO reverse downgrade.
    SizeType deletedExtra = 0;
    for (SizeType i = 0; i < totalInserted && deletedExtra < 100; ++i)
    {
        if (index->ContainSample(i))
        {
            auto guard = index->AcquireMutationScope();
            BOOST_REQUIRE(index->DeleteIndex(i) == ErrorCode::Success);
            ++deletedExtra;
        }
    }
    BOOST_REQUIRE(index->DrainUpdates() == ErrorCode::Success);
    auto* promotedTyped = dynamic_cast<SPANN::Index<float>*>(index.get());
    BOOST_REQUIRE(promotedTyped != nullptr);
    BOOST_CHECK_LT(promotedTyped->GetNumSamples(0), 96);
    BOOST_CHECK(!index->IsInKnnStage());
    BOOST_CHECK_EQUAL(index->TopologyGeneration(), 1U);
}

BOOST_AUTO_TEST_SUITE_END()
