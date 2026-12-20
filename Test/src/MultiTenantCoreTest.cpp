// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Core/Common/FineGrainedLock.h"
#include "inc/Core/Common/PQQuantizer.h"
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
#include <sys/stat.h>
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

#ifndef _MSC_VER
BOOST_AUTO_TEST_CASE(AdaptiveKnnExportIsolationMetadataWalAndDefaultStoragePromotion)
{
    using namespace SPTAG;

    const auto tempRoot =
        std::filesystem::temp_directory_path() /
        ("sptag-adaptive-knn-meta-wal-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto exportFile = tempRoot.parent_path() / (tempRoot.filename().string() + ".exported.bin");
    std::filesystem::create_directories(tempRoot);
    struct Cleanup
    {
        std::filesystem::path dir;
        std::filesystem::path file;
        ~Cleanup()
        {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            std::filesystem::remove(file, ec);
        }
    } cleanup{tempRoot, exportFile};

    const DimensionType dim = 8;
    auto makeVec = [&](SizeType idx) {
        std::vector<float> v(dim);
        for (DimensionType d = 0; d < dim; ++d)
            v[d] = static_cast<float>(idx * 23 + d) + (d == (idx % dim) ? 40.0f : 0.0f);
        return v;
    };
    auto makeSingleMeta = [](const std::string& s) -> std::shared_ptr<MetadataSet> {
        ByteArray data = ByteArray::Alloc(s.size());
        std::memcpy(data.Data(), s.data(), s.size());
        ByteArray offsets = ByteArray::Alloc(sizeof(std::uint64_t) * 2);
        auto* offPtr = reinterpret_cast<std::uint64_t*>(offsets.Data());
        offPtr[0] = 0;
        offPtr[1] = s.size();
        return std::make_shared<MemMetadataSet>(data, offsets, 1);
    };

    // Build with 4 seed vectors + metadata, leaving Storage at its default (STATIC -> auto-upgraded to FILEIO).
    std::string exportedConfig;
    std::vector<ByteArray> exportedBlobs;
    {
        std::vector<float> seeds(4 * dim);
        std::string allMeta;
        std::vector<std::uint64_t> offsets = {0};
        for (SizeType i = 0; i < 4; ++i)
        {
            auto v = makeVec(i);
            std::copy(v.begin(), v.end(), seeds.begin() + static_cast<std::size_t>(i) * dim);
            std::string m = "meta_" + std::to_string(i);
            allMeta += m;
            offsets.push_back(allMeta.size());
        }
        ByteArray metaBytes = ByteArray::Alloc(allMeta.size());
        std::memcpy(metaBytes.Data(), allMeta.data(), allMeta.size());
        ByteArray offBytes = ByteArray::Alloc(offsets.size() * sizeof(std::uint64_t));
        std::memcpy(offBytes.Data(), offsets.data(), offBytes.Length());
        auto seedMeta = std::make_shared<MemMetadataSet>(metaBytes, offBytes, 4, 1024, 100000, 16);
        auto seedSet = std::make_shared<BasicVectorSet>(
            ByteArray(reinterpret_cast<std::uint8_t*>(seeds.data()), seeds.size() * sizeof(float), false),
            VectorValueType::Float, dim, 4);

        auto idx = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        BOOST_REQUIRE(idx != nullptr);
        BOOST_REQUIRE(idx->SetParameter("IndexAlgoType", "BKT", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("ValueType", "Float", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("Dim", "8", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("DistCalcMethod", "L2", "Base") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("IndexDirectory", tempRoot.string().c_str(), "Base") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("isExecute", "true", "SelectHead") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("Ratio", "0.25", "SelectHead") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("isExecute", "true", "BuildHead") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("isExecute", "true", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("Update", "true", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("ReplicaCount", "2", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("InternalResultNum", "16", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("SearchInternalResultNum", "16", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("MaxCheck", "512", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("KnnThreshold", "64", "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->SetParameter("TmpDir", tempRoot.string().c_str(), "BuildSSDIndex") == ErrorCode::Success);
        BOOST_REQUIRE(idx->BuildIndex(seedSet, seedMeta, true, false, false) == ErrorCode::Success);
        BOOST_CHECK(idx->IsInKnnStage());

        // Append VIDs 4 and 5 with metadata (logged only to knn_wal.bin, NOT yet checkpointed to knn_vectors.bin).
        for (SizeType i = 4; i < 6; ++i)
        {
            auto v = makeVec(i);
            BOOST_REQUIRE(idx->AddIndex(v.data(), 1, dim, makeSingleMeta("meta_" + std::to_string(i)), true) ==
                          ErrorCode::Success);
        }
        const auto walPath = tempRoot / "knn_wal.bin";
        BOOST_REQUIRE(std::filesystem::exists(walPath));
        const auto walBytesBeforeExport = std::filesystem::file_size(walPath);
        BOOST_CHECK_GT(walBytesBeforeExport, 0U);

        // Export to memory blobs and single file: MUST NOT truncate tempRoot/knn_wal.bin!
        auto bufSizes = idx->CalculateBufferSize();
        BOOST_REQUIRE(bufSizes != nullptr);
        for (std::uint64_t sz : *bufSizes)
        {
            exportedBlobs.push_back(ByteArray::Alloc(sz));
        }
        BOOST_REQUIRE(idx->SaveIndex(exportedConfig, exportedBlobs) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(std::filesystem::file_size(walPath), walBytesBeforeExport);
        BOOST_REQUIRE(idx->SaveIndexToFile(exportFile.string()) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(std::filesystem::file_size(walPath), walBytesBeforeExport);
    }

    // Fork a child that appends VIDs 6..9 with metadata, deletes VID 1, resets VID 1, deletes VID 2, and crashes.
    const pid_t child = ::fork();
    BOOST_REQUIRE_GE(child, 0);
    if (child == 0)
    {
        std::shared_ptr<VectorIndex> crashIdx;
        if (VectorIndex::LoadIndex(tempRoot.string(), crashIdx) != ErrorCode::Success || !crashIdx)
            _exit(2);
        for (SizeType i = 6; i < 10; ++i)
        {
            auto v = makeVec(i);
            if (crashIdx->AddIndex(v.data(), 1, dim, makeSingleMeta("meta_" + std::to_string(i)), true) !=
                ErrorCode::Success)
                _exit(3);
        }
        if (crashIdx->DeleteIndex(1) != ErrorCode::Success)
            _exit(4);
        if (crashIdx->ResetIndex(1) != ErrorCode::Success)
            _exit(5);
        if (crashIdx->DeleteIndex(2) != ErrorCode::Success)
            _exit(6);
        _exit(0);
    }
    int status = 0;
    BOOST_REQUIRE_EQUAL(::waitpid(child, &status, 0), child);
    BOOST_REQUIRE(WIFEXITED(status));
    BOOST_REQUIRE_EQUAL(WEXITSTATUS(status), 0);

    // Load exported single-file archive and memory blobs: must stay isolated at 6 samples and NOT replay tempRoot/knn_wal.bin!
    {
        std::shared_ptr<VectorIndex> fromArchive;
        BOOST_REQUIRE(VectorIndex::LoadIndexFromFile(exportFile.string(), fromArchive) == ErrorCode::Success);
        BOOST_REQUIRE(fromArchive != nullptr);
        BOOST_CHECK_EQUAL(fromArchive->GetNumSamples(), 6);
        BOOST_CHECK(fromArchive->GetParameter("IndexDirectory", "Base").empty());

        std::shared_ptr<VectorIndex> fromBlobs;
        BOOST_REQUIRE(VectorIndex::LoadIndex(exportedConfig, exportedBlobs, fromBlobs) == ErrorCode::Success);
        BOOST_REQUIRE(fromBlobs != nullptr);
        BOOST_CHECK_EQUAL(fromBlobs->GetNumSamples(), 6);
        BOOST_CHECK(fromBlobs->GetParameter("IndexDirectory", "Base").empty());
    }

    // Recover directory index: must recover all 10 vectors (9 live, VID 2 deleted, VID 1 reset) + all metadata!
    std::shared_ptr<VectorIndex> recovered;
    BOOST_REQUIRE(VectorIndex::LoadIndex(tempRoot.string(), recovered) == ErrorCode::Success);
    BOOST_REQUIRE(recovered != nullptr);
    BOOST_CHECK(recovered->IsInKnnStage());
    BOOST_CHECK_EQUAL(recovered->GetNumSamples(), 9);
    BOOST_CHECK(recovered->ContainSample(1));
    BOOST_CHECK(!recovered->ContainSample(2));
    for (SizeType i = 0; i < 10; ++i)
    {
        if (i == 2)
            continue;
        auto q = makeVec(i);
        QueryResult res(q.data(), 1, true);
        BOOST_REQUIRE(recovered->SearchIndex(res) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(res.GetResult(0)->VID, i);
        const ByteArray meta = res.GetMetadata(0);
        const std::string gotMeta(reinterpret_cast<const char*>(meta.Data()), meta.Length());
        BOOST_CHECK_EQUAL(gotMeta, "meta_" + std::to_string(i));
    }
    // Verify MetaMapping recovered from knn_wal.bin works for metadata-keyed DeleteIndex + ResetIndex,
    // duplicate-key replacement in AddIndex (both single and intra-batch), generation-switched SaveIndex,
    // and WAL recovery on top of knn_ckpt_1 + knn_wal_1.bin!
    {
        std::string key8 = "meta_8";
        BOOST_CHECK(recovered->DeleteIndex(
                        ByteArray(reinterpret_cast<std::uint8_t*>(key8.data()), key8.size(), false)) ==
                    ErrorCode::Success);
        BOOST_CHECK(!recovered->ContainSample(8));
        BOOST_CHECK(recovered->ResetIndex(8) == ErrorCode::Success);
        BOOST_CHECK(recovered->ContainSample(8));

        // Replace existing "meta_3" with VID 10 (must NOT deadlock m_knnMutex and must mark VID 3 deleted).
        auto v10 = makeVec(10);
        BOOST_REQUIRE(recovered->AddIndex(v10.data(), 1, dim, makeSingleMeta("meta_3"), true) == ErrorCode::Success);
        BOOST_CHECK(!recovered->ContainSample(3));
        BOOST_CHECK(recovered->ContainSample(10));

        // Intra-batch duplicate key ("dup_batch" twice at VIDs 11 and 12 -> VID 11 deleted, VID 12 live).
        std::vector<float> dupVecs(2 * dim);
        auto v11 = makeVec(11);
        auto v12 = makeVec(12);
        std::copy(v11.begin(), v11.end(), dupVecs.begin());
        std::copy(v12.begin(), v12.end(), dupVecs.begin() + dim);
        const std::string dupPayload = "dup_batchdup_batch";
        std::vector<std::uint64_t> dupOffsets = {0, 9, 18};
        ByteArray dupBytes = ByteArray::Alloc(dupPayload.size());
        std::memcpy(dupBytes.Data(), dupPayload.data(), dupPayload.size());
        ByteArray dupOffBytes = ByteArray::Alloc(dupOffsets.size() * sizeof(std::uint64_t));
        std::memcpy(dupOffBytes.Data(), dupOffsets.data(), dupOffBytes.Length());
        auto dupMeta = std::make_shared<MemMetadataSet>(dupBytes, dupOffBytes, 2);
        BOOST_REQUIRE(recovered->AddIndex(dupVecs.data(), 2, dim, dupMeta, true) == ErrorCode::Success);
        BOOST_CHECK(!recovered->ContainSample(11));
        BOOST_CHECK(recovered->ContainSample(12));

        // SaveIndex(tempRoot) rotates atomically to knn_ckpt_1/ + knn_wal_1.bin and retires gen-0 files.
        BOOST_REQUIRE(recovered->SaveIndex(tempRoot.string()) == ErrorCode::Success);
        BOOST_CHECK(std::filesystem::exists(tempRoot / "knn_ckpt_1" / "knn_vectors.bin"));
        BOOST_CHECK(std::filesystem::exists(tempRoot / "knn_wal_1.bin"));
        BOOST_CHECK(!std::filesystem::exists(tempRoot / "knn_vectors.bin"));

        // Append VID 13 replacing "meta_4" into knn_wal_1.bin and verify crash recovery!
        const pid_t child2 = ::fork();
        BOOST_REQUIRE_GE(child2, 0);
        if (child2 == 0)
        {
            std::shared_ptr<VectorIndex> crashIdx2;
            if (VectorIndex::LoadIndex(tempRoot.string(), crashIdx2) != ErrorCode::Success || !crashIdx2)
                _exit(2);
            auto v13 = makeVec(13);
            if (crashIdx2->AddIndex(v13.data(), 1, dim, makeSingleMeta("meta_4"), true) != ErrorCode::Success)
                _exit(3);
            _exit(0);
        }
        int status2 = 0;
        BOOST_REQUIRE_EQUAL(::waitpid(child2, &status2, 0), child2);
        BOOST_REQUIRE(WIFEXITED(status2));
        BOOST_REQUIRE_EQUAL(WEXITSTATUS(status2), 0);

        recovered.reset();
        BOOST_REQUIRE(VectorIndex::LoadIndex(tempRoot.string(), recovered) == ErrorCode::Success);
        BOOST_REQUIRE(recovered != nullptr);
        BOOST_CHECK(!recovered->ContainSample(4));
        BOOST_CHECK(recovered->ContainSample(13));
    }

    // Drive standalone index across KnnThreshold=64 (verifying default Storage->FILEIO promotion + post-promotion Add
    // + standalone promoted reopen from spann_metadata.bin).
    for (SizeType i = 14; i < 76; ++i)
    {
        auto v = makeVec(i);
        BOOST_REQUIRE(recovered->AddIndex(v.data(), 1, dim, makeSingleMeta("meta_" + std::to_string(i)), true) ==
                      ErrorCode::Success);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (recovered->IsInKnnStage() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    BOOST_REQUIRE(!recovered->IsInKnnStage());
    BOOST_CHECK(!std::filesystem::exists(tempRoot / "knn_ckpt_1"));
    BOOST_CHECK(!std::filesystem::exists(tempRoot / "knn_wal_1.bin"));
    auto v76 = makeVec(76);
    BOOST_REQUIRE(recovered->AddIndex(v76.data(), 1, dim, makeSingleMeta("meta_76"), true) == ErrorCode::Success);
    QueryResult q76(v76.data(), 5, true);
    BOOST_REQUIRE(recovered->SearchIndex(q76) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(q76.GetResult(0)->VID, 76);
    const ByteArray meta76 = q76.GetMetadata(0);
    BOOST_CHECK_EQUAL(std::string(reinterpret_cast<const char*>(meta76.Data()), meta76.Length()), "meta_76");

    BOOST_REQUIRE(recovered->SaveIndex(tempRoot.string()) == ErrorCode::Success);
    recovered.reset();
    std::shared_ptr<VectorIndex> reopenedSpann;
    BOOST_REQUIRE(VectorIndex::LoadIndex(tempRoot.string(), reopenedSpann) == ErrorCode::Success);
    BOOST_REQUIRE(reopenedSpann != nullptr);
    BOOST_CHECK(!reopenedSpann->IsInKnnStage());
    QueryResult q76Reopen(v76.data(), 5, true);
    BOOST_REQUIRE(reopenedSpann->SearchIndex(q76Reopen) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(q76Reopen.GetResult(0)->VID, 76);
}
#endif

BOOST_AUTO_TEST_CASE(AdaptiveKnnOutOfOrderInsertAtAndPreDeletedResetDuringPromotion)
{
    using namespace SPTAG;

    const auto tempRoot =
        std::filesystem::temp_directory_path() /
        ("sptag-adaptive-knn-ooo-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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
            v[d] = static_cast<float>(idx * 19 + d) + (d == (idx % dim) ? 35.0f : 0.0f);
        return v;
    };

    auto index = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
    BOOST_REQUIRE(index != nullptr);
    BOOST_REQUIRE(index->SetParameter("IndexAlgoType", "BKT", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("ValueType", "Float", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Dim", "8", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("DistCalcMethod", "L2", "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("IndexDirectory", tempRoot.string().c_str(), "Base") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "SelectHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Ratio", "0.25", "SelectHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildHead") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("isExecute", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("Update", "true", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("ReplicaCount", "4", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("InternalResultNum", "32", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("SearchInternalResultNum", "32", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("MaxCheck", "1024", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("KnnThreshold", "64", "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetParameter("TmpDir", tempRoot.string().c_str(), "BuildSSDIndex") == ErrorCode::Success);
    BOOST_REQUIRE(index->SetPostingStore(store) == ErrorCode::Success);
    BOOST_REQUIRE(index->BuildIndex(nullptr, 0, dim) == ErrorCode::Success);

    // Reserve two batches [0, 4) and [4, 8), commit [4, 8) FIRST while [0, 4) is still pending!
    SizeType firstA = -1, firstB = -1;
    BOOST_REQUIRE(index->ReserveVectorIDs(4, 100000, firstA) == ErrorCode::Success);
    BOOST_REQUIRE(index->ReserveVectorIDs(4, 100000, firstB) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(firstA, 0);
    BOOST_CHECK_EQUAL(firstB, 4);

    std::vector<float> batchB(4 * dim);
    for (SizeType i = 0; i < 4; ++i)
    {
        auto v = makeVec(firstB + i);
        std::copy(v.begin(), v.end(), batchB.begin() + static_cast<std::size_t>(i) * dim);
    }
    BOOST_REQUIRE(index->InsertAt(batchB.data(), 4, dim, firstB) == ErrorCode::Success);
    // Pending slots [0, 4) must NOT appear as live samples or match zero queries!
    auto* spannIndex = dynamic_cast<SPANN::Index<float>*>(index.get());
    BOOST_REQUIRE(spannIndex != nullptr);
    BOOST_CHECK_EQUAL(spannIndex->GetNumSamples(0), 4);
    for (SizeType g = 0; g < 4; ++g)
    {
        BOOST_CHECK(!index->ContainSample(g));
    }
    for (SizeType g = 4; g < 8; ++g)
    {
        BOOST_CHECK(index->ContainSample(g));
    }
    std::vector<float> zeroQuery(dim, 0.0f);
    QueryResult zq(zeroQuery.data(), 4, false);
    BOOST_REQUIRE(index->SearchIndex(zq, true) == ErrorCode::Success);
    for (int k = 0; k < 4; ++k)
    {
        BOOST_CHECK_GE(zq.GetResult(k)->VID, 4);
    }
    // GetIterator with p_searchDeleted=true must ALSO skip kKnnSlotPending slots [0, 4)!
    {
        auto iter = index->GetIterator(zeroQuery.data(), true);
        BOOST_REQUIRE(iter != nullptr);
        int iterCount = 0;
        while (true)
        {
            auto iterBatch = iter->Next(2);
            if (!iterBatch)
                break;
            int batchSeen = 0;
            for (int r = 0; r < iterBatch->GetResultNum(); ++r)
            {
                if (iterBatch->GetResult(r)->VID < 0)
                    break;
                BOOST_CHECK_GE(iterBatch->GetResult(r)->VID, 4);
                ++iterCount;
                ++batchSeen;
            }
            if (batchSeen == 0)
                break;
        }
        iter->Close();
        BOOST_CHECK_EQUAL(iterCount, 4);
    }

    std::vector<float> batchA(4 * dim);
    for (SizeType i = 0; i < 4; ++i)
    {
        auto v = makeVec(firstA + i);
        std::copy(v.begin(), v.end(), batchA.begin() + static_cast<std::size_t>(i) * dim);
    }
    BOOST_REQUIRE(index->InsertAt(batchA.data(), 4, dim, firstA) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(index->GetNumSamples(), 8);

    // Delete VID 3 BEFORE reaching KnnThreshold=64 so VID 3 is in snapDeletedIDs when promotion begins.
    BOOST_REQUIRE(index->DeleteIndex(3) == ErrorCode::Success);

    // Insert up to 66 total VIDs (65 live >= 64) to trigger background promotion, and immediately ResetIndex(3)
    // while promotion is running / catching up so VID 3 must be re-inserted into postings!
    SizeType firstRest = -1;
    const SizeType restCount = 58;
    BOOST_REQUIRE(index->ReserveVectorIDs(restCount, 100000, firstRest) == ErrorCode::Success);
    std::vector<float> batchRest(static_cast<std::size_t>(restCount) * dim);
    for (SizeType i = 0; i < restCount; ++i)
    {
        auto v = makeVec(firstRest + i);
        std::copy(v.begin(), v.end(), batchRest.begin() + static_cast<std::size_t>(i) * dim);
    }
    BOOST_REQUIRE(index->InsertAt(batchRest.data(), restCount, dim, firstRest) == ErrorCode::Success);
    BOOST_REQUIRE(index->ResetIndex(3) == ErrorCode::Success);

    // Reserve a trailing batch [66, 68) BEFORE promotion finishes and InsertAt AFTER promotion cuts over!
    SizeType trailingFirst = -1;
    BOOST_REQUIRE(index->ReserveVectorIDs(2, 100000, trailingFirst) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(trailingFirst, 66);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (index->IsInKnnStage() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    BOOST_REQUIRE(!index->IsInKnnStage());
    BOOST_CHECK(!index->ContainSample(66));
    BOOST_CHECK(!index->ContainSample(67));

    std::vector<float> trailingBatch(2 * dim);
    for (SizeType i = 0; i < 2; ++i)
    {
        auto v = makeVec(trailingFirst + i);
        std::copy(v.begin(), v.end(), trailingBatch.begin() + static_cast<std::size_t>(i) * dim);
    }
    BOOST_REQUIRE(index->InsertAt(trailingBatch.data(), 2, dim, trailingFirst) == ErrorCode::Success);
    BOOST_CHECK(index->ContainSample(66));
    auto q67 = makeVec(67);
    QueryResult res67(q67.data(), 5, false);
    BOOST_REQUIRE(index->SearchIndex(res67) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(res67.GetResult(0)->VID, 67);

    BOOST_CHECK(index->ContainSample(3));
    auto q3 = makeVec(3);
    QueryResult res3(q3.data(), 5, false);
    BOOST_REQUIRE(index->SearchIndex(res3) == ErrorCode::Success);
    BOOST_CHECK_EQUAL(res3.GetResult(0)->VID, 3);
}

BOOST_AUTO_TEST_CASE(SpannAdaptiveKnnEdgeCaseHardening)
{
    using namespace SPTAG;
    namespace fs = std::filesystem;
    const auto tempRoot = fs::temp_directory_path() / ("sptag_knn_edge_" + std::to_string(::getpid()));
    fs::remove_all(tempRoot);
    fs::create_directories(tempRoot);

    const DimensionType dim = 8;
    auto makeVec = [&](SizeType id) {
        std::vector<float> v(dim, 0.0f);
        for (DimensionType d = 0; d < dim; ++d)
        {
            v[d] = static_cast<float>(id * 11 + d);
        }
        return v;
    };

    auto makeRawMetaSet = [](const std::vector<std::string>& keys) -> MetadataSet* {
        std::string bytes;
        std::vector<std::uint64_t> offsets;
        offsets.reserve(keys.size() + 1);
        offsets.push_back(0);
        for (const auto& k : keys)
        {
            bytes.append(k);
            offsets.push_back(static_cast<std::uint64_t>(bytes.size()));
        }
        ByteArray data = ByteArray::Alloc(bytes.size());
        if (!bytes.empty())
            std::memcpy(data.Data(), bytes.data(), bytes.size());
        ByteArray off = ByteArray::Alloc(offsets.size() * sizeof(std::uint64_t));
        std::memcpy(off.Data(), offsets.data(), offsets.size() * sizeof(std::uint64_t));
        return new MemMetadataSet(data, off, static_cast<SizeType>(keys.size()), 64, 100000, 16);
    };
    auto makeMetaSet = [&](const std::vector<std::string>& keys) {
        return std::shared_ptr<MetadataSet>(makeRawMetaSet(keys));
    };

    // 1. Manual GrowTopLayer() in Stage 0 returns Fail cleanly; empty-string metadata duplicate replacement survives WAL
    //    replay; mid-WAL corruption fails LoadIndex WITHOUT truncating subsequent valid records; blob validation rejects
    //    truncated datasets; non-directory blob load -> promotion -> SaveIndex(newDir) -> reopen works end-to-end.
    const auto walDir = tempRoot / "wal_idx";
    fs::create_directories(walDir);
    std::string savedConfig;
    std::vector<ByteArray> savedBlobs;
    {
        auto idx = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        auto* spannIdx = dynamic_cast<SPANN::Index<float>*>(idx.get());
        BOOST_REQUIRE(spannIdx != nullptr);
        idx->SetParameter("ValueType", "Float", "Base");
        idx->SetParameter("DistCalcMethod", "L2", "Base");
        idx->SetParameter("Dim", std::to_string(dim), "Base");
        idx->SetParameter("IndexDirectory", walDir.string(), "Base");
        idx->SetParameter("isExecute", "true", "SelectHead");
        idx->SetParameter("NumberOfThreads", "2", "SelectHead");
        idx->SetParameter("Ratio", "0.25", "SelectHead");
        idx->SetParameter("SelectThreshold", "8", "SelectHead");
        idx->SetParameter("SplitThreshold", "32", "SelectHead");
        idx->SetParameter("SplitFactor", "4", "SelectHead");
        idx->SetParameter("isExecute", "true", "BuildHead");
        idx->SetParameter("NumberOfThreads", "2", "BuildHead");
        idx->SetParameter("isExecute", "true", "BuildSSDIndex");
        idx->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex");
        idx->SetParameter("NumberOfThreads", "2", "BuildSSDIndex");
        idx->SetParameter("PostingPageLimit", "2", "BuildSSDIndex");
        idx->SetParameter("SearchPostingPageLimit", "2", "BuildSSDIndex");
        idx->SetParameter("InternalResultNum", "16", "BuildSSDIndex");
        idx->SetParameter("Storage", "FILEIO", "BuildSSDIndex");
        idx->SetParameter("KnnThreshold", "32", "BuildSSDIndex");
        idx->SetParameter("MaxID", "100000", "BuildSSDIndex");
        idx->SetParameter("EnableDynamicLayers", "true", "BuildSSDIndex");
        idx->SetParameter("HeadMemoryTarget", "1048576", "BuildSSDIndex");
        idx->SetParameter("HeadMemoryHighWatermark", "2097152", "BuildSSDIndex");

        std::vector<float> initData(4 * dim);
        for (SizeType i = 0; i < 4; ++i)
        {
            auto v = makeVec(i);
            std::copy(v.begin(), v.end(), initData.begin() + static_cast<std::size_t>(i) * dim);
        }
        idx->SetMetadata(makeRawMetaSet({"", "k1", "k2", "k3"}));
        idx->BuildMetaMapping(false);
        BOOST_REQUIRE(idx->BuildIndex(initData.data(), 4, dim, false, false) == ErrorCode::Success);
        BOOST_REQUIRE(idx->IsInKnnStage());
        BOOST_CHECK(spannIdx->GrowTopLayer() == ErrorCode::Fail);
        BOOST_CHECK(spannIdx->ShrinkTopLayer() == ErrorCode::Fail);

        // Save Stage-0 blobs for blob validation & non-directory promotion test.
        auto blobSizes = idx->BufferSize();
        BOOST_REQUIRE(blobSizes != nullptr);
        for (std::size_t sz : *blobSizes)
            savedBlobs.push_back(ByteArray::Alloc(sz));
        if (idx->GetMetadata() != nullptr)
        {
            auto metaSizes = idx->GetMetadata()->BufferSize();
            savedBlobs.push_back(ByteArray::Alloc(metaSizes.first));
            savedBlobs.push_back(ByteArray::Alloc(metaSizes.second));
        }
        BOOST_REQUIRE(idx->SaveIndex(savedConfig, savedBlobs) == ErrorCode::Success);
        BOOST_REQUIRE_GE(savedBlobs.size(), 4u);

        // Add duplicate empty-string metadata key "" at VID 4 and another record at VID 5 via WAL.
        auto v4 = makeVec(4);
        BOOST_REQUIRE(idx->AddIndex(v4.data(), 1, dim, makeMetaSet({""})) == ErrorCode::Success);
        auto v5 = makeVec(5);
        BOOST_REQUIRE(idx->AddIndex(v5.data(), 1, dim, makeMetaSet({"k5"})) == ErrorCode::Success);
        BOOST_CHECK(!idx->ContainSample(0));
        BOOST_CHECK(idx->ContainSample(4));
    }

    // Verify empty-string duplicate metadata key replacement replays identically from knn_wal.bin.
    {
        std::shared_ptr<VectorIndex> rec;
        BOOST_REQUIRE(VectorIndex::LoadIndex(walDir.string(), rec) == ErrorCode::Success);
        BOOST_CHECK(!rec->ContainSample(0));
        BOOST_CHECK(rec->ContainSample(4));
        BOOST_CHECK(rec->ContainSample(5));
    }

    // Corrupt a byte inside the FIRST WAL record while keeping the SECOND WAL record behind it:
    // LoadIndex MUST fail AND must NOT truncate away the second record!
    {
        const auto walFile = walDir / "knn_wal.bin";
        const auto origSize = fs::file_size(walFile);
        BOOST_REQUIRE_GT(origSize, 40u);
        {
            std::fstream wf(walFile, std::ios::in | std::ios::out | std::ios::binary);
            BOOST_REQUIRE(wf.good());
            wf.seekg(24);
            char byte = 0;
            wf.read(&byte, 1);
            byte ^= static_cast<char>(0xFF);
            wf.seekp(24);
            wf.write(&byte, 1);
        }
        std::shared_ptr<VectorIndex> badRec;
        BOOST_CHECK(VectorIndex::LoadIndex(walDir.string(), badRec) != ErrorCode::Success);
        BOOST_CHECK_EQUAL(fs::file_size(walFile), origSize);
    }

    // Truncated blob must be rejected cleanly by ValidateKnnDatasetBlob without out-of-bounds read.
    {
        std::vector<ByteArray> badBlobs = savedBlobs;
        badBlobs[0] = ByteArray(savedBlobs[0].Data(), 10, false);
        std::shared_ptr<VectorIndex> badIdx;
        BOOST_CHECK(VectorIndex::LoadIndex(savedConfig, badBlobs, badIdx) != ErrorCode::Success);
    }

    // Non-directory Stage-0 load -> promote via m_ownedTempStorageDir -> SaveIndex(newDir) -> reopen & search!
    const auto exportedDir = tempRoot / "exported_after_blob_promote";
    {
        // Strip IndexDirectory and dynamic-layer settings from savedConfig so it behaves as a pure non-directory blob load.
        std::istringstream inCfg(savedConfig);
        std::ostringstream outCfg;
        std::string cfgLine;
        while (std::getline(inCfg, cfgLine))
        {
            if (cfgLine.rfind("IndexDirectory=", 0) == 0)
                continue;
            if (cfgLine.rfind("EnableDynamicLayers=", 0) == 0)
            {
                outCfg << "EnableDynamicLayers=false\n";
                continue;
            }
            outCfg << cfgLine << "\n";
        }
        const std::string memConfig = outCfg.str();

        std::shared_ptr<VectorIndex> memIdx;
        BOOST_REQUIRE(VectorIndex::LoadIndex(memConfig, savedBlobs, memIdx) == ErrorCode::Success);
        BOOST_REQUIRE(memIdx->GetParameter("IndexDirectory", "Base").empty());
        auto* spannMem = dynamic_cast<SPANN::Index<float>*>(memIdx.get());
        BOOST_REQUIRE(spannMem != nullptr);
        BOOST_REQUIRE(spannMem->IsInKnnStage());

        // Delete VID 1 BEFORE promotion, then resurrect it with ResetIndex(1) AFTER promotion completes.
        BOOST_REQUIRE(memIdx->DeleteIndex(1) == ErrorCode::Success);
        BOOST_CHECK(!memIdx->ContainSample(1));

        for (SizeType id = 4; id < 41; ++id)
        {
            auto v = makeVec(id);
            BOOST_REQUIRE(memIdx->AddIndex(v.data(), 1, dim, makeMetaSet({"m_" + std::to_string(id)})) ==
                          ErrorCode::Success);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (spannMem->IsInKnnStage() && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        BOOST_REQUIRE(!spannMem->IsInKnnStage());
        BOOST_CHECK(!memIdx->ContainSample(1));
        BOOST_REQUIRE(spannMem->ResetIndex(1) == ErrorCode::Success);
        BOOST_CHECK(memIdx->ContainSample(1));

        auto q1 = makeVec(1);
        QueryResult r1(q1.data(), 5, false);
        BOOST_REQUIRE(memIdx->SearchIndex(r1) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(r1.GetResult(0)->VID, 1);

        auto q37 = makeVec(37);
        QueryResult r37(q37.data(), 5, false);
        BOOST_REQUIRE(memIdx->SearchIndex(r37) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(r37.GetResult(0)->VID, 37);

        BOOST_REQUIRE(memIdx->SaveIndex(exportedDir.string()) == ErrorCode::Success);
    }
    {
        std::shared_ptr<VectorIndex> reopened;
        BOOST_REQUIRE(VectorIndex::LoadIndex(exportedDir.string(), reopened) == ErrorCode::Success);
        BOOST_CHECK(!reopened->IsInKnnStage());
        auto q1 = makeVec(1);
        QueryResult r1(q1.data(), 5, false);
        BOOST_REQUIRE(reopened->SearchIndex(r1) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(r1.GetResult(0)->VID, 1);
        auto q37 = makeVec(37);
        QueryResult r37(q37.data(), 5, false);
        BOOST_REQUIRE(reopened->SearchIndex(r37) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(r37.GetResult(0)->VID, 37);
    }

    // Quantized Stage-0 DeleteIndex(p_vectors, 1) on 2-byte encoded codes must not read beyond the 2-byte buffer.
    {
        auto codebooks = std::make_unique<float[]>(static_cast<std::size_t>(2 * 256 * 4));
        for (int m = 0; m < 2; ++m)
        {
            for (int k = 0; k < 256; ++k)
            {
                for (int d = 0; d < 4; ++d)
                    codebooks[static_cast<std::size_t>((m * 256 + k) * 4 + d)] = static_cast<float>(k + d);
            }
        }
        auto pq = std::make_shared<COMMON::PQQuantizer<float>>(2, 256, 4, false, std::move(codebooks),
                                                               DistCalcMethod::Cosine);
        auto qIdx = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::UInt8);
        BOOST_REQUIRE(qIdx != nullptr);
        qIdx->SetQuantizer(pq);
        qIdx->SetParameter("ValueType", "UInt8", "Base");
        qIdx->SetParameter("DistCalcMethod", "Cosine", "Base");
        qIdx->SetParameter("Dim", "2", "Base");
        qIdx->SetParameter("IndexAlgoType", "BKT", "Base");
        qIdx->SetParameter("isExecute", "true", "SelectHead");
        qIdx->SetParameter("isExecute", "true", "BuildHead");
        qIdx->SetParameter("isExecute", "true", "BuildSSDIndex");
        qIdx->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex");
        qIdx->SetParameter("Storage", "FILEIO", "BuildSSDIndex");
        qIdx->SetParameter("KnnThreshold", "32", "BuildSSDIndex");
        const std::vector<std::uint8_t> initCodes = {1, 2, 3, 4, 5, 6};
        BOOST_REQUIRE(qIdx->BuildIndex(initCodes.data(), 3, 2, false, false) == ErrorCode::Success);
        BOOST_REQUIRE(qIdx->IsInKnnStage());

        std::vector<std::uint8_t> missingCode = {99, 100};
        BOOST_CHECK(qIdx->DeleteIndex(missingCode.data(), 1) == ErrorCode::VectorNotFound);
        std::vector<std::uint8_t> presentCode = {3, 4};
        BOOST_CHECK(qIdx->DeleteIndex(presentCode.data(), 1) == ErrorCode::Success);
        BOOST_CHECK(!qIdx->ContainSample(1));
        BOOST_CHECK(qIdx->ContainSample(0));
        BOOST_CHECK(qIdx->ContainSample(2));
    }

    // Managed Stage-0 reload preserves pending gap state and unmaterialized reservation high-water mark.
    {
        auto store = std::make_shared<InMemoryPostingStore>();
        const fs::path managedDir = tempRoot / "managed_pending_reload";
        fs::create_directories(managedDir);
        auto mIdx = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        BOOST_REQUIRE(mIdx != nullptr);
        BOOST_REQUIRE(mIdx->SetPostingStore(store) == ErrorCode::Success);
        mIdx->SetParameter("ValueType", "Float", "Base");
        mIdx->SetParameter("DistCalcMethod", "L2", "Base");
        mIdx->SetParameter("Dim", std::to_string(dim), "Base");
        mIdx->SetParameter("IndexAlgoType", "BKT", "Base");
        mIdx->SetParameter("isExecute", "true", "SelectHead");
        mIdx->SetParameter("isExecute", "true", "BuildHead");
        mIdx->SetParameter("isExecute", "true", "BuildSSDIndex");
        mIdx->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex");
        mIdx->SetParameter("Storage", "ROCKSDBIO", "BuildSSDIndex");
        mIdx->SetParameter("KnnThreshold", "64", "BuildSSDIndex");
        auto v0 = makeVec(0);
        BOOST_REQUIRE(mIdx->BuildIndex(v0.data(), 1, dim, false, false) == ErrorCode::Success);
        auto* spannM = dynamic_cast<SPANN::Index<float>*>(mIdx.get());
        BOOST_REQUIRE(spannM != nullptr);

        SizeType firstReserved = -1;
        BOOST_REQUIRE(spannM->ReserveVectorIDs(5, 1024, firstReserved) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(firstReserved, 1);
        // Materialize VID 2 only; VID 1 is a pending gap and VIDs 3..5 are unmaterialized trailing reservations.
        auto v2 = makeVec(2);
        BOOST_REQUIRE(spannM->InsertAt(v2.data(), 1, dim, 2) == ErrorCode::Success);
        BOOST_REQUIRE(mIdx->SaveIndex(managedDir.string(), nullptr, true) == ErrorCode::Success);

        std::shared_ptr<VectorIndex> reloadedM;
        BOOST_REQUIRE(VectorIndex::LoadIndex(managedDir.string(), reloadedM, store) == ErrorCode::Success);
        BOOST_REQUIRE(reloadedM->IsInKnnStage());
        auto* reloadedSpann = dynamic_cast<SPANN::Index<float>*>(reloadedM.get());
        BOOST_REQUIRE(reloadedSpann != nullptr);
        BOOST_CHECK(!reloadedM->ContainSample(1));
        BOOST_CHECK(reloadedSpann->ResetIndex(1) == ErrorCode::VectorNotFound);
        SizeType nextReserved = -1;
        BOOST_REQUIRE(reloadedSpann->ReserveVectorIDs(2, 1024, nextReserved) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(nextReserved, 6);
        auto v1 = makeVec(1);
        BOOST_REQUIRE(reloadedSpann->InsertAt(v1.data(), 1, dim, 1) == ErrorCode::Success);
        BOOST_CHECK(reloadedM->ContainSample(1));
    }

    // Relocating SaveIndex(dirB) from Stage-0 dirA leaves dirA valid and switches WAL/promotion to dirB.
    {
        const fs::path dirA = tempRoot / "reloc_a";
        const fs::path dirB = tempRoot / "reloc_b";
        fs::create_directories(dirA);
        fs::create_directories(dirB);
        auto rIdx = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        BOOST_REQUIRE(rIdx != nullptr);
        rIdx->SetParameter("ValueType", "Float", "Base");
        rIdx->SetParameter("DistCalcMethod", "L2", "Base");
        rIdx->SetParameter("Dim", std::to_string(dim), "Base");
        rIdx->SetParameter("IndexDirectory", dirA.string(), "Base");
        rIdx->SetParameter("IndexAlgoType", "BKT", "Base");
        rIdx->SetParameter("isExecute", "true", "SelectHead");
        rIdx->SetParameter("Ratio", "0.25", "SelectHead");
        rIdx->SetParameter("isExecute", "true", "BuildHead");
        rIdx->SetParameter("isExecute", "true", "BuildSSDIndex");
        rIdx->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex");
        rIdx->SetParameter("Storage", "FILEIO", "BuildSSDIndex");
        rIdx->SetParameter("Update", "true", "BuildSSDIndex");
        rIdx->SetParameter("PostingPageLimit", "2", "BuildSSDIndex");
        rIdx->SetParameter("KnnThreshold", "12", "BuildSSDIndex");
        std::vector<float> seed(static_cast<std::size_t>(4 * dim));
        for (int i = 0; i < 4; ++i)
        {
            auto v = makeVec(i);
            std::copy(v.begin(), v.end(), seed.begin() + static_cast<std::size_t>(i * dim));
        }
        BOOST_REQUIRE(rIdx->BuildIndex(seed.data(), 4, dim, false, false) == ErrorCode::Success);
        // Active Stage-0 indexes reject direct SetParameter changes to WAL/checkpoint binding fields.
        BOOST_CHECK(rIdx->SetParameter("IndexDirectory", dirB.string().c_str(), "Base") != ErrorCode::Success);
        BOOST_CHECK(rIdx->SetParameter("KnnCheckpointGen", "99", "BuildSSDIndex") != ErrorCode::Success);
        BOOST_CHECK(rIdx->SetParameter("InKnnStage", "false", "BuildSSDIndex") != ErrorCode::Success);

        BOOST_REQUIRE(rIdx->SaveIndex(dirB.string()) == ErrorCode::Success);
        auto v4 = makeVec(4);
        BOOST_REQUIRE(rIdx->AddIndex(v4.data(), 1, dim, nullptr, false, false) == ErrorCode::Success);
        // Relocate back to existing Stage-0 dirA (advancing generation cleanly without clobbering gen-0 in place),
        // then relocate again to dirB for promotion.
        BOOST_REQUIRE(rIdx->SaveIndex(dirA.string()) == ErrorCode::Success);
        BOOST_REQUIRE(rIdx->SaveIndex(dirB.string()) == ErrorCode::Success);
        for (int i = 5; i < 16; ++i)
        {
            auto v = makeVec(i);
            BOOST_REQUIRE(rIdx->AddIndex(v.data(), 1, dim, nullptr, false, false) == ErrorCode::Success);
        }
        for (int attempt = 0; attempt < 400 && rIdx->IsInKnnStage(); ++attempt)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        BOOST_REQUIRE(!rIdx->IsInKnnStage());
        rIdx.reset();

        std::shared_ptr<VectorIndex> reopenA;
        BOOST_REQUIRE(VectorIndex::LoadIndex(dirA.string(), reopenA) == ErrorCode::Success);
        BOOST_CHECK(reopenA->IsInKnnStage());
        BOOST_CHECK_EQUAL(reopenA->GetNumSamples(), 5);
        reopenA.reset();

        // Building a brand-new Stage-0 index over an existing Stage-0 directory switches generation atomically.
        auto freshOverA = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        BOOST_REQUIRE(freshOverA != nullptr);
        freshOverA->SetParameter("ValueType", "Float", "Base");
        freshOverA->SetParameter("DistCalcMethod", "L2", "Base");
        freshOverA->SetParameter("Dim", std::to_string(dim), "Base");
        freshOverA->SetParameter("IndexDirectory", dirA.string(), "Base");
        freshOverA->SetParameter("IndexAlgoType", "BKT", "Base");
        freshOverA->SetParameter("isExecute", "true", "SelectHead");
        freshOverA->SetParameter("isExecute", "true", "BuildHead");
        freshOverA->SetParameter("isExecute", "true", "BuildSSDIndex");
        freshOverA->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex");
        freshOverA->SetParameter("Storage", "FILEIO", "BuildSSDIndex");
        freshOverA->SetParameter("Update", "true", "BuildSSDIndex");
        freshOverA->SetParameter("KnnThreshold", "12", "BuildSSDIndex");
        BOOST_REQUIRE(freshOverA->BuildIndex(seed.data(), 2, dim, false, false) == ErrorCode::Success);
        freshOverA.reset();
        BOOST_REQUIRE(VectorIndex::LoadIndex(dirA.string(), reopenA) == ErrorCode::Success);
        BOOST_CHECK(reopenA->IsInKnnStage());
        BOOST_CHECK_EQUAL(reopenA->GetNumSamples(), 2);

        std::shared_ptr<VectorIndex> reopenB;
        BOOST_REQUIRE(VectorIndex::LoadIndex(dirB.string(), reopenB) == ErrorCode::Success);
        BOOST_CHECK(!reopenB->IsInKnnStage());
        auto q15 = makeVec(15);
        QueryResult r15(q15.data(), 5, false);
        BOOST_REQUIRE(reopenB->SearchIndex(r15) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(r15.GetResult(0)->VID, 15);
    }

    // Pass-9 regressions: (a) empty-seed MemMetadataSet + WAL recovery;
    // (b) non-terminal corrupt payloadBytes header rejected without truncating subsequent WAL records;
    // (c) Stage-0 blob loads own private buffers rather than mutating caller blobs.
    {
        const fs::path emptyMetaDir = tempRoot / "empty_meta_wal";
        fs::create_directories(emptyMetaDir);
        auto emIdx = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
        BOOST_REQUIRE(emIdx != nullptr);
        emIdx->SetParameter("ValueType", "Float", "Base");
        emIdx->SetParameter("DistCalcMethod", "L2", "Base");
        emIdx->SetParameter("Dim", std::to_string(dim), "Base");
        emIdx->SetParameter("IndexDirectory", emptyMetaDir.string(), "Base");
        emIdx->SetParameter("IndexAlgoType", "BKT", "Base");
        emIdx->SetParameter("isExecute", "true", "SelectHead");
        emIdx->SetParameter("isExecute", "true", "BuildHead");
        emIdx->SetParameter("isExecute", "true", "BuildSSDIndex");
        emIdx->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex");
        emIdx->SetParameter("Storage", "FILEIO", "BuildSSDIndex");
        emIdx->SetParameter("Update", "true", "BuildSSDIndex");
        emIdx->SetParameter("KnnThreshold", "16", "BuildSSDIndex");
        std::uint64_t zeroOffset = 0;
        ByteArray zeroOffArr = ByteArray::Alloc(sizeof(std::uint64_t));
        std::memcpy(zeroOffArr.Data(), &zeroOffset, sizeof(std::uint64_t));
        emIdx->SetMetadata(new MemMetadataSet(ByteArray::Alloc(0), zeroOffArr, 0,
                                              emIdx->m_iDataBlockSize, emIdx->m_iDataCapacity, emIdx->m_iMetaRecordSize));
        BOOST_REQUIRE(emIdx->BuildIndex(nullptr, 0, dim, true, false) == ErrorCode::Success);

        auto v0 = makeVec(0);
        auto v1 = makeVec(1);
        auto makeSingleMeta = [](const std::string& s) {
            ByteArray mBytes = ByteArray::Alloc(s.size());
            std::memcpy(mBytes.Data(), s.data(), s.size());
            ByteArray mOff = ByteArray::Alloc(2 * sizeof(std::uint64_t));
            auto* offs = reinterpret_cast<std::uint64_t*>(mOff.Data());
            offs[0] = 0;
            offs[1] = s.size();
            return std::make_shared<MemMetadataSet>(mBytes, mOff, 1);
        };
        auto vs0 = std::make_shared<BasicVectorSet>(
            ByteArray(reinterpret_cast<std::uint8_t*>(v0.data()), dim * sizeof(float), false),
            VectorValueType::Float, dim, 1);
        auto vs1 = std::make_shared<BasicVectorSet>(
            ByteArray(reinterpret_cast<std::uint8_t*>(v1.data()), dim * sizeof(float), false),
            VectorValueType::Float, dim, 1);
        BOOST_REQUIRE(emIdx->AddIndex(vs0, makeSingleMeta("m0"), true) == ErrorCode::Success);
        BOOST_REQUIRE(emIdx->AddIndex(vs1, makeSingleMeta("m1"), true) == ErrorCode::Success);
        BOOST_CHECK(emIdx->SetParameter("VectorSize", "0", "Base") != ErrorCode::Success);

        std::string blobCfg;
        std::vector<ByteArray> blobs;
        auto blobSizes = emIdx->CalculateBufferSize();
        BOOST_REQUIRE(blobSizes != nullptr);
        for (std::uint64_t sz : *blobSizes)
            blobs.push_back(ByteArray::Alloc(sz));
        BOOST_REQUIRE(emIdx->SaveIndex(blobCfg, blobs) == ErrorCode::Success);
        emIdx.reset();

        std::shared_ptr<VectorIndex> blobLoaded1, blobLoaded2;
        BOOST_REQUIRE(VectorIndex::LoadIndex(blobCfg, blobs, blobLoaded1) == ErrorCode::Success);
        BOOST_REQUIRE(VectorIndex::LoadIndex(blobCfg, blobs, blobLoaded2) == ErrorCode::Success);
        BOOST_REQUIRE(blobLoaded1->DeleteIndex(0) == ErrorCode::Success);
        BOOST_CHECK(!blobLoaded1->ContainSample(0));
        BOOST_CHECK(blobLoaded2->ContainSample(0));

        std::shared_ptr<VectorIndex> emReload;
        BOOST_REQUIRE(VectorIndex::LoadIndex(emptyMetaDir.string(), emReload) == ErrorCode::Success);
        BOOST_CHECK_EQUAL(emReload->GetNumSamples(), 2);
        ByteArray gotM1 = emReload->GetMetadata()->GetMetadata(1);
        BOOST_CHECK_EQUAL(std::string(reinterpret_cast<const char*>(gotM1.Data()), gotM1.Length()), "m1");
        emReload.reset();

        // Corrupt 1 payload byte inside the FINAL committed WAL record: must fail closed without truncating!
        const fs::path walPath = emptyMetaDir / "knn_wal.bin";
        const auto origWalSize = fs::file_size(walPath);
        BOOST_REQUIRE_GT(origWalSize, 80u);
        std::vector<char> origWalBytes(origWalSize);
        {
            std::ifstream rf(walPath, std::ios::binary);
            BOOST_REQUIRE(rf.read(origWalBytes.data(), static_cast<std::streamsize>(origWalSize)).good());
        }
        {
            std::fstream wf(walPath, std::ios::binary | std::ios::in | std::ios::out);
            BOOST_REQUIRE(wf.is_open());
            const auto finalPayloadByteOffset = static_cast<std::streamoff>(origWalSize - 12);
            wf.seekg(finalPayloadByteOffset, std::ios::beg);
            char b = 0;
            wf.read(&b, 1);
            b ^= static_cast<char>(0x5A);
            wf.seekp(finalPayloadByteOffset, std::ios::beg);
            wf.write(&b, 1);
            wf.flush();
        }
        std::shared_ptr<VectorIndex> badFinalLoad;
        BOOST_CHECK(VectorIndex::LoadIndex(emptyMetaDir.string(), badFinalLoad) == ErrorCode::DiskIOFail);
        BOOST_CHECK_EQUAL(fs::file_size(walPath), origWalSize);
        {
            std::ofstream restoreWf(walPath, std::ios::binary | std::ios::trunc);
            restoreWf.write(origWalBytes.data(), static_cast<std::streamsize>(origWalSize));
        }

        // Corrupt payloadBytes (byte offset 16 in KnnWalRecordHeader) of record 0 to exceed remaining file size.
        {
            std::fstream wf(walPath, std::ios::binary | std::ios::in | std::ios::out);
            BOOST_REQUIRE(wf.is_open());
            wf.seekp(16, std::ios::beg);
            const std::uint32_t hugePayload = static_cast<std::uint32_t>(origWalSize + 4096u);
            wf.write(reinterpret_cast<const char*>(&hugePayload), sizeof(hugePayload));
            wf.flush();
        }
        std::shared_ptr<VectorIndex> badLoad;
        BOOST_CHECK(VectorIndex::LoadIndex(emptyMetaDir.string(), badLoad) == ErrorCode::DiskIOFail);
        BOOST_CHECK_EQUAL(fs::file_size(walPath), origWalSize);

        // Missing active WAL file must fail closed with FailedOpenFile rather than silently loading stale checkpoint.
        fs::remove(walPath);
        std::shared_ptr<VectorIndex> missingWalLoad;
        BOOST_CHECK(VectorIndex::LoadIndex(emptyMetaDir.string(), missingWalLoad) == ErrorCode::FailedOpenFile);

        // Restore WAL + leave a simulated interrupted indexloader.ini.save_bak alongside live manifest:
        // LoadIndex must reconcile/remove the obsolete backup so subsequent in-place Stage-0 SaveIndex succeeds.
        {
            std::ofstream restoreWf(walPath, std::ios::binary | std::ios::trunc);
            restoreWf.write(origWalBytes.data(), static_cast<std::streamsize>(origWalSize));
            fs::copy_file(emptyMetaDir / "indexloader.ini", emptyMetaDir / "indexloader.ini.save_bak",
                          fs::copy_options::overwrite_existing);
        }
        std::shared_ptr<VectorIndex> bakReconcileIdx;
        BOOST_REQUIRE(VectorIndex::LoadIndex(emptyMetaDir.string(), bakReconcileIdx) == ErrorCode::Success);
        BOOST_CHECK(!fs::exists(emptyMetaDir / "indexloader.ini.save_bak"));
        BOOST_REQUIRE(bakReconcileIdx->SaveIndex(emptyMetaDir.string()) == ErrorCode::Success);
        float vAfterSave[8] = {0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        BOOST_REQUIRE(bakReconcileIdx->AddIndex(vAfterSave, 1, 8, makeSingleMeta("m_after_save"), true) ==
                      ErrorCode::Success);
        const std::string activeGen1WalName = "knn_wal_1.bin";
        const fs::path gen1WalPath = emptyMetaDir / activeGen1WalName;
        const auto gen1WalSize = fs::file_size(gen1WalPath);
        std::vector<char> gen1WalBytes(gen1WalSize);
        {
            std::ifstream rf(gen1WalPath, std::ios::binary);
            BOOST_REQUIRE(rf.read(gen1WalBytes.data(), static_cast<std::streamsize>(gen1WalSize)).good());
        }
        bakReconcileIdx.reset();

        // Replace active WAL with a brand-new empty regular file between LoadIndex and first AddIndex:
        // OpenKnnWalLocked must detect the file-identity mismatch against the replayed WAL and fail closed.
        std::shared_ptr<VectorIndex> swapBeforeFirstAppendIdx;
        BOOST_REQUIRE(VectorIndex::LoadIndex(emptyMetaDir.string(), swapBeforeFirstAppendIdx) == ErrorCode::Success);
        fs::remove(gen1WalPath);
        {
            std::ofstream fakeWal(gen1WalPath, std::ios::binary | std::ios::trunc);
            fakeWal.flush();
        }
        float vFake[8] = {0.2f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        BOOST_CHECK(swapBeforeFirstAppendIdx->AddIndex(vFake, 1, 8, makeSingleMeta("m_fake"), true) ==
                    ErrorCode::DiskIOFail);
        swapBeforeFirstAppendIdx.reset();

        // Restore gen1 WAL, load resident Stage-0 index, cache open WAL fd via AddIndex, then test EACCES save & unlink.
        fs::remove(gen1WalPath);
        {
            std::ofstream restoreWf(gen1WalPath, std::ios::binary | std::ios::trunc);
            restoreWf.write(gen1WalBytes.data(), static_cast<std::streamsize>(gen1WalSize));
        }
        std::shared_ptr<VectorIndex> liveUnlinkIdx;
        BOOST_REQUIRE(VectorIndex::LoadIndex(emptyMetaDir.string(), liveUnlinkIdx) == ErrorCode::Success);
        float v2[8] = {1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        BOOST_REQUIRE(liveUnlinkIdx->AddIndex(v2, 1, 8, makeSingleMeta("m2"), true) == ErrorCode::Success);
#ifndef _MSC_VER
        if (::geteuid() != 0)
        {
            const auto walSizeBeforePermFail = fs::file_size(gen1WalPath);
            BOOST_REQUIRE(::chmod(emptyMetaDir.string().c_str(), 0400) == 0);
            BOOST_CHECK(liveUnlinkIdx->SaveIndex(emptyMetaDir.string()) == ErrorCode::DiskIOFail);
            BOOST_REQUIRE(::chmod(emptyMetaDir.string().c_str(), 0755) == 0);
            BOOST_CHECK_EQUAL(fs::file_size(gen1WalPath), walSizeBeforePermFail);
        }
#endif
        fs::remove(gen1WalPath);
        BOOST_CHECK(liveUnlinkIdx->DeleteIndex(0) == ErrorCode::DiskIOFail);
        float v3[8] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        BOOST_CHECK(liveUnlinkIdx->AddIndex(v3, 1, 8, makeSingleMeta("m3"), true) == ErrorCode::Fail);
        BOOST_CHECK(liveUnlinkIdx->SaveIndex(emptyMetaDir.string()) == ErrorCode::Fail);
    }

    // 7. Concurrent GetQuantizer() / QuantizeVector() / SetQuantizerADC() / ComputeDistanceBetweenStoredVectors()
    //    during quantized Stage-0 LoadIndex + background promotion.
    {
        const fs::path qRaceDir = tempRoot / "quant_get_race";
        fs::create_directories(qRaceDir);
        const DimensionType rawDim = 8;
        const DimensionType subvecs = 4;
        std::vector<float> rawTrain(32 * rawDim, 0.0f);
        for (int i = 0; i < 32; ++i)
            for (int d = 0; d < rawDim; ++d)
                rawTrain[i * rawDim + d] = static_cast<float>((i + 1) * (d + 1)) * 0.05f;
        ByteArray trainBytes(reinterpret_cast<std::uint8_t*>(rawTrain.data()), rawTrain.size() * sizeof(float), false);
        auto trainSet = std::make_shared<BasicVectorSet>(trainBytes, VectorValueType::Float, rawDim, 32);
        auto codebooks = std::make_unique<float[]>(subvecs * 256 * (rawDim / subvecs));
        for (int m = 0; m < subvecs; ++m)
            for (int c = 0; c < 256; ++c)
                for (int d = 0; d < rawDim / subvecs; ++d)
                    codebooks[m * 256 * (rawDim / subvecs) + c * (rawDim / subvecs) + d] =
                        static_cast<float>((c % 16) + d) * 0.1f;
        auto pq = std::make_shared<COMMON::PQQuantizer<float>>(subvecs, 256, rawDim / subvecs, false, std::move(codebooks));

        auto qSeed = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::UInt8);
        BOOST_REQUIRE(qSeed != nullptr);
        qSeed->SetQuantizer(pq);
        qSeed->SetParameter("IndexAlgoType", "BKT", "Base");
        qSeed->SetParameter("ValueType", "UInt8", "Base");
        qSeed->SetParameter("DistCalcMethod", "L2", "Base");
        qSeed->SetParameter("Dim", std::to_string(subvecs).c_str(), "Base");
        qSeed->SetParameter("IndexDirectory", qRaceDir.string().c_str(), "Base");
        qSeed->SetParameter("isExecute", "true", "SelectHead");
        qSeed->SetParameter("NumberOfThreads", "2", "SelectHead");
        qSeed->SetParameter("Ratio", "0.25", "SelectHead");
        qSeed->SetParameter("isExecute", "true", "BuildHead");
        qSeed->SetParameter("NumberOfThreads", "2", "BuildHead");
        qSeed->SetParameter("isExecute", "true", "BuildSSDIndex");
        qSeed->SetParameter("BuildSsdIndex", "true", "BuildSSDIndex");
        qSeed->SetParameter("NumberOfThreads", "2", "BuildSSDIndex");
        qSeed->SetParameter("PostingPageLimit", "2", "BuildSSDIndex");
        qSeed->SetParameter("SearchPostingPageLimit", "2", "BuildSSDIndex");
        qSeed->SetParameter("InternalResultNum", "8", "BuildSSDIndex");
        qSeed->SetParameter("SearchInternalResultNum", "8", "BuildSSDIndex");
        qSeed->SetParameter("ReplicaCount", "2", "BuildSSDIndex");
        qSeed->SetParameter("Storage", "FILEIO", "BuildSSDIndex");
        qSeed->SetParameter("Update", "true", "BuildSSDIndex");
        qSeed->SetParameter("KnnThreshold", "100", "BuildSSDIndex");

        auto coded = ByteArray::Alloc(32 * subvecs);
        BOOST_REQUIRE(qSeed->QuantizeVector(rawTrain.data(), 32, coded) == ErrorCode::Success);
        auto codedSet = std::make_shared<BasicVectorSet>(coded, VectorValueType::UInt8, subvecs, 32);
        BOOST_REQUIRE(qSeed->BuildIndex(codedSet, nullptr, false, false, false) == ErrorCode::Success);
        BOOST_REQUIRE(qSeed->IsInKnnStage());
        qSeed.reset();

        {
            const fs::path iniPath = qRaceDir / "indexloader.ini";
            std::ifstream in(iniPath);
            std::string iniText((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            const auto pos = iniText.find("KnnThreshold=100");
            BOOST_REQUIRE(pos != std::string::npos);
            iniText.replace(pos, std::string("KnnThreshold=100").size(), "KnnThreshold=16");
            std::ofstream out(iniPath, std::ios::trunc);
            out << iniText;
        }

        std::shared_ptr<VectorIndex> qLoaded;
        BOOST_REQUIRE(VectorIndex::LoadIndex(qRaceDir.string(), qLoaded) == ErrorCode::Success);
        std::atomic<bool> stopReader{false};
        std::thread quantReader([&]() {
            auto outCode = ByteArray::Alloc(subvecs);
            const VectorIndex& constRef = *qLoaded;
            while (!stopReader.load(std::memory_order_acquire))
            {
                auto q = qLoaded->GetQuantizer();
                BOOST_CHECK(q != nullptr);
                BOOST_CHECK_EQUAL(qLoaded->GetFeatureDim(), subvecs);
                BOOST_CHECK(qLoaded->QuantizeVector(rawTrain.data(), 1, outCode) == ErrorCode::Success);
                BOOST_CHECK(std::isfinite(
                    constRef.ComputeDistanceBetweenStoredVectors(coded.Data(), coded.Data() + subvecs)));
            }
        });
        qLoaded->SetQuantizerADC(true);
        BOOST_REQUIRE(qLoaded->DrainUpdates() == ErrorCode::Success);
        stopReader.store(true, std::memory_order_release);
        quantReader.join();
        BOOST_CHECK(!qLoaded->IsInKnnStage());
        BOOST_CHECK(qLoaded->GetQuantizer()->GetEnableADC());
    }

    fs::remove_all(tempRoot);
}

BOOST_AUTO_TEST_SUITE_END()
