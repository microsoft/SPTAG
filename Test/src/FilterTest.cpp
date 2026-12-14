// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Core/Common/CommonUtils.h"
#include "inc/Core/ResultIterator.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Helper/SimpleIniReader.h"
#include "inc/Test.h"

#include <atomic>
#include <boost/filesystem.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <unordered_set>

template <typename T>
void BuildWithMetaMapping(SPTAG::IndexAlgoType algo, std::string distCalcMethod, std::shared_ptr<SPTAG::VectorSet> &vec,
                          std::shared_ptr<SPTAG::MetadataSet> &meta, const std::string out)
{

    std::shared_ptr<SPTAG::VectorIndex> vecIndex =
        SPTAG::VectorIndex::CreateInstance(algo, SPTAG::GetEnumValueType<T>());
    BOOST_CHECK(nullptr != vecIndex);

    vecIndex->SetParameter("DistCalcMethod", distCalcMethod);
    vecIndex->SetParameter("NumberOfThreads", "16");

    BOOST_CHECK(SPTAG::ErrorCode::Success == vecIndex->BuildIndex(vec, meta, true));
    BOOST_CHECK(SPTAG::ErrorCode::Success == vecIndex->SaveIndex(out));
}

template <typename T> void SearchWithFilter(const std::string folder, T *vec, SPTAG::SizeType n, int k)
{
    std::cout << "start search with filter" << std::endl;
    std::shared_ptr<SPTAG::VectorIndex> vecIndex;
    BOOST_CHECK(SPTAG::ErrorCode::Success == SPTAG::VectorIndex::LoadIndex(folder, vecIndex));
    BOOST_CHECK(nullptr != vecIndex);
    std::string value = "2";
    std::function<bool(const SPTAG::ByteArray &)> filterFunction = [value](const SPTAG::ByteArray &meta) -> bool {
        std::string metaValue((char *)meta.Data(), meta.Length());
        std::cout << metaValue << std::endl;
        return metaValue != value;
    };
    for (SPTAG::SizeType i = 0; i < n; i++)
    {
        SPTAG::QueryResult res(vec, k, true);
        vecIndex->SearchIndexWithFilter(res, filterFunction);
        std::unordered_set<std::string> resmeta;
        for (int j = 0; j < k; j++)
        {
            resmeta.insert(std::string((char *)res.GetMetadata(j).Data(), res.GetMetadata(j).Length()));
            std::cout << res.GetResult(j)->Dist << "@(" << res.GetResult(j)->VID << ","
                      << std::string((char *)res.GetMetadata(j).Data(), res.GetMetadata(j).Length()) << ") ";
        }
        std::cout << std::endl;
        for (int j = 0; j < k; j++)
        {
            BOOST_CHECK(resmeta.find("2") == resmeta.end());
        }
        vec += vecIndex->GetFeatureDim();
    }
    vecIndex.reset();
}

template <typename T> void FTest(SPTAG::IndexAlgoType algo, std::string distCalcMethod)
{
    SPTAG::SizeType n = 2000, q = 3;
    SPTAG::DimensionType m = 10;
    int k = 3;
    std::vector<T> vec;
    for (SPTAG::SizeType i = 0; i < n; i++)
    {
        for (SPTAG::DimensionType j = 0; j < m; j++)
        {
            vec.push_back((T)i);
        }
    }

    std::vector<T> query;
    for (SPTAG::SizeType i = 0; i < q; i++)
    {
        for (SPTAG::DimensionType j = 0; j < m; j++)
        {
            query.push_back((T)i * 2);
        }
    }

    std::vector<char> meta;
    std::vector<std::uint64_t> metaoffset;
    for (SPTAG::SizeType i = 0; i < n; i++)
    {
        metaoffset.push_back((std::uint64_t)meta.size());
        std::string a = std::to_string(i);
        for (size_t j = 0; j < a.length(); j++)
            meta.push_back(a[j]);
    }
    metaoffset.push_back((std::uint64_t)meta.size());

    std::shared_ptr<SPTAG::VectorSet> vecset(new SPTAG::BasicVectorSet(
        SPTAG::ByteArray((std::uint8_t *)vec.data(), sizeof(T) * n * m, false), SPTAG::GetEnumValueType<T>(), m, n));

    std::shared_ptr<SPTAG::MetadataSet> metaset(new SPTAG::MemMetadataSet(
        SPTAG::ByteArray((std::uint8_t *)meta.data(), meta.size() * sizeof(char), false),
        SPTAG::ByteArray((std::uint8_t *)metaoffset.data(), metaoffset.size() * sizeof(std::uint64_t), false), n));

    BuildWithMetaMapping<T>(algo, distCalcMethod, vecset, metaset, "testindices");

    SearchWithFilter<T>("testindices", query.data(), q, k);
}

BOOST_AUTO_TEST_SUITE(FilterTest)

BOOST_AUTO_TEST_CASE(BKTTest)
{
    FTest<float>(SPTAG::IndexAlgoType::BKT, "L2");
}

namespace
{
std::shared_ptr<SPTAG::MetadataSet> BuildInt64Metadata(const std::vector<std::int64_t> &values)
{
    const SPTAG::SizeType count = static_cast<SPTAG::SizeType>(values.size());
    SPTAG::ByteArray metaBytes = SPTAG::ByteArray::Alloc(values.size() * sizeof(std::int64_t));
    if (!values.empty())
    {
        std::memcpy(metaBytes.Data(), values.data(), values.size() * sizeof(std::int64_t));
    }
    SPTAG::ByteArray offsetBytes = SPTAG::ByteArray::Alloc((values.size() + 1) * sizeof(std::uint64_t));
    auto *offsets = reinterpret_cast<std::uint64_t *>(offsetBytes.Data());
    for (std::size_t i = 0; i <= values.size(); ++i)
    {
        offsets[i] = i * sizeof(std::int64_t);
    }
    return std::make_shared<SPTAG::MemMetadataSet>(std::move(metaBytes), std::move(offsetBytes), count);
}

bool DecodeInt64Meta(const SPTAG::ByteArray &meta, std::int64_t &out)
{
    if (meta.Data() == nullptr || meta.Length() != sizeof(std::int64_t))
        return false;
    std::memcpy(&out, meta.Data(), sizeof(std::int64_t));
    return true;
}
} // namespace

BOOST_AUTO_TEST_CASE(BKTSelectivityAndMaxCheckBudgetTest)
{
    const SPTAG::SizeType n = 1000;
    const SPTAG::DimensionType dim = 8;
    std::vector<float> vectors(n * dim);
    std::vector<std::int64_t> payloads(n);
    for (SPTAG::SizeType i = 0; i < n; ++i)
    {
        for (SPTAG::DimensionType d = 0; d < dim; ++d)
            vectors[i * dim + d] = static_cast<float>(i);
        // Include 0x0A ('\n') and 0x00 bytes inside raw binary payloads
        payloads[i] = 1700000000LL + static_cast<std::int64_t>(i) * 256LL + ((i % 2 == 0) ? 0x0ALL : 0x00LL);
    }

    auto vecSet = std::make_shared<SPTAG::BasicVectorSet>(
        SPTAG::ByteArray(reinterpret_cast<std::uint8_t *>(vectors.data()), vectors.size() * sizeof(float), false),
        SPTAG::VectorValueType::Float, dim, n);
    auto metaSet = BuildInt64Metadata(payloads);

    auto index = SPTAG::VectorIndex::CreateInstance(SPTAG::IndexAlgoType::BKT, SPTAG::VectorValueType::Float);
    BOOST_REQUIRE(index != nullptr);
    index->SetParameter("DistCalcMethod", "L2");
    index->SetParameter("NumberOfThreads", "2");
    index->SetParameter("MaxCheck", "2048");
    BOOST_REQUIRE(index->BuildIndex(vecSet, metaSet, false) == SPTAG::ErrorCode::Success);

    // Low selectivity (~2% match: multiples of 50) still fills Top-5 via iterator expansion
    auto every50Filter = [](const SPTAG::ByteArray &meta) {
        std::int64_t v = 0;
        if (!DecodeInt64Meta(meta, v))
            return false;
        const std::int64_t idx = (v - 1700000000LL) >> 8;
        return idx % 50 == 0;
    };

    SPTAG::QueryResult res(vectors.data(), 5, true, true);
    BOOST_REQUIRE(index->SearchIndexWithFilter(res, every50Filter, 2048) == SPTAG::ErrorCode::Success);
    const SPTAG::SizeType expectedIDs[5] = {0, 50, 100, 150, 200};
    for (int k = 0; k < 5; ++k)
    {
        BOOST_CHECK_EQUAL(res.GetResult(k)->VID, expectedIDs[k]);
        std::int64_t decoded = 0;
        BOOST_REQUIRE(DecodeInt64Meta(res.GetMetadata(k), decoded));
        BOOST_CHECK_EQUAL(decoded, payloads[expectedIDs[k]]);
        BOOST_CHECK_EQUAL(res.GetVec(k).Length(), dim * sizeof(float));
    }

    // 0% match respects explicit maxCheck budget instead of scanning unboundedly
    SPTAG::QueryResult emptyRes(vectors.data(), 5, true);
    BOOST_REQUIRE(
        index->SearchIndexWithFilter(emptyRes, [](const SPTAG::ByteArray &) { return false; }, 64) ==
        SPTAG::ErrorCode::Success);
    BOOST_CHECK_EQUAL(emptyRes.GetResult(0)->VID, -1);
    BOOST_CHECK_LE(emptyRes.GetScanned(), 160);

    // Batch SearchIndexWithFilter across multiple queries
    std::vector<SPTAG::BasicResult> batchOut(2 * 3);
    std::vector<float> batchQueries(2 * dim, 0.0f);
    for (SPTAG::DimensionType d = 0; d < dim; ++d)
        batchQueries[dim + d] = 52.0f;
    BOOST_REQUIRE(
        index->SearchIndexWithFilter(batchQueries.data(), 2, 3, true, batchOut.data(), every50Filter, 2048) ==
        SPTAG::ErrorCode::Success);
    BOOST_CHECK_EQUAL(batchOut[0].VID, 0);
    BOOST_CHECK_EQUAL(batchOut[3].VID, 50);
}

BOOST_AUTO_TEST_CASE(SPANNMultiLayerDynamicLifecycleFilterTest)
{
    const auto tmpDir =
        boost::filesystem::temp_directory_path() / boost::filesystem::unique_path("sptag-spann-filter-%%%%-%%%%");
    boost::filesystem::create_directories(tmpDir);

    struct DirCleanup
    {
        boost::filesystem::path dir;
        ~DirCleanup() { boost::filesystem::remove_all(dir); }
    } cleanup{tmpDir};

    const SPTAG::DimensionType dim = 4;
    const SPTAG::SizeType baseNum = 80;
    std::vector<std::uint8_t> baseVecs(baseNum * dim);
    std::vector<std::int64_t> baseTs(baseNum);
    for (SPTAG::SizeType i = 0; i < baseNum; ++i)
    {
        for (SPTAG::DimensionType d = 0; d < dim; ++d)
            baseVecs[i * dim + d] = static_cast<std::uint8_t>(i * 2);
        // Odd IDs get recent timestamps [2000..], even IDs (including many centroids) get old [1000..]
        baseTs[i] = ((i % 2) == 1 ? 2000LL : 1000LL) + i;
    }

    auto spann = std::make_shared<SPTAG::SPANN::Index<std::uint8_t>>();
    auto setParam = [&](const char *k, const std::string &v, const char *sec = "BuildSSDIndex") {
        BOOST_REQUIRE(spann->SetParameter(k, v.c_str(), sec) == SPTAG::ErrorCode::Success);
    };
    setParam("IndexDirectory", tmpDir.string(), "Base");
    setParam("DistCalcMethod", "L2", "Base");
    setParam("IndexAlgoType", "BKT", "Base");
    setParam("ValueType", "UInt8", "Base");
    setParam("isExecute", "true", "SelectHead");
    setParam("SelectHeadType", "Random", "SelectHead");
    setParam("Ratio", "0.25", "SelectHead");
    setParam("NumberOfThreads", "1", "SelectHead");
    setParam("isExecute", "true", "BuildHead");
    setParam("NumberOfThreads", "1", "BuildHead");
    setParam("NeighborhoodSize", "8", "BuildHead");
    setParam("RefineIterations", "1", "BuildHead");
    setParam("isExecute", "true");
    setParam("BuildSsdIndex", "true");
    setParam("Storage", "FILEIO");
    setParam("Layers", "1");
    setParam("ShareDB", "true");
    setParam("NumberOfThreads", "1");
    setParam("SearchThreadNum", "2");
    setParam("AppendThreadNum", "1");
    setParam("StartFileSizeGB", "1");
    setParam("Update", "true");
    setParam("AsyncMergeInSearch", "false");
    setParam("ExcludeHead", "false");
    setParam("ReplicaCount", "2");
    setParam("InternalResultNum", "8");
    setParam("SearchInternalResultNum", "4");
    setParam("IterativeSearchHeadBatch", "4");
    setParam("MaxCheck", "256");
    setParam("MaxID", "10000");
    setParam("EnableDynamicLayers", "true");
    setParam("EnableDynamicLayerShrink", "true");
    setParam("HeadMemoryLowWatermark", "1");
    setParam("HeadMemoryHighWatermark", "1000000");
    setParam("HeadMemoryTarget", "2000");

    auto vecSet = std::make_shared<SPTAG::BasicVectorSet>(
        SPTAG::ByteArray(baseVecs.data(), baseVecs.size(), false), SPTAG::VectorValueType::UInt8, dim, baseNum);
    auto metaSet = BuildInt64Metadata(baseTs);
    BOOST_REQUIRE(spann->BuildIndex(vecSet, metaSet, false) == SPTAG::ErrorCode::Success);

    auto waitIdle = [&]() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!spann->AllFinished() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        BOOST_REQUIRE(spann->AllFinished());
    };
    waitIdle();

    auto recentFilter = [](const SPTAG::ByteArray &meta) {
        std::int64_t ts = 0;
        return DecodeInt64Meta(meta, ts) && ts >= 2000LL;
    };

    // Query at VID 0 ([0,0,0,0]): nearest odd VIDs are 1, 3, 5, 7
    SPTAG::QueryResult q1(baseVecs.data(), 4, true);
    BOOST_REQUIRE(spann->SearchIndexWithFilter(q1, recentFilter) == SPTAG::ErrorCode::Success);
    BOOST_CHECK_EQUAL(q1.GetResult(0)->VID, 1);
    BOOST_CHECK_EQUAL(q1.GetResult(1)->VID, 3);
    BOOST_CHECK_EQUAL(q1.GetResult(2)->VID, 5);
    BOOST_CHECK_EQUAL(q1.GetResult(3)->VID, 7);

    // Dynamically AddIndex a vector at [1,1,1,1] (between VID 0 and VID 1) with timestamp 3005, and delete VID 1
    std::vector<std::uint8_t> addVec(dim, 1);
    auto addMeta = BuildInt64Metadata({3005LL});
    BOOST_REQUIRE(spann->AddIndex(addVec.data(), 1, dim, addMeta) == SPTAG::ErrorCode::Success);
    BOOST_REQUIRE(spann->DeleteIndex(1) == SPTAG::ErrorCode::Success);
    waitIdle();

    // Grow SPANN from 1 layer to 2 layers and verify filtered search + iterator across multi-layer routing
    setParam("Ratio", "0.25", "SelectHead");
    setParam("HeadMemoryTarget", std::to_string(spann->GetHeadMemoryUsage() / 2));
    BOOST_REQUIRE(spann->GrowTopLayer() == SPTAG::ErrorCode::Success);
    waitIdle();
    BOOST_CHECK_EQUAL(spann->GetParameter("Layers", "BuildSSDIndex"), "2");

    SPTAG::QueryResult q2(baseVecs.data(), 3, true);
    BOOST_REQUIRE(spann->SearchIndexWithFilter(q2, recentFilter) == SPTAG::ErrorCode::Success);
    BOOST_CHECK_EQUAL(q2.GetResult(0)->VID, baseNum); // newly added vector at [1,1,1,1]
    BOOST_CHECK_EQUAL(q2.GetResult(1)->VID, 3);       // VID 1 was deleted
    BOOST_CHECK_EQUAL(q2.GetResult(2)->VID, 5);
    std::int64_t topTs = 0;
    BOOST_REQUIRE(DecodeInt64Meta(q2.GetMetadata(0), topTs));
    BOOST_CHECK_EQUAL(topTs, 3005LL);

    // Verify posting scan budget decoupling: explicit maxPostingLimit=3 caps layer-0 posting reads to <= 3
    SPTAG::QueryResult unmatchQuery(baseVecs.data(), 5, false);
    BOOST_REQUIRE(
        spann->SearchIndexWithFilter(unmatchQuery, [](const SPTAG::ByteArray &) { return false; },
                                     /*maxCheck=*/256, /*p_searchDeleted=*/false, /*maxPostingLimit=*/3) ==
        SPTAG::ErrorCode::Success);
    BOOST_CHECK_EQUAL(unmatchQuery.GetResult(0)->VID, -1);
    BOOST_CHECK_LE(unmatchQuery.GetScanned(), 3);
    BOOST_CHECK_GE(unmatchQuery.GetScanned(), 1);

    // Verify [BuildSSDIndex] FilterPostingLimit config parameter is also honored when maxPostingLimit == 0
    setParam("FilterPostingLimit", "2");
    SPTAG::QueryResult cfgLimitQuery(baseVecs.data(), 5, false);
    BOOST_REQUIRE(
        spann->SearchIndexWithFilter(cfgLimitQuery, [](const SPTAG::ByteArray &) { return false; }) ==
        SPTAG::ErrorCode::Success);
    BOOST_CHECK_LE(cfgLimitQuery.GetScanned(), 2);

    // Save & reload index and verify streaming GetIterator with filter
    BOOST_REQUIRE(spann->SaveIndex(tmpDir.string()) == SPTAG::ErrorCode::Success);
    spann.reset();

    std::shared_ptr<SPTAG::VectorIndex> reloaded;
    BOOST_REQUIRE(SPTAG::VectorIndex::LoadIndex(tmpDir.string(), reloaded) == SPTAG::ErrorCode::Success);
    auto iter = reloaded->GetIterator(baseVecs.data(), false, recentFilter, 256, 32);
    BOOST_REQUIRE(iter != nullptr);
    auto batch1 = iter->Next(2);
    BOOST_REQUIRE_EQUAL(batch1->GetResultNum(), 2);
    BOOST_CHECK_EQUAL(batch1->GetResult(0)->VID, baseNum);
    BOOST_CHECK_EQUAL(batch1->GetResult(1)->VID, 3);
    auto batch2 = iter->Next(2);
    BOOST_REQUIRE_EQUAL(batch2->GetResultNum(), 2);
    BOOST_CHECK_EQUAL(batch2->GetResult(0)->VID, 5);
    BOOST_CHECK_EQUAL(batch2->GetResult(1)->VID, 7);
    iter->Close();
}

BOOST_AUTO_TEST_CASE(ConcurrentAddAndFilterSearchTest)
{
    const SPTAG::DimensionType dim = 8;
    const SPTAG::SizeType initNum = 64;
    std::vector<float> initVecs(initNum * dim);
    std::vector<std::int64_t> initTs(initNum);
    for (SPTAG::SizeType i = 0; i < initNum; ++i)
    {
        for (SPTAG::DimensionType d = 0; d < dim; ++d)
            initVecs[i * dim + d] = static_cast<float>(i);
        initTs[i] = 10000LL + i;
    }

    auto index = SPTAG::VectorIndex::CreateInstance(SPTAG::IndexAlgoType::BKT, SPTAG::VectorValueType::Float);
    index->SetParameter("DistCalcMethod", "L2");
    index->SetParameter("NumberOfThreads", "2");
    BOOST_REQUIRE(
        index->BuildIndex(
            std::make_shared<SPTAG::BasicVectorSet>(
                SPTAG::ByteArray(reinterpret_cast<std::uint8_t *>(initVecs.data()), initVecs.size() * sizeof(float), false),
                SPTAG::VectorValueType::Float, dim, initNum),
            BuildInt64Metadata(initTs), false) == SPTAG::ErrorCode::Success);

    std::atomic<bool> done{false};
    std::atomic<bool> failed{false};
    std::thread writer([&]() {
        for (int step = 0; step < 120; ++step)
        {
            std::vector<float> v(dim, static_cast<float>(initNum + step));
            auto m = BuildInt64Metadata({20000LL + step});
            if (index->AddIndex(v.data(), 1, dim, m) != SPTAG::ErrorCode::Success)
            {
                failed.store(true, std::memory_order_relaxed);
            }
        }
        done.store(true, std::memory_order_release);
    });

    auto readerFn = [&]() {
        std::vector<float> q(dim, 70.0f);
        while (!done.load(std::memory_order_acquire))
        {
            SPTAG::QueryResult res(q.data(), 4, true);
            if (index->SearchIndexWithFilter(
                    res,
                    [](const SPTAG::ByteArray &meta) {
                        std::int64_t ts = 0;
                        return DecodeInt64Meta(meta, ts) && (ts >= 20000LL || (ts % 2 == 0));
                    },
                    512) != SPTAG::ErrorCode::Success)
            {
                failed.store(true, std::memory_order_relaxed);
            }
        }
    };
    std::thread r1(readerFn);
    std::thread r2(readerFn);
    writer.join();
    r1.join();
    r2.join();
    BOOST_CHECK(!failed.load(std::memory_order_relaxed));
}

BOOST_AUTO_TEST_SUITE_END()
