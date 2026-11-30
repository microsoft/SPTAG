// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/Distributed/WorkerNode.h"
#ifdef SPTAG_FAILURE_TESTS
#include "inc/FailureTestAPI.h"
#endif

namespace SPFreshTest {
using namespace SPTAG;

struct PartitionSearchOutcome {
    ErrorCode status;
    double seconds;
};

template <typename T>
PartitionSearchOutcome ExecutePartitionedSearch(VectorIndex* index, std::shared_ptr<VectorSet>& queryset,
                                int myStart, int myCount, int searchK, int numThreads,
                                std::vector<QueryResult>& results, std::vector<float>* latenciesOut,
                                std::vector<SPANN::SearchStats>* statsOut)
{
    auto* spannIndex = dynamic_cast<SPANN::Index<T>*>(index);
    bool useStats = statsOut != nullptr && spannIndex != nullptr;
    results.resize(myCount);
    for (int i = 0; i < myCount; i++)
        results[i] = QueryResult((const T*)queryset->GetVector(myStart + i), searchK, false);
    if (useStats) statsOut->assign(myCount, SPANN::SearchStats());
    if (latenciesOut) latenciesOut->assign(myCount, 0.0f);
    std::atomic_size_t queriesSent(0);
    std::atomic<ErrorCode> failure{ErrorCode::Success};
    if (myCount > 0 && numThreads <= 0) return {ErrorCode::Fail, 0.0};
    int nThreads = std::min(numThreads, std::max(myCount, 1));
    std::vector<std::thread> threads;
    threads.reserve(nThreads);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < nThreads; i++) {
#ifdef SPTAG_FAILURE_TESTS
        FailureTest::Hit("search.executor.before-thread");
#endif
        try {
        threads.emplace_back([&]() {
            size_t qid;
            while ((qid = queriesSent.fetch_add(1)) < static_cast<size_t>(myCount)) {
                auto t1 = std::chrono::high_resolution_clock::now();
                const auto ec = useStats ? spannIndex->SearchIndex(results[qid], &(*statsOut)[qid])
                    : spannIndex != nullptr ? spannIndex->SearchIndex(results[qid])
                                            : index->SearchIndex(results[qid]);
#ifdef SPTAG_FAILURE_TESTS
                FailureTest::Hit("search.executor.return", static_cast<int>(ec));
#endif
                if (ec != ErrorCode::Success) {
                    auto expected = ErrorCode::Success;
                    failure.compare_exchange_strong(expected, ec);
                    break;
                }
                auto t2 = std::chrono::high_resolution_clock::now();
                if (latenciesOut) (*latenciesOut)[qid] =
                    std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count() / 1000.0f;
            }
        });
        } catch (const std::system_error& e) {
#ifdef SPTAG_FAILURE_TESTS
            FailureTest::Hit("search.executor.thread-creation-error", e.code().value());
#endif
            for (auto& t : threads) t.join();
            throw;
        }
    }
    for (auto& t : threads) t.join();
    return {failure.load(), std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - t0).count() / 1000000.0};
}

// Shared by the distributed benchmark worker and the fault bench.
template <typename T, class Dump>
SPANN::DispatchResult ExecuteWorkerSearch(const SPANN::DispatchCommand& cmd, int nodeIndex, int numNodes,
    int numQueries, int searchK, int numSearchThreads, VectorIndex* index,
    std::shared_ptr<VectorSet>& queryset, SPANN::WorkerNode* router, Dump&& dump) {
    const int myStart = int((long long)nodeIndex * numQueries / numNodes);
    const int myEnd = int((long long)(nodeIndex + 1) * numQueries / numNodes);
    const int myCount = myEnd - myStart;
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Worker %d: Search round %u - %d queries [%d, %d)\n",
                 nodeIndex, cmd.m_round, myCount, myStart, myEnd);
    std::vector<QueryResult> results;
    SPANN::DispatchResult result;
    result.m_dispatchId = cmd.m_dispatchId;
    result.m_round = cmd.m_round;
    double wallTime;
    try {
        auto outcome = ExecutePartitionedSearch<T>(index, queryset, myStart, myCount, searchK,
            std::min(numSearchThreads, myCount), results, nullptr, nullptr);
        if (outcome.status != ErrorCode::Success) {
            result.m_status = SPANN::DispatchResult::Status::Failed;
            result.m_errorCode = static_cast<std::int32_t>(outcome.status);
            return result;
        }
        wallTime = outcome.seconds;
    } catch (const std::system_error& e) {
        if (e.code() != std::errc::resource_unavailable_try_again) throw;
        result.m_status = SPANN::DispatchResult::Status::Failed;
        result.m_errorCode = static_cast<std::int32_t>(ErrorCode::MemoryOverFlow);
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Search worker could not start a query thread: %s\n", e.what());
        return result;
    }
    dump(results, myCount);
    router->FlushRemoteMerges();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Worker %d: Search round %u done - %.1fms\n",
                 nodeIndex, cmd.m_round, wallTime * 1000);
    result.m_status = SPANN::DispatchResult::Status::Success;
    result.m_wallTime = wallTime;
    return result;
}
}
