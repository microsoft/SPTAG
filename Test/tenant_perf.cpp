// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Standalone in-process benchmark; compile the same source against both revisions.
#include "inc/Core/VectorIndex.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Helper/SimpleIniReader.h"
#ifdef TENANT_BENCH_CLIENT
#include "inc/ClientInterface.h"
#endif
#ifdef TENANT_BENCH_CURRENT
#include "inc/Core/SPANN/ExtraRocksDBController.h"
#include "inc/Core/SPANN/TenantIndexManager.h"
#include <rocksdb/iostats_context.h>
#include <rocksdb/perf_context.h>
#include <rocksdb/perf_level.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <sys/resource.h>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <thread>

using namespace SPTAG;
using Clock = std::chrono::steady_clock;

namespace
{
void Check(ErrorCode status)
{
    if (status != ErrorCode::Success)
        throw std::runtime_error("SPTAG status " + std::to_string(static_cast<int>(status)));
}

uint64_t EnvironmentNumber(const char *name, uint64_t fallback)
{
    const char *value = std::getenv(name);
    if (!value)
        return fallback;
    std::string text(value);
    size_t end = 0;
    auto result = std::stoull(text, &end);
    if (text.empty() || text[0] == '-' || end != text.size())
        throw std::runtime_error(std::string("Invalid ") + name);
    return result;
}

const Helper::IniReader *BenchmarkProfile()
{
    static Helper::IniReader profile;
    static const char *path = std::getenv("TENANT_PERF_CONFIG");
    static const bool loaded = [&] {
        if (path)
            Check(profile.LoadIniFile(path));
        return true;
    }();
    return loaded && path ? &profile : nullptr;
}

#ifdef TENANT_BENCH_CURRENT
SPANN::TenantIndexManager::Limits BenchmarkLimits(int slots)
{
    SPANN::TenantIndexManager::Limits limits;
    limits.maxTenants = EnvironmentNumber("TENANT_PERF_MAX_TENANTS", 1024);
    limits.maxResidentTenants = slots;
    auto maxVectors = EnvironmentNumber("TENANT_PERF_MAX_VECTORS", limits.maxVectorsPerTenant);
    if (maxVectors < 64 || maxVectors > uint64_t(MaxSize))
        throw std::runtime_error("Vector capacity must be between 64 and MaxSize");
    limits.maxVectorsPerTenant = SizeType(maxVectors);
    auto cacheMiB = EnvironmentNumber("TENANT_PERF_CACHE_MIB", limits.cacheBytes >> 20);
    if (cacheMiB < 1 || cacheMiB > 4096)
        throw std::runtime_error("Cache budget must be between 1 and 4096 MiB");
    limits.cacheBytes = cacheMiB << 20;
    limits.maxResidentBytes = EnvironmentNumber("TENANT_PERF_RESIDENT_BYTES", limits.maxResidentBytes);
    limits.residentWaitMilliseconds =
        uint32_t(EnvironmentNumber("TENANT_PERF_RESIDENT_WAIT_MS", limits.residentWaitMilliseconds));
    limits.autoCheckpoint = EnvironmentNumber("TENANT_PERF_AUTO_CHECKPOINT", 1) != 0;
    if (std::getenv("TENANT_PERF_CHECKPOINT_LOG_KIB"))
        limits.checkpointLogBytes = EnvironmentNumber("TENANT_PERF_CHECKPOINT_LOG_KIB", 1024) << 10;
    if (std::getenv("TENANT_PERF_CHECKPOINT_MIN_SEC"))
        limits.checkpointMinIntervalSeconds = uint32_t(EnvironmentNumber("TENANT_PERF_CHECKPOINT_MIN_SEC", 0));
    if (const char *storage = std::getenv("SPTAG_POSTING_STORAGE"))
        if (!Helper::Convert::ConvertStringTo<Storage>(storage, limits.posting.storage))
            throw std::runtime_error("Invalid SPTAG_POSTING_STORAGE");
    if (const char *pd = std::getenv("SPTAG_TIKV_PD"))
        limits.posting.tikvPDAddresses = pd;
    if (const char *prefix = std::getenv("SPTAG_TIKV_PREFIX"))
        limits.posting.tikvKeyPrefix = prefix;
    return limits;
}
#endif

struct Vectors
{
    int32_t count = 0, dimension = 0;
    ByteArray data;
    explicit Vectors(const std::string &path)
    {
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char *>(&count), 4);
        in.read(reinterpret_cast<char *>(&dimension), 4);
        if (!in || count <= 0 || dimension != 128 ||
            std::filesystem::file_size(path) != 8 + uint64_t(count) * dimension)
            throw std::runtime_error("Expected DEFAULT UInt8 128D input: " + path);
        data = ByteArray::Alloc(uint64_t(count) * dimension);
        in.read(reinterpret_cast<char *>(data.Data()), data.Length());
        if (!in)
            throw std::runtime_error("Incomplete input: " + path);
    }
    ByteArray Row(int id, int rows = 1) const
    {
        if (id < 0 || rows < 1 || int64_t(id) + rows > count)
            throw std::runtime_error("Vector range out of bounds");
        return ByteArray(data.Data() + uint64_t(id) * dimension, uint64_t(rows) * dimension, false);
    }
};

struct Engine
{
    std::shared_ptr<VectorIndex> index;
#ifdef TENANT_BENCH_CLIENT
    std::unique_ptr<AnnClient> client;
#endif
#ifdef TENANT_BENCH_CURRENT
    std::shared_ptr<SPANN::SharedRocksDB> directState, directRecovery;
    std::map<std::string, std::shared_ptr<VectorIndex>> directIndexes;
    std::unique_ptr<SPANN::TenantIndexManager> node;
#endif
    void Open(const std::string &mode, const std::string &root, int slots)
    {
#ifdef TENANT_BENCH_CLIENT
        if (mode == "client")
        {
            const auto separator = root.rfind(':');
            if (separator == std::string::npos)
                throw std::runtime_error("Client endpoint must be HOST:PORT");
            client = std::make_unique<AnnClient>(root.substr(0, separator).c_str(),
                                                  root.substr(separator + 1).c_str());
            const auto deadline = Clock::now() + std::chrono::seconds(30);
            while (!client->IsConnected() && Clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (!client->IsConnected())
                throw std::runtime_error("Client connection failed");
            return;
        }
#endif
        if (mode == "legacy")
            Check(VectorIndex::LoadIndex(root, index));
#ifdef TENANT_BENCH_CURRENT
        else if (mode == "tenant" || mode == "direct")
        {
            auto limits = BenchmarkLimits(slots);
            Check(SPANN::TenantIndexManager::Open(root, limits, node));
            if (mode == "direct")
            {
                SPANN::TenantIndexManager::NodeStats state;
                std::vector<SPANN::TenantIndexManager::TenantStats> tenants;
                node->GetStats(state, tenants);
                if (tenants.empty() || size_t(slots) < tenants.size() ||
                    std::getenv("TENANT_PERF_RESIDENT_BYTES"))
                    throw std::runtime_error("Direct control requires all tenant slots and no byte-pressure override");
                std::filesystem::path work;
                for (const auto &entry : std::filesystem::directory_iterator(root))
                    if (entry.is_directory() && entry.path().filename().string().rfind("work-", 0) == 0)
                    {
                        if (!work.empty())
                            throw std::runtime_error("Ambiguous recovered work directory");
                        work = entry.path();
                    }
                if (work.empty())
                    throw std::runtime_error("Missing recovered work directory");
                Check(node->Close());
                node.reset();
                auto cache = std::shared_ptr<rocksdb::Cache>(rocksdb::NewLRUCache(limits.cacheBytes));
                Check(SPANN::SharedRocksDB::Open(root + "/recovery", {"recovery_log", "catalog", "recovery_meta"},
                                                 directRecovery, false, cache));
                Check(SPANN::SharedRocksDB::Open((work / "state").string(),
                                                 {"postings", "head_snapshots", "checkpoint_meta"}, directState, false,
                                                 cache));
                for (const auto &tenant : tenants)
                    Check(VectorIndex::LoadIndex((work / ("index-" + std::to_string(tenant.indexID))).string(),
                                                 directIndexes[tenant.name],
                                                 directState->PostingView(tenant.name, tenant.indexID)));
            }
        }
#endif
        else
            throw std::runtime_error("Unsupported mode: " + mode);
    }
    ErrorCode Search(const std::string &name, const ByteArray &query, std::vector<BasicResult> &results)
    {
#ifdef TENANT_BENCH_CLIENT
        if (client)
        {
            auto response = client->SearchTenant(name.c_str(), query, 5, "UInt8");
            results = response->results;
            return response->status;
        }
#endif
#ifdef TENANT_BENCH_CURRENT
        if (node)
            return node->Search(name, query, 5, results, VectorValueType::UInt8, 128);
        if (!directIndexes.empty())
        {
            auto found = directIndexes.find(name);
            if (found == directIndexes.end())
                return ErrorCode::VectorNotFound;
            QueryResult q(query.Data(), 5, false);
            auto status = found->second->SearchIndex(q);
            results.assign(q.GetResults(), q.GetResults() + 5);
            return status;
        }
#endif
        QueryResult q(query.Data(), 5, false);
        auto status = index->SearchIndex(q);
        results.assign(q.GetResults(), q.GetResults() + 5);
        return status;
    }
    void Stats(std::ostream &out)
    {
#ifdef TENANT_BENCH_CURRENT
        if (node)
        {
            SPANN::TenantIndexManager::NodeStats state;
            std::vector<SPANN::TenantIndexManager::TenantStats> tenants;
            node->GetStats(state, tenants);
            out << "node," << state.residentTenants << "," << state.maxResidentTenants << "," << state.residentBytes
                << "," << state.maxResidentBytes << "," << state.overByteTarget << "," << state.failed << "\n";
            for (const auto &t : tenants)
                out << "cache," << t.name << "," << t.cacheHits << "," << t.cacheMisses << "," << t.loads << ","
                    << t.evictions << "," << t.snapshotBytes << "," << t.lastLoadMs << "," << t.lastEvictionMs << "\n";
        }
#endif
    }
};

void BuildLegacy(const std::string &root, const Vectors &vectors, int count, bool nativeSettings = false)
{
    if (std::filesystem::exists(root))
        throw std::runtime_error("Build requires a new root");
    std::filesystem::create_directories(root);
    auto index = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::UInt8);
    if (const auto *profile = BenchmarkProfile())
        for (const auto *section : {"Base", "SelectHead", "BuildHead", "BuildSSDIndex"})
            for (const auto &parameter : profile->GetParameters(section))
                Check(index->SetParameter(parameter.first.c_str(), parameter.second.c_str(), section));
    const auto set = [&](const char *section, const char *key, const std::string &value) {
        Check(index->SetParameter(key, value.c_str(), section));
    };
    // Use SPANN defaults apart from the tenant-compatible build and lifecycle settings.
    set("Base", "ValueType", "UInt8");
    set("Base", "Dim", "128");
    set("Base", "DistCalcMethod", "L2");
    set("Base", "IndexDirectory", root);
    set("Base", "DataCapacity", "1000000");
    set("SelectHead", "isExecute", "true");
    set("BuildHead", "isExecute", "true");
    set("BuildHead", "DataCapacity", "1000000");
    if (!nativeSettings)
        set("BuildHead", "DeletePercentageForRefine", "2");
    set("BuildSSDIndex", "isExecute", "true");
    set("BuildSSDIndex", "BuildSsdIndex", "true");
    set("BuildSSDIndex", "TmpDir", root);
    const char *legacyStorage = std::getenv("SPTAG_POSTING_STORAGE");
    if (legacyStorage && std::string(legacyStorage) == "FILEIO")
    {
        set("Base", "DataCapacity", "4194304");
        set("BuildHead", "DataCapacity", "4194304");
        set("BuildSSDIndex", "StartFileSizeGB", "1");
        set("BuildSSDIndex", "GrowthFileSizeGB", "1");
        set("BuildSSDIndex", "MaxFileSizeGB", "4");
    }
    set("BuildSSDIndex", "Storage", legacyStorage ? legacyStorage : "ROCKSDBIO");
    set("BuildSSDIndex", "Update", "true");
    // Read-only measurements must not trigger background merges.
    set("BuildSSDIndex", "AsyncMergeInSearch", "false");
    Check(index->BuildIndex(vectors.Row(0, count).Data(), count, 128));
    Check(index->SaveIndex(root));
}

double CpuSeconds(const rusage &r)
{
    return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6;
}

#ifdef TENANT_BENCH_CURRENT
void ClonePrivate(const std::string &root, const std::string &destination, const std::string &name)
{
    if (std::filesystem::exists(destination))
        throw std::runtime_error("Private clone requires a new root");
    Engine engine;
    engine.Open("tenant", root, 128);
    SPANN::TenantIndexManager::NodeStats state;
    std::vector<SPANN::TenantIndexManager::TenantStats> tenants;
    engine.node->GetStats(state, tenants);
    auto found = std::find_if(tenants.begin(), tenants.end(), [&](const auto &tenant) { return tenant.name == name; });
    if (found == tenants.end())
        throw std::runtime_error("Missing tenant to clone");
    auto prefix = SPANN::SharedRocksDB::Namespace(name, found->indexID);
    Check(engine.node->Close());
    engine.node.reset();
    engine.Open("direct", root, 128);
    auto index = engine.directIndexes.at(name);
    Check(index->SetParameter("IndexDirectory", destination.c_str(), "Base"));
    Check(index->SetParameter("TmpDir", destination.c_str(), "BuildSSDIndex"));
    std::filesystem::create_directories(destination);
    Check(index->SaveIndex(destination, nullptr, true));
    auto kv = destination + "/" + index->GetParameter("KVFile", "BuildSSDIndex") + "_0";
    SPANN::RocksDBIO privateStore(kv.c_str(), false);
    if (!privateStore.Available())
        throw std::runtime_error("Cannot open private RocksDB");
    uint64_t postings = 0, bytes = 0;
    Check(engine.directState->Scan("postings", prefix, [&](const std::string &key, const std::string &value) {
        uint64_t postingID;
        if (!SPANN::SharedRocksDB::DecodeNumber(key.substr(prefix.size()), postingID) || postingID > MaxSize)
            throw std::runtime_error("Invalid source posting key");
        // Match upstream construction; Put can change RocksDB's SST/blob placement.
        int mergedBytes = 0;
        Check(privateStore.MergeWithCAS(SizeType(postingID), value, std::chrono::microseconds::max(), nullptr,
                                        mergedBytes));
        if (mergedBytes < 0 || size_t(mergedBytes) != value.size())
            throw std::runtime_error("Private clone changed posting size");
        ++postings;
        bytes += value.size();
        return ErrorCode::Success;
    }));
    std::cout << "cloned_postings," << postings << "," << bytes << "\n";
}

void BuildMany(const std::string &root, const std::string &manifest)
{
    if (std::filesystem::exists(root))
        throw std::runtime_error("Build requires a new root");
    std::ifstream input(manifest);
    if (!input)
        throw std::runtime_error("Cannot open tenant input manifest");
    Engine engine;
    engine.Open("tenant", root, 8);
    std::string name, path;
    int count, tenants = 0;
    auto started = Clock::now();
    while (input >> name)
    {
        if (!(input >> path >> count))
            throw std::runtime_error("Malformed tenant input manifest");
        Vectors vectors(path);
        auto start = Clock::now();
        Check(engine.node->Create(name, VectorValueType::UInt8, 128, DistCalcMethod::L2, vectors.Row(0, count), count,
                                  IndexAlgoType::Undefined, 0, BenchmarkProfile()));
        std::cout << "build," << name << "," << count << ","
                  << std::chrono::duration<double>(Clock::now() - start).count() << std::endl;
        ++tenants;
    }
    if (!input.eof() || !tenants)
        throw std::runtime_error("Malformed or empty tenant input manifest");
    Check(engine.node->Close());
    std::cout << "build_seconds," << std::chrono::duration<double>(Clock::now() - started).count() << std::endl;
}
#endif

void Updates(int argc, char **argv)
{
    if (argc != 11 && argc != 12)
        throw std::runtime_error("updates ROOT VECTORS QUERIES OUT INITIAL TOTAL BATCH WRITERS READERS [legacy|tenant]");
    const bool matched = argc == 12;
    const std::string mode = matched ? argv[11] : "tenant";
    const bool forceCompaction = EnvironmentNumber("TENANT_PERF_FORCE_COMPACTION", 1) != 0;
    if (mode != "legacy" && mode != "tenant")
        throw std::runtime_error("Update mode must be legacy or tenant");
#ifndef TENANT_BENCH_CURRENT
    if (mode != "legacy")
        throw std::runtime_error("This binary only supports legacy updates");
#endif
    const std::string root = argv[2], output = argv[5];
    Vectors vectors(argv[3]), queries(argv[4]);
    int initial = std::stoi(argv[6]), total = std::stoi(argv[7]), batch = std::stoi(argv[8]);
    int writers = std::stoi(argv[9]), readers = std::stoi(argv[10]);
    if (initial < 64 || total < 1 || batch < 1 || total % batch || writers < 1 || readers < 0 || writers > 16 ||
        readers > 16 || int64_t(initial) + total > vectors.count || std::filesystem::exists(output))
        throw std::runtime_error("Invalid update workload or existing output");
    std::filesystem::create_directories(output);
    Engine engine;
    auto buildStart = Clock::now();
    if (mode == "legacy")
    {
        BuildLegacy(root, vectors, initial, true);
        engine.Open(mode, root, 8);
    }
#ifdef TENANT_BENCH_CURRENT
    else
    {
        engine.Open(mode, root, 8);
        Check(engine.node->Create("only", VectorValueType::UInt8, 128, DistCalcMethod::L2, vectors.Row(0, initial), initial,
                                  IndexAlgoType::Undefined, 0, BenchmarkProfile()));
    }
#endif
    {
        std::ofstream build(output + "/build.csv");
        build.exceptions(std::ios::badbit | std::ios::failbit);
        build << std::setprecision(10) << "mode,count,build_and_initial_save_s\n" << mode << "," << initial << ","
              << std::chrono::duration<double>(Clock::now() - buildStart).count() << "\n";
    }
    auto save = [&] {
        if (engine.index)
            Check(engine.index->SaveIndex(root));
#ifdef TENANT_BENCH_CURRENT
        else
            Check(engine.node->Checkpoint());
#endif
    };
    auto close = [&] {
        engine.index.reset();
#ifdef TENANT_BENCH_CURRENT
        if (engine.node)
        {
            Check(engine.node->Close());
            engine.node.reset();
        }
#endif
    };
    std::ofstream metrics(output + "/updates.csv"), mapping(output + "/id-map.csv");
    std::ofstream batches(output + "/query-batches.csv"), reads(output + "/read-timeline.csv"),
        writes(output + "/write-timeline.csv");
    metrics.exceptions(std::ios::badbit | std::ios::failbit);
    mapping.exceptions(std::ios::badbit | std::ios::failbit);
    for (auto *stream : {&batches, &reads, &writes})
    {
        stream->exceptions(std::ios::badbit | std::ios::failbit);
        *stream << std::setprecision(10);
    }
    metrics << "phase,count,insert_s,checkpoint_s,vectors_per_s,query_count,query_errors,p50_ms,p95_ms,p99_ms"
            << (matched ? ",compaction_s,drain_s\n" : "\n");
    mapping << "input_id,assigned_id\n";
    batches << "phase," << (matched ? "round," : "") << "queries,threads,elapsed_s,qps,p50_ms,p95_ms,p99_ms\n";
    reads << "phase,thread,start_ms,end_ms\n";
    writes << "phase,input_id,assigned_id,start_ms,end_ms\n";
    std::vector<int> sourceID(initial + total, -1);
    for (int i = 0; i < initial; ++i)
        sourceID[i] = i;
    auto accuracy = [&](int phase, int round) {
        const auto *profile = BenchmarkProfile();
        int threads = profile ? profile->GetParameter("Benchmark", "NumSearchThreads", 1) : 1;
        if (threads < 1 || threads > 128)
            throw std::runtime_error("Invalid query-driver thread count");
        std::atomic<int> next{0}, errors{0};
        std::vector<std::vector<BasicResult>> results(queries.count);
        std::vector<double> latencies(queries.count);
        std::vector<std::thread> workers;
        auto started = Clock::now();
        for (int t = 0; t < threads; ++t)
            workers.emplace_back([&] {
                for (int q = next++; q < queries.count; q = next++)
                {
                    auto start = Clock::now();
                    if (engine.Search("only", queries.Row(q), results[q]) != ErrorCode::Success)
                        ++errors;
                    latencies[q] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                }
            });
        for (auto &worker : workers)
            worker.join();
        auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        if (errors)
            throw std::runtime_error("Accuracy query failures");
        if (round == 0)
            return;
        std::ofstream out(output + "/phase-" + std::to_string(phase) +
                          (matched ? "-round-" + std::to_string(round) : "") + ".csv");
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(10) << "tenant,query,rank,id,distance\n";
        for (int q = 0; q < queries.count; ++q)
        {
            for (int k = 0; k < int(results[q].size()); ++k)
            {
                int vid = results[q][k].VID;
                if (vid >= int(sourceID.size()) || (vid >= 0 && sourceID[vid] < 0))
                    throw std::runtime_error("Unexpected inserted VID");
                out << "only," << q << "," << k << "," << (vid < 0 ? -1 : sourceID[vid]) << "," << results[q][k].Dist
                    << "\n";
            }
        }
        std::sort(latencies.begin(), latencies.end());
        batches << phase << ",";
        if (matched)
            batches << round << ",";
        batches << queries.count << "," << threads << "," << elapsed << "," << queries.count / elapsed
                << "," << latencies[size_t(.5 * latencies.size())] << "," << latencies[size_t(.95 * latencies.size())]
                << "," << latencies[size_t(.99 * latencies.size())] << "\n";
        batches.flush();
    };
    auto queryPhase = [&](int phase) {
        if (!matched)
            accuracy(phase, 1);
        else
            for (int round = 1; round <= 2; ++round)
            {
                accuracy(phase, 0);
                accuracy(phase, round);
            }
    };
    queryPhase(0);
    for (int phase = 1; phase <= total / batch; ++phase)
    {
        std::atomic<bool> stop{false};
        std::atomic<int> next{0}, errors{0};
        std::vector<std::vector<double>> latency(readers);
        std::vector<std::vector<std::pair<double, double>>> intervals(readers);
        std::vector<std::pair<double, double>> acknowledgements(batch);
        std::vector<uint64_t> queryErrors(readers, 0);
        std::vector<std::thread> searchers, inserters;
        std::vector<int> assigned(batch, -1);
        auto start = Clock::now();
        if (engine.index && forceCompaction)
            static_cast<SPANN::Index<uint8_t> *>(engine.index.get())->ForceCompaction();
        const auto compacted = Clock::now();
        for (int t = 0; t < readers; ++t)
            searchers.emplace_back([&, t] {
                std::mt19937 rng(20261104 + t);
                std::vector<BasicResult> results;
                while (!stop)
                {
                    auto start = Clock::now();
                    auto status = engine.Search("only", queries.Row(rng() % queries.count), results);
                    if (status == ErrorCode::Success)
                    {
                        auto end = Clock::now();
                        latency[t].push_back(std::chrono::duration<double, std::milli>(end - start).count());
                        intervals[t].emplace_back(
                            std::chrono::duration<double, std::milli>(start.time_since_epoch()).count(),
                            std::chrono::duration<double, std::milli>(end.time_since_epoch()).count());
                    }
                    else
                        ++queryErrors[t];
                }
            });
        for (int t = 0; t < writers; ++t)
            inserters.emplace_back([&] {
                for (int offset = next++; offset < batch; offset = next++)
                {
                    SizeType id = -1;
                    auto before = Clock::now();
                    auto vector = vectors.Row(initial + (phase - 1) * batch + offset);
                    ErrorCode status;
                    if (engine.index)
                        status = static_cast<SPANN::Index<uint8_t> *>(engine.index.get())
                                     ->AddIndex(vector.Data(), 1, 128, nullptr, false, false, &id);
#ifdef TENANT_BENCH_CURRENT
                    else
                        status = engine.node->Insert("only", vector, 1, id, VectorValueType::UInt8, 128);
#endif
                    acknowledgements[offset] = {
                        std::chrono::duration<double, std::milli>(before - start).count(),
                        std::chrono::duration<double, std::milli>(Clock::now() - start).count()};
                    assigned[offset] = id;
                    if (status != ErrorCode::Success)
                        ++errors;
                }
            });
        for (auto &t : inserters)
            t.join();
        const auto submitted = Clock::now();
        if (engine.index)
            while (!static_cast<SPANN::Index<uint8_t> *>(engine.index.get())->AllFinished())
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
        auto inserted = Clock::now();
        save();
        auto checkpointed = Clock::now();
        stop = true;
        for (auto &t : searchers)
            t.join();
        if (errors)
            throw std::runtime_error("Insertion failures");
        for (int offset = 0; offset < batch; ++offset)
        {
            auto id = assigned[offset];
            if (id < initial || id >= int(sourceID.size()) || sourceID[id] >= 0)
                throw std::runtime_error("Invalid or duplicated reserved VID");
            auto input = initial + (phase - 1) * batch + offset;
            sourceID[id] = input;
            mapping << input << "," << id << "\n";
            writes << phase << "," << input << "," << id << "," << acknowledgements[offset].first << ","
                   << acknowledgements[offset].second << "\n";
        }
        mapping.flush();
        std::vector<double> all;
        uint64_t failedQueries = 0;
        for (int t = 0; t < readers; ++t)
        {
            all.insert(all.end(), latency[t].begin(), latency[t].end());
            failedQueries += queryErrors[t];
            const auto origin = std::chrono::duration<double, std::milli>(start.time_since_epoch()).count();
            for (const auto &interval : intervals[t])
                reads << phase << "," << t << "," << interval.first - origin << "," << interval.second - origin << "\n";
        }
        reads.flush();
        writes.flush();
        std::sort(all.begin(), all.end());
        auto percentile = [&](double p) {
            return all.empty() ? -1 : all[std::min(all.size() - 1, size_t(p * all.size()))];
        };
        auto insertSeconds = std::chrono::duration<double>(inserted - start).count();
        metrics << phase << "," << initial + phase * batch << "," << insertSeconds << ","
                << std::chrono::duration<double>(checkpointed - inserted).count() << "," << batch / insertSeconds << ","
                << all.size() << "," << failedQueries << "," << percentile(.5) << "," << percentile(.95) << ","
                << percentile(.99);
        if (matched)
            metrics << "," << std::chrono::duration<double>(compacted - start).count() << ","
                    << std::chrono::duration<double>(inserted - submitted).count();
        metrics << "\n";
        metrics.flush();
        if (failedQueries)
            throw std::runtime_error("Concurrent query failures");
        queryPhase(phase);
    }
    close();
    engine.Open(mode, root, 8);
    queryPhase(total / batch + 1);
    close();
}

void Measure(Engine &engine, const Vectors &queries, const std::vector<std::string> &names, const std::string &mix,
             int threads, double warmup, double seconds, std::ostream &out)
{
    std::vector<std::vector<int32_t>> queryTrace;
    if (const char *path = std::getenv("TENANT_PERF_TRACE"))
    {
        std::ifstream input(path, std::ios::binary);
        input.exceptions(std::ios::badbit | std::ios::failbit);
        int32_t count, length;
        input.read(reinterpret_cast<char *>(&count), sizeof(count));
        input.read(reinterpret_cast<char *>(&length), sizeof(length));
        if (count < threads || count > 128 || length <= 0 || length > 1000000 ||
            std::filesystem::file_size(path) != 8 + uint64_t(count) * length * sizeof(int32_t))
            throw std::runtime_error("Invalid query trace");
        queryTrace.resize(count, std::vector<int32_t>(length));
        for (auto &row : queryTrace)
        {
            input.read(reinterpret_cast<char *>(row.data()), row.size() * sizeof(int32_t));
            for (auto query : row)
                if (query < 0 || query >= queries.count)
                    throw std::runtime_error("Query trace ID out of range");
        }
    }
    struct Row
    {
        int tenant, query;
        double ms;
        bool success, inWindow;
    };
    std::array<std::vector<std::vector<Row>>, 2> rows;
    for (auto &phase : rows)
        phase.resize(threads);
    std::mutex mutex;
    std::condition_variable changed;
    int ready = 0, finished = 0, go = -1;
    Clock::time_point stop;
    std::vector<std::thread> workers;
    bool failed = false;
    for (int t = 0; t < threads; ++t)
        workers.emplace_back([&, t] {
            std::mt19937 rng(20261104 + t);
            std::vector<double> weights(names.size(), 1);
            if (mix == "hot" && names.size() > 1)
                weights[0] = (7.0 / 3) * (names.size() - 1);
            std::discrete_distribution<int> tenantID(weights.begin(), weights.end());
            std::uniform_int_distribution<int> queryID(0, queries.count - 1);
            std::vector<BasicResult> results;
            {
                std::lock_guard<std::mutex> lock(mutex);
                ++ready;
            }
            changed.notify_all();
            for (int phase = 0; phase < 2; ++phase)
            {
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] { return go == phase; });
                }
                rng.seed(20261104 + t);
                size_t queryOffset = 0;
                while (Clock::now() < stop)
                {
                    auto tenant = tenantID(rng);
                    const auto queryNumber = queryTrace.empty() ? queryID(rng)
                        : queryTrace[t][queryOffset++ % queryTrace[t].size()];
                    auto query = queries.Row(queryNumber);
                    auto start = Clock::now();
                    auto status = engine.Search(names[tenant], query, results);
                    auto end = Clock::now();
                    rows[phase][t].push_back({tenant, queryNumber,
                                              std::chrono::duration<double, std::milli>(end - start).count(),
                                              status == ErrorCode::Success, end <= stop});
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    ++finished;
                }
                changed.notify_all();
            }
        });
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return ready == threads; });
    }
    for (int phase = 0; phase < 2; ++phase)
    {
        double duration = phase == 0 ? warmup : seconds;
        rusage before{}, after{};
        getrusage(RUSAGE_SELF, &before);
        auto start = Clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(duration));
            go = phase;
        }
        changed.notify_all();
        {
            std::unique_lock<std::mutex> lock(mutex);
            changed.wait(lock, [&] { return finished == (phase + 1) * threads; });
        }
        if (phase == 1)
            for (auto &worker : workers)
                worker.join();
        getrusage(RUSAGE_SELF, &after);
        double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        out << (phase == 0 ? "# warmup\n" : "# measured\n");
        for (int tenant = -1; tenant < int(names.size()); ++tenant)
        {
            std::vector<double> latencies;
            uint64_t completed = 0, errors = 0;
            for (const auto &thread : rows[phase])
                for (const auto &r : thread)
                    if (tenant < 0 || tenant == r.tenant)
                    {
                        if (r.success)
                        {
                            latencies.push_back(r.ms);
                            completed += r.inWindow;
                        }
                        else
                            ++errors;
                    }
            std::sort(latencies.begin(), latencies.end());
            failed = failed || errors != 0;
            auto percentile = [&](double p) {
                return latencies.empty() ? -1 : latencies[std::min(latencies.size() - 1, size_t(p * latencies.size()))];
            };
            out << "query," << (tenant < 0 ? "all" : names[tenant]) << "," << threads << "," << duration << ","
                << completed << "," << errors << "," << completed / duration << "," << percentile(.5) << ","
                << percentile(.95) << "," << percentile(.99) << "," << elapsed << ","
                << (CpuSeconds(after) - CpuSeconds(before)) / elapsed << "," << after.ru_maxrss << "\n";
        }
        engine.Stats(out);
        out.flush();
        if (phase == 1)
            if (const char *path = std::getenv("TENANT_PERF_RAW"))
            {
                if (std::filesystem::exists(path))
                    throw std::runtime_error("Refusing to overwrite raw request timings");
                std::ofstream raw(path);
                raw.exceptions(std::ios::badbit | std::ios::failbit);
                raw << std::setprecision(10) << "thread,tenant,query,ms,success,in_window\n";
                for (int thread = 0; thread < threads; ++thread)
                    for (const auto &row : rows[phase][thread])
                        raw << thread << "," << names[row.tenant] << "," << row.query << "," << row.ms << ","
                            << row.success << "," << row.inWindow << "\n";
            }
        rows[phase].clear();
    }
    if (failed)
        throw std::runtime_error("Query failures; see the result CSV");
}

#ifdef TENANT_BENCH_CURRENT
void QueryIO(int argc, char **argv)
{
    if (argc != 11 || std::string(argv[2]) != "direct")
        throw std::runtime_error("query-io direct ROOT QUERIES OUT SLOTS NAME COUNT WARMUP_SECONDS SEED");
    const int slots = std::stoi(argv[6]), count = std::stoi(argv[8]);
    const double warmup = std::stod(argv[9]);
    if (slots < 1 || count < 1 || count > 1000000 || warmup <= 0)
        throw std::runtime_error("Invalid IO measurement settings");
    const std::string output = argv[5];
    for (const auto &suffix : {"", ".results.csv", ".meta.csv"})
        if (std::filesystem::exists(output + suffix))
            throw std::runtime_error("Refusing to overwrite IO results");
    Vectors queries(argv[4]);
    Engine engine;
    engine.Open("direct", argv[3], slots);
    auto index = std::dynamic_pointer_cast<SPANN::Index<std::uint8_t>>(engine.directIndexes.at(argv[7]));
    if (!index)
        throw std::runtime_error("Expected UInt8 SPANN index");
    std::vector<int> order(queries.count);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(std::stoul(argv[10]));
    std::shuffle(order.begin(), order.end(), rng);
    auto deadline = Clock::now() + std::chrono::duration<double>(warmup);
    size_t cursor = 0;
    std::vector<BasicResult> reference;
    while (Clock::now() < deadline)
        Check(engine.Search(argv[7], queries.Row(order[cursor++ % order.size()]), reference));
    const auto processReadBytes = [] {
        std::ifstream input("/proc/self/io");
        std::string key;
        uint64_t value;
        while (input >> key >> value)
            if (key == "read_bytes:")
                return value;
        throw std::runtime_error("Cannot read process IO counters");
    };
    std::ostringstream rows, results;
    std::vector<std::array<BasicResult, 5>> samples(std::min(count, 200));
    rows << std::setprecision(10)
         << "query,ms,postings,logical_pages,logical_KiB,layer0_postings,layer1_postings,"
            "block_hits,block_reads,block_bytes,blob_hits,blob_reads,blob_bytes,fs_bytes,fs_read_us,"
            "block_read_us,blob_read_us,posting_read_ms,posting_compute_ms,head_ms\n";
    results << std::setprecision(10) << "query,rank,id,distance\n";
    auto *perf = rocksdb::get_perf_context();
    auto *io = rocksdb::get_iostats_context();
    const auto oldLevel = rocksdb::GetPerfLevel();
    rocksdb::SetPerfLevel(rocksdb::PerfLevel::kEnableTime);
    const auto readsBefore = processReadBytes();
    for (int request = 0; request < count; ++request)
    {
        const auto id = order[request % order.size()];
        QueryResult query(queries.Row(id).Data(), 5, false);
        SPANN::SearchStats stats;
        perf->Reset();
        io->Reset();
        const auto start = Clock::now();
        Check(index->SearchIndex(query, &stats));
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        int postings = 0;
        for (auto number : stats.m_layerPostingCount)
            postings += number;
        rows << id << "," << elapsed << "," << postings << "," << stats.m_diskIOCount << ","
             << stats.m_diskAccessCount << "," << stats.m_layerPostingCount[0] << ","
             << stats.m_layerPostingCount[1] << "," << perf->block_cache_hit_count << ","
             << perf->block_read_count << "," << perf->block_read_byte << "," << perf->blob_cache_hit_count << ","
             << perf->blob_read_count << "," << perf->blob_read_byte << "," << io->bytes_read << ","
             << io->read_nanos / 1000.0 << "," << perf->block_read_time / 1000.0 << ","
             << perf->blob_read_time / 1000.0 << "," << stats.m_diskReadLatency << ","
             << stats.m_compLatency << "," << stats.m_totalSearchLatency - stats.m_exLatency << "\n";
        if (request < 200)
            for (int rank = 0; rank < 5; ++rank)
            {
                const auto &result = *query.GetResult(rank);
                samples[request][rank] = result;
                results << id << "," << rank << "," << result.VID << "," << result.Dist << "\n";
            }
    }
    const auto readsAfter = processReadBytes();
    rocksdb::SetPerfLevel(oldLevel);
    // Validate instrumentation against the ordinary call outside the profiled interval.
    for (int request = 0; request < std::min(count, 200); ++request)
    {
        const auto id = order[request % order.size()];
        Check(engine.Search(argv[7], queries.Row(id), reference));
        if (reference.size() != 5)
            throw std::runtime_error("Unexpected result count");
        for (int rank = 0; rank < 5; ++rank)
            if (reference[rank].VID != samples[request][rank].VID ||
                reference[rank].Dist != samples[request][rank].Dist)
                throw std::runtime_error("Profiling changed search results");
    }
    const auto write = [](const std::string &path, const std::string &text) {
        std::ofstream out(path);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << text;
    };
    write(output, rows.str());
    write(output + ".results.csv", results.str());
    write(output + ".meta.csv", "requests,process_read_bytes\n" + std::to_string(count) + "," +
                                   std::to_string(readsAfter - readsBefore) + "\n");
}
#endif

std::pair<uint64_t, uint64_t> ReadProcRssAndThreads()
{
    uint64_t rssKiB = 0, threads = 0;
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line))
    {
        if (line.rfind("VmRSS:", 0) == 0)
        {
            std::istringstream in(line.substr(6));
            in >> rssKiB;
        }
        else if (line.rfind("Threads:", 0) == 0)
        {
            std::istringstream in(line.substr(8));
            in >> threads;
        }
    }
    return {rssKiB, threads};
}

double PercentileSorted(const std::vector<double> &sorted, double p)
{
    if (sorted.empty())
        return -1.0;
    return sorted[std::min(sorted.size() - 1, size_t(p * sorted.size()))];
}

void InsertMany(int argc, char **argv)
{
    // insert-many MODE ROOT MANIFEST QUERIES OUT SLOTS WRITERS READERS BATCH_ROWS OPS_PER_TENANT uniform|hot [checkpoint|crash-recover]
    if (argc != 13 && argc != 14)
        throw std::runtime_error(
            "insert-many legacy|tenant ROOT MANIFEST QUERIES OUT SLOTS WRITERS READERS BATCH_ROWS OPS_PER_TENANT uniform|hot [checkpoint|crash-recover]");
    const std::string mode = argv[2];
    const std::string root = argv[3];
    const std::string manifestPath = argv[4];
    const std::string queryPath = argv[5];
    const std::string outPath = argv[6];
    const int slots = std::stoi(argv[7]);
    const int writers = std::stoi(argv[8]);
    const int readers = std::stoi(argv[9]);
    const int batchRows = std::stoi(argv[10]);
    const int opsPerTenant = std::stoi(argv[11]);
    const std::string mix = argv[12];
    const std::string persistMode = (argc == 14) ? argv[13] : "checkpoint";

    if (mode != "legacy" && mode != "tenant")
        throw std::runtime_error("insert-many mode must be legacy or tenant");
#ifndef TENANT_BENCH_CURRENT
    if (mode != "legacy")
        throw std::runtime_error("This binary only supports legacy mode");
#endif
    if (slots < 1 || writers < 1 || writers > 64 || readers < 0 || readers > 64 || batchRows < 1 ||
        opsPerTenant < 1 || (mix != "uniform" && mix != "hot") ||
        (persistMode != "checkpoint" && persistMode != "crash-recover"))
        throw std::runtime_error("Invalid insert-many parameters");
    if (persistMode == "crash-recover" && mode != "tenant")
        throw std::runtime_error("crash-recover is supported only in tenant mode");
    if (std::filesystem::exists(outPath))
        throw std::runtime_error("Refusing to overwrite result: " + outPath);

    struct ShardSpec
    {
        std::string name;
        std::unique_ptr<Vectors> vectors;
        int initial = 0;
        int plannedOps = 0;
    };
    std::vector<ShardSpec> shards;
    {
        std::ifstream manifest(manifestPath);
        if (!manifest)
            throw std::runtime_error("Cannot open manifest: " + manifestPath);
        std::string name, path;
        int initial = 0;
        while (manifest >> name)
        {
            if (!(manifest >> path >> initial))
                throw std::runtime_error("Malformed manifest: " + manifestPath);
            shards.push_back({name, std::make_unique<Vectors>(path), initial, 0});
        }
    }
    if (shards.empty() || (mode == "legacy" && shards.size() != 1))
        throw std::runtime_error("Invalid tenant count in manifest for mode " + mode);

    const int numTenants = int(shards.size());
    const int totalOps = numTenants * opsPerTenant;
    if (mix == "uniform" || numTenants == 1)
    {
        for (auto &s : shards)
            s.plannedOps = opsPerTenant;
    }
    else
    {
        const int hotTenants = std::max(1, numTenants / 5);
        const int coldTenants = numTenants - hotTenants;
        const int hotOpsTotal = int(std::llround(totalOps * 0.80));
        const int coldOpsTotal = totalOps - hotOpsTotal;
        for (int i = 0; i < hotTenants; ++i)
            shards[i].plannedOps = hotOpsTotal / hotTenants + (i < (hotOpsTotal % hotTenants) ? 1 : 0);
        for (int i = 0; i < coldTenants; ++i)
            shards[hotTenants + i].plannedOps =
                coldOpsTotal / coldTenants + (i < (coldOpsTotal % coldTenants) ? 1 : 0);
    }

    std::vector<int> tasks;
    tasks.reserve(totalOps);
    for (int t = 0; t < numTenants; ++t)
    {
        const int needed = shards[t].initial + shards[t].plannedOps * batchRows;
        if (needed > shards[t].vectors->count)
            throw std::runtime_error("Shard " + shards[t].name + " has " + std::to_string(shards[t].vectors->count) +
                                     " rows, needs " + std::to_string(needed));
        tasks.insert(tasks.end(), shards[t].plannedOps, t);
    }
    {
        std::mt19937 taskRng(20261211);
        std::shuffle(tasks.begin(), tasks.end(), taskRng);
    }

    Vectors queries(queryPath);

    auto runWorkload = [&](bool crashChild, const std::string &writePath) {
        if (crashChild)
            setenv("TENANT_PERF_AUTO_CHECKPOINT", "0", 1);

        auto tOpen0 = Clock::now();
        Engine engine;
        engine.Open(mode, root, slots);
        double openMs = std::chrono::duration<double, std::milli>(Clock::now() - tOpen0).count();
        auto [rssOpenKiB, threadsOpen] = ReadProcRssAndThreads();

        std::vector<std::atomic<int>> nextBatch(numTenants);
        for (int i = 0; i < numTenants; ++i)
            nextBatch[i].store(0, std::memory_order_relaxed);

        struct InsertSample
        {
            int tenant;
            double ms;
            ErrorCode status;
            SizeType firstID;
        };
        std::vector<std::vector<InsertSample>> writerSamples(writers);
        std::vector<std::vector<double>> insertPhaseReadLat(readers), ckptPhaseReadLat(readers);
        std::vector<uint64_t> insertPhaseReadErr(readers, 0), ckptPhaseReadErr(readers, 0);

        std::atomic<int> phaseFlag{0}; // 0 = insert phase, 1 = checkpoint phase, 2 = stop
        std::atomic<size_t> taskCursor{0};

        std::vector<double> readerWeights(numTenants, 1.0);
        if (mix == "hot" && numTenants > 1)
        {
            const int hotTenants = std::max(1, numTenants / 5);
            const int coldTenants = numTenants - hotTenants;
            const double hotWeight = (4.0 * coldTenants) / hotTenants;
            for (int i = 0; i < hotTenants; ++i)
                readerWeights[i] = hotWeight;
        }

        rusage ruBefore{}, ruAfter{};
        getrusage(RUSAGE_SELF, &ruBefore);
        auto tInsert0 = Clock::now();

        std::vector<std::thread> readerThreads, writerThreads;
        for (int r = 0; r < readers; ++r)
        {
            readerThreads.emplace_back([&, r] {
                std::mt19937 rng(20261211 + 100 + r);
                std::discrete_distribution<int> pickTenant(readerWeights.begin(), readerWeights.end());
                std::uniform_int_distribution<int> pickQuery(0, queries.count - 1);
                std::vector<BasicResult> results;
                while (true)
                {
                    int ph = phaseFlag.load(std::memory_order_relaxed);
                    if (ph >= 2)
                        break;
                    const int t = pickTenant(rng);
                    const int q = pickQuery(rng);
                    auto s0 = Clock::now();
                    auto ec = engine.Search(shards[t].name, queries.Row(q), results);
                    double ms = std::chrono::duration<double, std::milli>(Clock::now() - s0).count();
                    if (ph == 0)
                    {
                        if (ec == ErrorCode::Success)
                            insertPhaseReadLat[r].push_back(ms);
                        else
                            ++insertPhaseReadErr[r];
                    }
                    else
                    {
                        if (ec == ErrorCode::Success)
                            ckptPhaseReadLat[r].push_back(ms);
                        else
                            ++ckptPhaseReadErr[r];
                    }
                }
            });
        }

        for (int w = 0; w < writers; ++w)
        {
            writerThreads.emplace_back([&, w] {
                writerSamples[w].reserve(totalOps / writers + 8);
                std::vector<SizeType> legacyVids(static_cast<size_t>(batchRows), -1);
                for (size_t idx = taskCursor.fetch_add(1, std::memory_order_relaxed); idx < tasks.size();
                     idx = taskCursor.fetch_add(1, std::memory_order_relaxed))
                {
                    const int t = tasks[idx];
                    const int b = nextBatch[t].fetch_add(1, std::memory_order_relaxed);
                    auto data = shards[t].vectors->Row(shards[t].initial + b * batchRows, batchRows);
                    SizeType firstID = -1;
                    auto op0 = Clock::now();
                    ErrorCode ec = ErrorCode::Fail;
                    if (engine.index)
                    {
                        ec = static_cast<SPANN::Index<uint8_t> *>(engine.index.get())
                                 ->AddIndex(data.Data(), batchRows, 128, nullptr, false, false, legacyVids.data());
                        if (ec == ErrorCode::Success)
                        {
                            firstID = legacyVids[0];
                            for (int k = 1; k < batchRows; ++k)
                            {
                                if (legacyVids[static_cast<size_t>(k)] != firstID + k)
                                {
                                    firstID = -2;
                                    break;
                                }
                            }
                        }
                    }
#ifdef TENANT_BENCH_CURRENT
                    else
                    {
                        ec = engine.node->Insert(shards[t].name, data, batchRows, firstID, VectorValueType::UInt8, 128);
                    }
#endif
                    double ms = std::chrono::duration<double, std::milli>(Clock::now() - op0).count();
                    writerSamples[w].push_back({t, ms, ec, firstID});
                }
            });
        }

        for (auto &wt : writerThreads)
            wt.join();

        auto tSubmitted = Clock::now();
        if (engine.index)
        {
            while (!static_cast<SPANN::Index<uint8_t> *>(engine.index.get())->AllFinished())
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        auto tDrained = Clock::now();
        double insertWallSec = std::chrono::duration<double>(tDrained - tInsert0).count();
        double drainMs = std::chrono::duration<double, std::milli>(tDrained - tSubmitted).count();
        getrusage(RUSAGE_SELF, &ruAfter);
        auto [rssPostInsertKiB, threadsPostInsert] = ReadProcRssAndThreads();

        std::vector<double> allInsertLat;
        std::vector<std::vector<double>> tenantInsertLat(numTenants);
        std::vector<std::vector<SizeType>> tenantFirstIDs(numTenants);
        std::vector<uint64_t> tenantErrors(numTenants, 0), tenantTimeouts(numTenants, 0);
        uint64_t totalInsertErrors = 0, totalCapacityTimeouts = 0, completedOps = 0;

        for (const auto &vec : writerSamples)
        {
            for (const auto &s : vec)
            {
                if (s.status == ErrorCode::Success)
                {
                    ++completedOps;
                    allInsertLat.push_back(s.ms);
                    tenantInsertLat[s.tenant].push_back(s.ms);
                    tenantFirstIDs[s.tenant].push_back(s.firstID);
                }
                else
                {
                    ++totalInsertErrors;
                    ++tenantErrors[s.tenant];
                    if (s.status == ErrorCode::CapacityTimeout)
                    {
                        ++totalCapacityTimeouts;
                        ++tenantTimeouts[s.tenant];
                    }
                }
            }
        }
        std::sort(allInsertLat.begin(), allInsertLat.end());

        bool vidVerified = true;
        for (int t = 0; t < numTenants; ++t)
        {
            auto &ids = tenantFirstIDs[t];
            std::sort(ids.begin(), ids.end());
            SizeType expected = shards[t].initial;
            for (SizeType id : ids)
            {
                if (id != expected)
                {
                    vidVerified = false;
                    break;
                }
                expected += batchRows;
            }
            if (tenantErrors[t] == 0 && int(ids.size()) != shards[t].plannedOps)
                vidVerified = false;
        }

        std::vector<double> allInsertReadLat;
        uint64_t totalInsertReadErr = 0;
        for (int r = 0; r < readers; ++r)
        {
            allInsertReadLat.insert(allInsertReadLat.end(), insertPhaseReadLat[r].begin(), insertPhaseReadLat[r].end());
            totalInsertReadErr += insertPhaseReadErr[r];
        }
        std::sort(allInsertReadLat.begin(), allInsertReadLat.end());

        if (crashChild)
        {
            phaseFlag.store(2, std::memory_order_relaxed);
            for (auto &rt : readerThreads)
                rt.join();
            std::ofstream pre(writePath);
            pre.exceptions(std::ios::badbit | std::ios::failbit);
            pre << std::setprecision(10);
            pre << openMs << " " << insertWallSec << " " << drainMs << " " << completedOps << " "
                << (completedOps * uint64_t(batchRows)) << " " << totalInsertErrors << " " << totalCapacityTimeouts
                << " " << (vidVerified ? 1 : 0) << " " << PercentileSorted(allInsertLat, 0.50) << " "
                << PercentileSorted(allInsertLat, 0.95) << " " << PercentileSorted(allInsertLat, 0.99) << " "
                << allInsertReadLat.size() << " " << totalInsertReadErr << " "
                << (insertWallSec > 0 ? allInsertReadLat.size() / insertWallSec : 0.0) << " "
                << PercentileSorted(allInsertReadLat, 0.50) << " " << PercentileSorted(allInsertReadLat, 0.95) << " "
                << PercentileSorted(allInsertReadLat, 0.99) << " " << rssOpenKiB << " " << threadsOpen << " "
                << rssPostInsertKiB << " " << threadsPostInsert << " " << ruAfter.ru_maxrss << "\n";
            for (int t = 0; t < numTenants; ++t)
            {
                std::sort(tenantInsertLat[t].begin(), tenantInsertLat[t].end());
                pre << shards[t].name << " " << shards[t].initial << " "
                    << (tenantFirstIDs[t].size() * uint64_t(batchRows)) << " " << tenantErrors[t] << " "
                    << tenantTimeouts[t] << " " << PercentileSorted(tenantInsertLat[t], 0.50) << " "
                    << PercentileSorted(tenantInsertLat[t], 0.95) << " " << PercentileSorted(tenantInsertLat[t], 0.99)
                    << "\n";
            }
            pre.flush();
#ifndef _WIN32
            _exit(0);
#endif
        }

        phaseFlag.store(1, std::memory_order_relaxed);
        auto tCkpt0 = Clock::now();
        if (engine.index)
            Check(engine.index->SaveIndex(root));
#ifdef TENANT_BENCH_CURRENT
        else
            Check(engine.node->Checkpoint());
#endif
        double ckptMs = std::chrono::duration<double, std::milli>(Clock::now() - tCkpt0).count();
        phaseFlag.store(2, std::memory_order_relaxed);
        for (auto &rt : readerThreads)
            rt.join();
        auto [rssPostCkptKiB, threadsPostCkpt] = ReadProcRssAndThreads();

        std::vector<double> allCkptReadLat;
        uint64_t totalCkptReadErr = 0;
        for (int r = 0; r < readers; ++r)
        {
            allCkptReadLat.insert(allCkptReadLat.end(), ckptPhaseReadLat[r].begin(), ckptPhaseReadLat[r].end());
            totalCkptReadErr += ckptPhaseReadErr[r];
        }
        std::sort(allCkptReadLat.begin(), allCkptReadLat.end());

        uint64_t autoCheckpoints = 0, capWaits = 0, capTimeoutsNode = 0, recLogBytes = 0;
        std::ostringstream statsBuf;
#ifdef TENANT_BENCH_CURRENT
        if (engine.node)
        {
            SPANN::TenantIndexManager::NodeStats ns;
            std::vector<SPANN::TenantIndexManager::TenantStats> ts;
            engine.node->GetStats(ns, ts);
            autoCheckpoints = ns.autoCheckpoints;
            capWaits = ns.capacityWaits;
            capTimeoutsNode = ns.capacityTimeouts;
            recLogBytes = ns.recoveryLogBytes;
        }
#endif
        engine.Stats(statsBuf);

        auto tClose0 = Clock::now();
        engine.index.reset();
#ifdef TENANT_BENCH_CURRENT
        if (engine.node)
        {
            Check(engine.node->Close());
            engine.node.reset();
        }
#endif
        double closeMs = std::chrono::duration<double, std::milli>(Clock::now() - tClose0).count();

        auto tReopen0 = Clock::now();
        Engine reopened;
        reopened.Open(mode, root, slots);
        double reopenMs = std::chrono::duration<double, std::milli>(Clock::now() - tReopen0).count();
        auto [rssPostReopenKiB, threadsPostReopen] = ReadProcRssAndThreads();

        uint64_t postReopenVerifyErrors = 0;
        for (int t = 0; t < numTenants; ++t)
        {
            std::vector<BasicResult> res;
            if (reopened.Search(shards[t].name, queries.Row(0), res) != ErrorCode::Success || res.empty())
                ++postReopenVerifyErrors;
        }
        reopened.index.reset();
#ifdef TENANT_BENCH_CURRENT
        if (reopened.node)
        {
            Check(reopened.node->Close());
            reopened.node.reset();
        }
#endif
        rusage ruEnd{};
        getrusage(RUSAGE_SELF, &ruEnd);

        const uint64_t insertedVectors = completedOps * uint64_t(batchRows);
        std::ofstream out(writePath);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(10);
        out << "insert_summary," << mode << "," << persistMode << "," << mix << "," << numTenants << "," << slots
            << "," << writers << "," << readers << "," << batchRows << "," << opsPerTenant << "," << completedOps
            << "," << insertedVectors << "," << totalInsertErrors << "," << totalCapacityTimeouts << ","
            << (vidVerified ? 1 : 0) << "," << postReopenVerifyErrors << "," << openMs << "," << insertWallSec << ","
            << drainMs << "," << (insertWallSec > 0 ? insertedVectors / insertWallSec : 0.0) << ","
            << (insertWallSec > 0 ? completedOps / insertWallSec : 0.0) << ","
            << PercentileSorted(allInsertLat, 0.50) << "," << PercentileSorted(allInsertLat, 0.95) << ","
            << PercentileSorted(allInsertLat, 0.99) << "," << ckptMs << "," << closeMs << "," << reopenMs << ","
            << allInsertReadLat.size() << "," << totalInsertReadErr << ","
            << (insertWallSec > 0 ? allInsertReadLat.size() / insertWallSec : 0.0) << ","
            << PercentileSorted(allInsertReadLat, 0.50) << "," << PercentileSorted(allInsertReadLat, 0.95) << ","
            << PercentileSorted(allInsertReadLat, 0.99) << "," << allCkptReadLat.size() << "," << totalCkptReadErr
            << "," << PercentileSorted(allCkptReadLat, 0.95) << "," << PercentileSorted(allCkptReadLat, 0.99) << ","
            << rssOpenKiB << "," << threadsOpen << "," << rssPostInsertKiB << "," << threadsPostInsert << ","
            << rssPostCkptKiB << "," << threadsPostCkpt << "," << rssPostReopenKiB << "," << threadsPostReopen << ","
            << ruEnd.ru_maxrss << "," << autoCheckpoints << "," << capWaits << "," << capTimeoutsNode << ","
            << recLogBytes << "\n";
        for (int t = 0; t < numTenants; ++t)
        {
            std::sort(tenantInsertLat[t].begin(), tenantInsertLat[t].end());
            out << "tenant_insert," << shards[t].name << "," << shards[t].initial << ","
                << (tenantFirstIDs[t].size() * uint64_t(batchRows)) << "," << tenantErrors[t] << ","
                << tenantTimeouts[t] << "," << PercentileSorted(tenantInsertLat[t], 0.50) << ","
                << PercentileSorted(tenantInsertLat[t], 0.95) << "," << PercentileSorted(tenantInsertLat[t], 0.99)
                << "\n";
        }
        out << statsBuf.str();
        out.flush();
    };

    if (persistMode == "checkpoint")
    {
        runWorkload(false, outPath);
        return;
    }

#ifdef _WIN32
    throw std::runtime_error("crash-recover requires POSIX fork");
#else
    const std::string prePath = outPath + ".precrash.tmp";
    std::filesystem::remove(prePath);
    pid_t pid = fork();
    if (pid < 0)
        throw std::runtime_error("fork() failed");
    if (pid == 0)
    {
        runWorkload(true, prePath);
        _exit(1);
    }
    int wstatus = 0;
    if (waitpid(pid, &wstatus, 0) != pid || !WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0)
        throw std::runtime_error("Crash-simulation child failed unexpectedly");

    // Parent now opens the uncheckpointed node directly, measuring full WAL replay recovery time!
    auto tRec0 = Clock::now();
    Engine recovered;
    recovered.Open("tenant", root, slots);
    double reopenMs = std::chrono::duration<double, std::milli>(Clock::now() - tRec0).count();
    auto [rssPostReopenKiB, threadsPostReopen] = ReadProcRssAndThreads();

    uint64_t postReopenVerifyErrors = 0;
    for (int t = 0; t < numTenants; ++t)
    {
        std::vector<BasicResult> res;
        if (recovered.Search(shards[t].name, queries.Row(0), res) != ErrorCode::Success || res.empty())
            ++postReopenVerifyErrors;
    }

    std::ostringstream statsBuf;
    uint64_t autoCheckpoints = 0, capWaits = 0, capTimeoutsNode = 0, recLogBytes = 0;
#ifdef TENANT_BENCH_CURRENT
    if (recovered.node)
    {
        SPANN::TenantIndexManager::NodeStats ns;
        std::vector<SPANN::TenantIndexManager::TenantStats> ts;
        recovered.node->GetStats(ns, ts);
        if (ns.failed)
            ++postReopenVerifyErrors;
        autoCheckpoints = ns.autoCheckpoints;
        capWaits = ns.capacityWaits;
        capTimeoutsNode = ns.capacityTimeouts;
        recLogBytes = ns.recoveryLogBytes;
    }
#endif
    recovered.Stats(statsBuf);

    auto tCkpt0 = Clock::now();
#ifdef TENANT_BENCH_CURRENT
    Check(recovered.node->Checkpoint());
#endif
    double ckptMs = std::chrono::duration<double, std::milli>(Clock::now() - tCkpt0).count();
    auto [rssPostCkptKiB, threadsPostCkpt] = ReadProcRssAndThreads();

    auto tClose0 = Clock::now();
#ifdef TENANT_BENCH_CURRENT
    Check(recovered.node->Close());
    recovered.node.reset();
#endif
    double closeMs = std::chrono::duration<double, std::milli>(Clock::now() - tClose0).count();

    std::ifstream pre(prePath);
    if (!pre)
        throw std::runtime_error("Missing pre-crash stats file");
    double openMs = 0, insertWallSec = 0, drainMs = 0, insP50 = 0, insP95 = 0, insP99 = 0;
    double readQps = 0, readP50 = 0, readP95 = 0, readP99 = 0;
    uint64_t completedOps = 0, insertedVectors = 0, totalInsertErrors = 0, totalCapacityTimeouts = 0;
    int vidVerified = 0;
    uint64_t readCount = 0, readErr = 0, rssOpenKiB = 0, threadsOpen = 0, rssPostInsertKiB = 0, threadsPostInsert = 0;
    long childPeakRss = 0;
    pre >> openMs >> insertWallSec >> drainMs >> completedOps >> insertedVectors >> totalInsertErrors >>
        totalCapacityTimeouts >> vidVerified >> insP50 >> insP95 >> insP99 >> readCount >> readErr >> readQps >>
        readP50 >> readP95 >> readP99 >> rssOpenKiB >> threadsOpen >> rssPostInsertKiB >> threadsPostInsert >>
        childPeakRss;

    rusage ruParent{};
    getrusage(RUSAGE_SELF, &ruParent);
    long peakRssKiB = std::max<long>(childPeakRss, ruParent.ru_maxrss);

    std::ofstream out(outPath);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(10);
    out << "insert_summary," << mode << "," << persistMode << "," << mix << "," << numTenants << "," << slots << ","
        << writers << "," << readers << "," << batchRows << "," << opsPerTenant << "," << completedOps << ","
        << insertedVectors << "," << totalInsertErrors << "," << totalCapacityTimeouts << "," << vidVerified << ","
        << postReopenVerifyErrors << "," << openMs << "," << insertWallSec << "," << drainMs << ","
        << (insertWallSec > 0 ? insertedVectors / insertWallSec : 0.0) << ","
        << (insertWallSec > 0 ? completedOps / insertWallSec : 0.0) << "," << insP50 << "," << insP95 << "," << insP99
        << "," << ckptMs << "," << closeMs << "," << reopenMs << "," << readCount << "," << readErr << "," << readQps
        << "," << readP50 << "," << readP95 << "," << readP99 << ",0,0,-1,-1," << rssOpenKiB << "," << threadsOpen
        << "," << rssPostInsertKiB << "," << threadsPostInsert << "," << rssPostCkptKiB << "," << threadsPostCkpt << ","
        << rssPostReopenKiB << "," << threadsPostReopen << "," << peakRssKiB << "," << autoCheckpoints << ","
        << capWaits << "," << capTimeoutsNode << "," << recLogBytes << "\n";
    for (int t = 0; t < numTenants; ++t)
    {
        std::string tname;
        int initRows = 0;
        uint64_t insRows = 0, tErr = 0, tTo = 0;
        double tp50 = 0, tp95 = 0, tp99 = 0;
        pre >> tname >> initRows >> insRows >> tErr >> tTo >> tp50 >> tp95 >> tp99;
        out << "tenant_insert," << tname << "," << initRows << "," << insRows << "," << tErr << "," << tTo << ","
            << tp50 << "," << tp95 << "," << tp99 << "\n";
    }
    out << statsBuf.str();
    out.flush();
    std::filesystem::remove(prePath);
#endif
}
} // namespace

int main(int argc, char **argv)
{
    try
    {
        if (argc < 2)
            throw std::runtime_error("build legacy|tenant ROOT VECTORS COUNT NAME; "
                                     "accuracy MODE ROOT QUERIES OUT SLOTS NAME...; "
                                     "query MODE ROOT QUERIES OUT SLOTS THREADS SECONDS WARMUP uniform|hot NAME...");
        const std::string command = argv[1];
#ifdef TENANT_BENCH_CURRENT
        if (command == "query-io")
        {
            QueryIO(argc, argv);
            return 0;
        }
        if (command == "clone-private" && argc == 5)
        {
            ClonePrivate(argv[2], argv[3], argv[4]);
            return 0;
        }
        if (command == "build-many" && argc == 4)
        {
            BuildMany(argv[2], argv[3]);
            return 0;
        }
#endif
        if (command == "updates")
        {
            Updates(argc, argv);
            return 0;
        }
        if (command == "insert-many")
        {
            InsertMany(argc, argv);
            return 0;
        }
        if (command == "build" && argc == 7)
        {
            Vectors vectors(argv[4]);
            int count = std::stoi(argv[5]);
            vectors.Row(0, count);
            auto start = Clock::now();
            if (std::string(argv[2]) == "legacy")
                BuildLegacy(argv[3], vectors, count);
#ifdef TENANT_BENCH_CURRENT
            else if (std::string(argv[2]) == "tenant")
            {
                Engine engine;
                engine.Open("tenant", argv[3], 8);
                Check(engine.node->Create(argv[6], VectorValueType::UInt8, 128, DistCalcMethod::L2,
                                          vectors.Row(0, count), count, IndexAlgoType::Undefined, 0,
                                          BenchmarkProfile()));
                Check(engine.node->Close());
            }
#endif
            else
                throw std::runtime_error("Unsupported builder");
            std::cout << "build_seconds," << std::chrono::duration<double>(Clock::now() - start).count() << "\n";
            return 0;
        }
        if ((command != "accuracy" && command != "query") || argc < (command == "accuracy" ? 8 : 12))
            throw std::runtime_error("Invalid arguments");
        if (std::string(argv[2]) == "legacy" && argc != (command == "accuracy" ? 8 : 12))
            throw std::runtime_error("Legacy mode has one index and requires exactly one name");
        int slots = std::stoi(argv[6]);
        if (slots < 1)
            throw std::runtime_error("Slots must be positive");
        Vectors queries(argv[4]);
        Engine engine;
        engine.Open(argv[2], argv[3], slots);
        if (std::filesystem::exists(argv[5]))
            throw std::runtime_error("Refusing to overwrite result");
        std::ofstream out(argv[5]);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(10);
        if (command == "accuracy")
        {
            out << "tenant,query,rank,id,distance\n";
            for (int name = 7; name < argc; ++name)
                for (int q = 0; q < queries.count; ++q)
                {
                    std::vector<BasicResult> results;
                    Check(engine.Search(argv[name], queries.Row(q), results));
                    for (int k = 0; k < int(results.size()); ++k)
                        out << argv[name] << "," << q << "," << k << "," << results[k].VID << "," << results[k].Dist
                            << "\n";
                }
        }
        else
        {
            int threads = std::stoi(argv[7]);
            double seconds = std::stod(argv[8]), warmup = std::stod(argv[9]);
            std::string mix = argv[10];
            if (threads < 1 || threads > 128 || seconds <= 0 || warmup <= 0 || (mix != "uniform" && mix != "hot"))
                throw std::runtime_error("Invalid measurement settings");
            std::vector<std::string> names(argv + 11, argv + argc);
            out << "# query,name,threads,seconds,completed_in_window,errors,qps,p50_ms,p95_ms,p99_ms,"
                   "elapsed_with_drain_s,cpu_cores,process_peak_rss_kib\n"
                   "# cache,name,hits,misses,loads,evictions,snapshot_bytes,last_load_ms,last_eviction_ms\n";
            if (size_t(slots) >= names.size())
            {
                auto start = Clock::now();
                std::vector<BasicResult> results;
                for (const auto &name : names)
                    Check(engine.Search(name, queries.Row(0), results));
                out << "# prefill_seconds," << std::chrono::duration<double>(Clock::now() - start).count() << "\n";
            }
            Measure(engine, queries, names, mix, threads, warmup, seconds, out);
        }
#ifdef TENANT_BENCH_CURRENT
        if (engine.node)
            Check(engine.node->Close());
#endif
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Benchmark failed: " << error.what() << "\n";
        return 1;
    }
}
