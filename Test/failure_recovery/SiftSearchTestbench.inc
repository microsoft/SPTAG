// Included in the FailureRecoveryCases anonymous namespace.
constexpr int kSiftBaseCount = 1000000, kSiftDimension = 128, kSiftQueryCount = 10000;
constexpr int kSiftFaultQueries = 30, kSiftK = 10;
const std::pair<std::string, std::string> kSiftDispatcher{"dispatcher", "19001"};
const std::vector<std::pair<std::string, std::string>> kSiftWorkers{
    {"worker0", "19000"}, {"worker1", "19000"}, {"worker2", "19000"}};

fs::path SiftIndexRoot() {
    const char* root = std::getenv("SIFT_INDEX_ROOT");
    Require(root && fs::path(root).is_absolute(), "SIFT_INDEX_ROOT must be an absolute shared mount");
    return root;
}

void SiftWait(const std::function<bool()>& ready, const char* what) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(40);
    while (!ready()) {
        Require(std::chrono::steady_clock::now() < deadline, std::string("timeout: ") + what);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

std::shared_ptr<VectorSet> SiftRead(const char* name, int count) {
    const auto path = fs::path("/data") / name;
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::int32_t shape[2];
    in.read(reinterpret_cast<char*>(shape), sizeof(shape));
    Require(shape[0] == count && shape[1] == kSiftDimension, "wrong SIFT shape: " + path.string());
    const size_t size = size_t(count) * kSiftDimension * sizeof(float);
    Require(fs::file_size(path) == size + sizeof(shape), "wrong SIFT file length: " + path.string());
    auto bytes = ByteArray::Alloc(size);
    in.read(reinterpret_cast<char*>(bytes.Data()), size);
    return std::make_shared<BasicVectorSet>(bytes, VectorValueType::Float, kSiftDimension, count);
}

constexpr int kSiftInsertBaseCount = 900000, kSiftInsertCount = 100000;

void SiftBuild(const std::string& pd, const std::string& prefix, int count = kSiftBaseCount) {
    const auto root = SiftIndexRoot(), path = root / "index";
    Require(!fs::exists(root / "build.json") && !fs::exists(path),
            "sift-build requires a fresh index directory and TiKV prefix");
    fs::create_directories(path);
    fs::create_directories(root / "scratch");
    auto base = SiftRead("base.fbin", count);
    auto owner = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
    Require(bool(owner), "CreateInstance SPANN/Float");
    auto set = [&](const char* section, const char* key, const std::string& value) {
        Check(owner->SetParameter(key, value.c_str(), section), key);
    };
    set("Base", "IndexDirectory", path.string());
    set("Base", "IndexAlgoType", "BKT");
    set("Base", "ValueType", "Float");
    set("Base", "Dim", std::to_string(kSiftDimension));
    set("Base", "DistCalcMethod", "L2");
    set("SelectHead", "isExecute", "true");
    set("SelectHead", "SelectHeadType", "BKT");
    set("SelectHead", "Ratio", "0.02");
    set("SelectHead", "NumberOfThreads", "16");
    set("BuildHead", "isExecute", "true");
    set("BuildHead", "NumberOfThreads", "16");
    set("BuildSSDIndex", "isExecute", "true");
    set("BuildSSDIndex", "BuildSsdIndex", "true");
    set("BuildSSDIndex", "Storage", "TIKVIO");
    set("BuildSSDIndex", "TiKVPDAddresses", pd);
    set("BuildSSDIndex", "TiKVKeyPrefix", prefix);
    set("BuildSSDIndex", "TmpDir", (root / "scratch").string());
    set("BuildSSDIndex", "NumberOfThreads", "16");
    set("BuildSSDIndex", "Update", "true");
    set("BuildSSDIndex", "AppendThreadNum", "2");
    set("BuildSSDIndex", "ReplicaCount", "2");
    set("BuildSSDIndex", "InternalResultNum", "32");
    set("BuildSSDIndex", "SearchInternalResultNum", "32");
    set("BuildSSDIndex", "PostingPageLimit", "64");
    set("BuildSSDIndex", "LatencyLimit", "1000");
    set("BuildSSDIndex", "AsyncMergeInSearch", "false");
    set("BuildSSDIndex", "UseMultiChunkPosting", "false");
    set("BuildSSDIndex", "EnableWAL", "false");
    Check(owner->BuildIndex(base, nullptr, false, false, true), "build full SIFT1M SPANN/TiKV");
    Check(owner->SaveIndex(path.string()), "save SIFT SPANN index");
    Require(owner->GetNumSamples() == count, "built SIFT index has wrong cardinality");
    Json manifest{{"pd", pd}, {"prefix", prefix}, {"index_path", path.string()},
        {"base_count", owner->GetNumSamples()}, {"dimension", owner->GetFeatureDim()},
        {"storage", "TIKVIO"}, {"query_count", kSiftQueryCount}, {"k", kSiftK}};
    if (count == kSiftInsertBaseCount) manifest["insert_count"] = kSiftInsertCount;
    Save(root / "build.json", manifest);
}

std::uint64_t SiftFNV(const void* data, size_t size) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    return hash;
}

Json SiftObserve(Fixture& fixture) {
    auto heads = fixture.Heads();
    Require(heads.size() >= 16, "SIFT index has too few posting heads");
    Json samples = Json::array();
    for (size_t i = 0; i < 16; ++i) {
        auto head = heads[i * (heads.size() - 1) / 15];
        std::string posting;
        Check(fixture.db->Get(fixture.extra->DBKey(head), &posting, MaxTimeout, nullptr),
              "read sampled SIFT posting");
        samples.push_back({{"head", head}, {"byte_count", posting.size()},
                           {"fnv64", SiftFNV(posting.data(), posting.size())}});
    }
    return {{"dimension", fixture.index->GetFeatureDim()}, {"sample_count", fixture.index->GetNumSamples()},
            {"head_count", heads.size()}, {"head_ids_fnv64", SiftFNV(heads.data(), heads.size()*sizeof(heads[0]))},
            {"posting_samples", std::move(samples)}};
}

// Independent process and channel pool: neither warms the workers' clients nor
// runs a Search. This fixture uses single-chunk postings and layer-zero DBKeys.
void SiftStoreProbe(const std::string& pd, const std::string& prefix, const fs::path& output) {
    const auto phase = output / "first";
    const auto build = Read(SiftIndexRoot() / "build.json");
    Require(build.at("pd") == pd && build.at("prefix") == prefix, "wrong probe namespace");
    const auto sample = Read(phase / "worker-0/before.json").at("posting_samples").at(0);
    auto key = sample.at("head").get<SizeType>();
    TiKVIO client(pd, prefix, false, 0);
    std::string value;
    int calls = 0;
    SiftWait([&] {
        ++calls;
        value.clear();
        return client.Get(key, &value, std::chrono::seconds(1), nullptr) == ErrorCode::Success;
    }, "read fixture posting from restored TiKV");
    Json observed{{"head", key}, {"byte_count", value.size()}, {"fnv64", SiftFNV(value.data(), value.size())}};
    Require(!value.empty() && observed == sample, "restored posting differs from pre-fault fixture");
    Save(phase / "probe.json", {{"pd", pd}, {"prefix", prefix}, {"sample", observed}, {"calls", calls}});
}

void SiftWorker(const std::string& pd, const std::string& prefix, const fs::path& output,
                const std::string& scenario, int wi, bool reopen) {
    const auto phase = output / (reopen ? "reopen" : "first");
    const auto role = phase / ("worker-" + std::to_string(wi));
    fs::create_directories(role);
    const auto root = SiftIndexRoot(), path = root / "index";
    auto manifest = Read(root / "build.json");
    Require(manifest.at("pd") == pd && manifest.at("prefix") == prefix &&
            manifest.at("index_path") == path.string(), "SIFT build namespace/path mismatch");
    std::shared_ptr<VectorIndex> owner;
    Check(VectorIndex::LoadIndex(path.string(), owner), "load saved SIFT head index and TiKV postings");
    Require(owner->GetFeatureDim() == kSiftDimension && owner->GetNumSamples() == kSiftBaseCount,
            "loaded SIFT index has wrong shape");
    WorkerNode worker;
    Fixture fixture(owner, root); // bind observer and pass-through FaultStorage; never build a fixture
    Require(worker.Initialize(fixture.db, wi, kSiftDispatcher, kSiftWorkers, {"tikv:20160"}),
            "SIFT worker initialization");
    fixture.index->SetWorker(&worker);
    auto queries = SiftRead("query.fbin", kSiftQueryCount);
    const bool control = scenario == "control";
    const std::string point = control ? "" : SearchFaultPoint(scenario);
    const bool target = wi == 0 && !reopen && !control;
    const bool drop = scenario == "search_s3_dispatch_result_lost";
    const bool crash = scenario == "search_s2_node_crash";
    const bool pause = crash || scenario == "search_s2_resource_rejection" ||
                       scenario == "search_s1_store_disconnect" || scenario == "search_s1_store_deadline";
    RuleHandle rule;
    std::promise<void> armed;
    auto ready = armed.get_future();
    worker.SetDispatchCallback([&](const DispatchCommand& cmd) {
        Require(cmd.m_type == DispatchCommand::Type::Search, "unexpected SIFT dispatch command");
        const auto round = std::to_string(cmd.m_round);
        const int n = control ? kSiftQueryCount : kSiftFaultQueries;
        const int begin = wi * n / 3;
        Json q{{"id", cmd.m_dispatchId}, {"round", cmd.m_round}, {"worker", wi},
               {"qid_begin", begin}, {"qid_end", (wi + 1) * n / 3}};
        Save(role / ("entered-" + round + ".json"), q);
        Hit("search.executor.command", cmd.m_dispatchId);
        q["rows"] = Json::array();
        auto search = [&]() {
            return SPFreshTest::ExecuteWorkerSearch<float>(cmd, wi, 3, n, kSiftK, control ? 4 : 1,
                fixture.index, queries, &worker, [&](const std::vector<QueryResult>& rows, int count) {
                for (int i = 0; i < count; ++i) {
                    Json ids = Json::array(), distances = Json::array();
                    for (int j = 0; j < rows[i].GetResultNum(); ++j) {
                        const auto* r = rows[i].GetResult(j);
                        ids.push_back(r->VID);
                        distances.push_back(r->Dist);
                    }
                    q["rows"].push_back({{"qid", begin+i}, {"ids", std::move(ids)},
                                         {"distances", std::move(distances)}});
                }
            });
        };
        DispatchResult reply;
        if (target && cmd.m_round == 1 && !drop) {
            ready.get();
            reply = rule.Track(search);
        } else {
            reply = search();
        }
        q["status"] = static_cast<int>(reply.m_status);
        q["error_code"] = reply.m_errorCode;
        Save(role / ("query-" + round + ".json"), q);
        if (target && cmd.m_round == 1 && drop)
            Faults().Arm({point, static_cast<std::int64_t>(cmd.m_dispatchId), 1, Action::Fail});
        return reply;
    });
    Save(role / "before.json", SiftObserve(fixture));
    SiftWait([&] { return fs::exists(phase / "driver-listening.json"); }, "SIFT driver start");
    Require(worker.Start() && worker.WaitForRing(180), "SIFT worker ring");
    if (target && !drop) {
        SiftWait([&] { return fs::exists(role / "entered-1.json"); }, "target fault dispatch");
        rule = Faults().ArmIsolated({point, -1, 1, pause ? Action::Pause : Action::Fail});
        armed.set_value();
        if (pause) {
            Require(rule.WaitForPausedOrFinished() == WaitResult::Paused, "fault boundary not reached");
            Save(role / "paused.json", Read(role / "entered-1.json"));
            if (!crash) {
                SiftWait([&] { return fs::exists(phase / "release"); }, "external fault receipt");
                rule.Resume();
            }
        }
    }
    SiftWait([&] { return fs::exists(phase / "driver.json"); }, "SIFT driver completion");
    worker.ClearDispatchCallback();
    Save(role / "after.json", SiftObserve(fixture));
    std::fflush(nullptr);
    std::_Exit(0);
}

void SiftDriver(const fs::path& output, const std::string& scenario, bool reopen) {
    const auto phase = output / (reopen ? "reopen" : "first");
    fs::create_directories(phase);
    DispatcherNode dispatcher;
    Require(dispatcher.Initialize(kSiftDispatcher, kSiftWorkers) && dispatcher.Start(), "SIFT dispatcher");
    Save(phase / "driver-listening.json", true);
    SiftWait([&] { return dispatcher.AllWorkersAcked(); }, "three SIFT worker ring ACKs");
    Json rounds = Json::array();
    auto run = [&](unsigned round) {
        int timeout = round == 1 ? 45 : 1800;
        auto id = dispatcher.BroadcastDispatchCommand(DispatchCommand::Type::Search, round);
        auto start = std::chrono::steady_clock::now();
        auto result = dispatcher.WaitForDispatchResult(id, timeout);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        Json receipts = Json::array();
        for (const auto& event : Faults().Events()) {
            if (event.subject == static_cast<std::int64_t>(id) &&
                event.point.rfind("search.dispatch.", 0) == 0)
                receipts.push_back({{"sequence", event.sequence}, {"point", event.point}});
        }
        rounds.push_back({{"round", round}, {"id", id}, {"deadline_sec", timeout}, {"wait_sec", seconds},
                          {"worker_times", result.wallTimes},
                          {"caller_result", {{"outcome", result.Outcome()}, {"successful_workers", result.wallTimes.size()},
                                             {"missing_nodes", result.missingNodes}}},
                          {"receipts", receipts}, {"ring_nodes", dispatcher.GetHashRing()->NodeCount()},
                          {"all_acked", dispatcher.AllWorkersAcked()}, {"crash_receipt_at_return", fs::exists(phase/"kill.json")}});
        Save(phase / ("round-" + std::to_string(round) + ".json"), rounds.back());
    };
    if (!reopen) {
        run(0);
        if (scenario != "control") run(1);
        if (scenario == "search_s1_store_disconnect" || scenario == "search_s1_store_deadline" ||
            scenario == "search_s2_resource_rejection")
            SiftWait([&] { return fs::exists(phase / "restored") && fs::exists(phase / "worker-0" / "query-1.json"); },
                     "service restored and target completed outstanding search");
    }
    if (reopen || (scenario != "control" && scenario != "search_s2_node_crash")) run(2);
    Save(phase / "driver.json", {{"scenario", scenario}, {"rounds", rounds}});
    std::fflush(nullptr);
    std::_Exit(0);
}
