// Included in the FailureRecoveryCases anonymous namespace.
std::string SiftInsertKind(std::string value) {
    const std::string prefix = "insert_dispatch_";
    if (value.rfind(prefix, 0) == 0) value.erase(0, prefix.size());
    static const std::set<std::string> valid{"control", "request_not_delivered", "response_lost",
        "before_commit", "partial_commit", "after_commit", "unknown_written", "receiver_crash", "flush_barrier"};
    Require(valid.count(value) != 0, "unsupported SIFT insert scenario: " + value);
    return value;
}

bool SiftInsertRepeat(const std::string& kind) {
    return kind == "unknown_written" || kind == "before_commit";
}

void SiftInsertNamespace(const std::string& pd, const std::string& prefix) {
    const auto root = SiftIndexRoot();
    const auto m = Read(root / "build.json");
    Require(m.at("pd") == pd && m.at("prefix") == prefix && m.at("storage") == "TIKVIO" &&
            m.at("index_path") == (root / "index").string() && m.at("base_count") == kSiftInsertBaseCount &&
            m.at("dimension") == kSiftDimension, "not the requested 900k SIFT build");
}

constexpr size_t kSiftInsertRecord = sizeof(SizeType) + 1 + kSiftDimension * sizeof(float);

// All mapped layer-zero posting lists, not just planned destinations. Keep the
// evidence proportional to the head count + inserts, not 900k raw base vectors.
// No LoadIndex, worker initialization, reconcile, SetR or version-cache writes.
Json SiftInsertObserve(Helper::KeyValueIO& db, const Json& mapping) {
    Json snapshot{{"heads", Json::array()}, {"records", Json::array()}};
    for (const std::string key : {"vi", "vc", "vm"}) {
        std::string bytes;
        auto ec = db.Get(key + ":0", &bytes, MaxTimeout, nullptr);
        if (ec == ErrorCode::Key_NotFound) { snapshot[key] = nullptr; continue; }
        Check(ec, "read durable version-map metadata");
        Require(bytes.size() == sizeof(SizeType), "malformed durable version-map metadata");
        SizeType n;
        std::memcpy(&n, bytes.data(), sizeof(n));
        snapshot[key] = n;
    }
    for (size_t begin = 0; begin < mapping.size(); begin += 16) {
        std::vector<SizeType> keys;
        for (size_t i = begin; i < std::min(mapping.size(), begin + 16); ++i)
            keys.push_back(mapping.at(i).at("key").get<SizeType>());
        std::vector<std::string> values;
        Check(db.MultiGet(keys, &values, MaxTimeout, nullptr), "read SIFT posting lists");
        Require(values.size() == keys.size(), "incomplete posting read");
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto head = mapping.at(begin+i).at("head").get<SizeType>();
            const auto& posting = values[i];
            Require(posting.size() % kSiftInsertRecord == 0, "misaligned SIFT posting");
            std::string old;
            old.reserve(posting.size());
            for (size_t off = 0; off < posting.size(); off += kSiftInsertRecord) {
                SizeType vid;
                std::memcpy(&vid, posting.data()+off, sizeof(vid));
                if (vid < kSiftInsertBaseCount) {
                    old.append(posting, off, kSiftInsertRecord);
                    continue;
                }
                std::ostringstream key;
                key << "v:0:" << std::setw(10) << std::setfill('0') << vid;
                std::string raw;
                auto ec = db.Get(key.str(), &raw, MaxTimeout, nullptr);
                if (ec != ErrorCode::Key_NotFound) Check(ec, "read individual durable VID version");
                Require(raw.size() <= 1, "invalid individual version");
                const int current = raw.empty() ? 255 : static_cast<unsigned char>(raw[0]);
                snapshot["records"].push_back({{"vid", vid}, {"head", head},
                    {"version", static_cast<unsigned char>(posting[off+sizeof(vid)])},
                    {"current_version", current}, {"deleted", current == 254},
                    {"explicit_version", ec != ErrorCode::Key_NotFound},
                    {"record", Hex(posting.substr(off, kSiftInsertRecord))}});
            }
            snapshot["heads"].push_back({{"head", head}, {"old_count", old.size()/kSiftInsertRecord},
                {"old_fnv64", SiftFNV(old.data(), old.size())}, {"byte_count", posting.size()}});
        }
    }
    return snapshot;
}

struct SiftInsertInput {
    std::vector<float> vectors;
    Json rows = Json::array();
    Json baseSamples = Json::array();
};

SiftInsertInput SiftInsertSelect(Fixture& f, WorkerNode& origin) {
    auto tail = SiftRead("insert.fbin", kSiftInsertCount);
    int remaining[] = {1, 2, 2};
    SiftInsertInput input;
    std::set<SizeType> seen;
    for (int i = 0; i < kSiftInsertCount && input.rows.size() < 5; ++i) {
        auto vec = (float*)tail->GetVector(i);
        std::vector<BasicResult> selected(1);
        int n = 0;
        f.extra->RNGSelection(&f.workspace, selected, vec, n);
        if (!n) continue;
        const auto head = selected.front().VID;
        const auto worker = origin.GetOwner(head).nodeIndex - 1;
        Require(worker >= 0 && worker < 3, "invalid live ring owner");
        if (!remaining[worker] || seen.count(head)) continue;
        std::string posting;
        Check(f.db->Get(f.extra->DBKey(head), &posting, MaxTimeout, nullptr), "read candidate posting");
        if (posting.empty() || posting.size()/kSiftInsertRecord + 4 >= size_t(f.extra->PostingSizeLimitForTest())) continue;
        Require(posting.size() % kSiftInsertRecord == 0, "misaligned candidate base posting");
        seen.insert(head);
        --remaining[worker];
        input.rows.push_back({{"input_offset", i}, {"head", head}, {"owner", worker},
            {"vector_hex", Hex(std::string(reinterpret_cast<const char*>(vec), kSiftDimension*sizeof(float)))}});
        for (size_t off : std::set<size_t>{0, posting.size()-kSiftInsertRecord}) {
            SizeType vid;
            std::memcpy(&vid, posting.data()+off, sizeof(vid));
            input.baseSamples.push_back({{"vid", vid}, {"head", head},
                {"record", Hex(posting.substr(off, kSiftInsertRecord))}});
        }
        input.vectors.insert(input.vectors.end(), vec, vec + kSiftDimension);
    }
    Require(input.rows.size() == 5, "tail lacks five distinct live destinations with posting headroom");
    return input;
}

void SiftInsertWorker(const std::string& pd, const std::string& prefix, const fs::path& out,
                      const std::string& kind, int wi) {
    SiftInsertNamespace(pd, prefix);
    const auto root = SiftIndexRoot(), role = out / ("worker-" + std::to_string(wi));
    fs::create_directories(role);
    Hit("insert.worker.started", wi);
    std::shared_ptr<VectorIndex> index;
    Check(VectorIndex::LoadIndex((root/"index").string(), index), "load 900k SIFT head index");
    WorkerNode worker;
    Fixture f(index, root);
    Require(index->GetFeatureDim() == kSiftDimension &&
            f.index->GetOptions()->m_vectorSize == kSiftInsertBaseCount, "wrong local SIFT allocation base");
    // One replica makes each assigned VID's expected placement unambiguous.
    f.index->GetOptions()->m_replicaCount = 1;
    Require(worker.Initialize(f.db, wi, kSiftDispatcher, kSiftWorkers, {"tikv:20160"}), "SIFT insert worker init");
    f.index->SetWorker(&worker);
    const bool barrier = kind == "receiver_crash" || kind == "flush_barrier";
    worker.SetBatchAppendWalPendingItemsCap(1); // two distinct heads/RPC => synchronous response
    worker.SetRpcRetry(kind == "response_lost" ? 2 : 1);
    worker.SetRpcTimeoutSec(barrier ? 45 : 4);
    SiftInsertInput input;
    RuleHandle pause;
    worker.SetDispatchCallback([&](const DispatchCommand& cmd) {
        Require(cmd.m_type == DispatchCommand::Type::Insert &&
                (cmd.m_round == 1 || (SiftInsertRepeat(kind) && cmd.m_round == 2)), "unexpected SIFT insert command");
        const auto r = std::to_string(cmd.m_round);
        auto metaCount = [&]() -> int64_t {
            auto* m = f.index->GetMetadata();
            return m ? static_cast<int64_t>(m->Count()) : -1;
        };
        Json result{{"dispatch", cmd.m_dispatchId}, {"round", cmd.m_round}, {"worker", wi},
            {"local_size_before", f.index->GetOptions()->m_vectorSize}, {"metadata_count_before", metaCount()}};
        auto add = ErrorCode::Success, flush = ErrorCode::Success;
        auto packet = SPFreshTest::ExecuteWorkerInsert(cmd, [&] {
            if (wi != 0) return; // empty input shard; owns real received postings
            Hit("insert.attempt.begin", cmd.m_dispatchId);
            std::vector<SizeType> ids(input.rows.size(), -1);
            add = f.index->AddIndex(input.vectors.data(), static_cast<SizeType>(ids.size()),
                kSiftDimension, nullptr, false, true, ids.data());
            auto rows = input.rows;
            for (size_t i = 0; i < ids.size(); ++i) rows.at(i)["vid"] = ids[i];
            Save(out / ("ledger-"+r+".json"), {{"dispatch", cmd.m_dispatchId}, {"round", cmd.m_round},
                {"rows", rows}, {"add_code", int(add)}, {"queued", worker.GetRemoteQueueSize()}});
            flush = worker.FlushRemoteAppends();
            Hit("insert.attempt.end", cmd.m_dispatchId);
        });
        result.update(Json{{"add_code", int(add)}, {"flush_code", int(flush)},
            {"packet_status", int(packet.m_status)}, {"packet_code", packet.m_errorCode},
            {"local_size_after", f.index->GetOptions()->m_vectorSize}, {"metadata_count_after", metaCount()}});
        Save(role / ("result-"+r+".json"), result);
        return packet;
    });
    SiftWait([&] { return fs::exists(out/"driver-listening.json"); }, "insert driver listening");
    Require(worker.Start() && worker.WaitForRing(180) && worker.GetHashRing()->NodeCount() == 3,
            "SIFT insert worker ring");
    if (wi == 0) {
        input = SiftInsertSelect(f, worker);
        Save(out/"base-samples.json", input.baseSamples);
        Json mapping = Json::array();
        for (auto h : f.Heads()) mapping.push_back({{"head", h}, {"key", f.extra->DBKey(h)}});
        Save(out/"mapping.json", mapping);
        Save(out/"before-1.json", SiftInsertObserve(*f.db, mapping));
        if (kind == "request_not_delivered") Faults().Arm({"remote.before-send", -1, 1, Action::Fail});
    } else if (wi == 1) {
        if (barrier) {
            pause = Faults().ArmScoped({"remote.before-apply", -1, 1, Action::Pause});
            worker.SetBatchTaskForTest([&](std::function<void()> run) { pause.Track(std::move(run)); });
        } else {
            const char* fault = kind == "before_commit" ? "storage.multimerge.before" :
                kind == "partial_commit" ? "storage.multimerge.partial" :
                kind == "after_commit" ? "storage.multimerge.after" :
                kind == "response_lost" ? "remote.before-response" : nullptr;
            if (fault) Faults().Arm({fault, -1, 1, Action::Fail});
        }
    }
    Save(role/"ready.json", {{"worker", wi}, {"ring_nodes", worker.GetHashRing()->NodeCount()}});
    if (wi == 1 && barrier) {
        Require(pause.WaitForPausedOrFinished() == WaitResult::Paused, "receiver missed pre-apply hook");
        const auto ledger = Read(out/"ledger-1.json");
        Json targets = Json::array();
        for (const auto& row : ledger.at("rows")) {
            if (row.at("owner") != wi) continue;
            auto head = row.at("head").get<SizeType>();
            targets.push_back({{"head", head}, {"key", f.extra->DBKey(head)}});
        }
        Require(targets.size() == 2, "wrong target set at receiver pause");
        Save(role/"paused.json", {{"worker", wi}, {"dispatch", ledger.at("dispatch")},
            {"target_state", SiftInsertObserve(*f.db, targets)}});
        SiftWait([&] { return fs::exists(out/"release"); }, "external release (or SIGKILL)");
        Require(kind == "flush_barrier", "crash case must not resume");
        pause.Resume();
    }
    if (wi == 0 && SiftInsertRepeat(kind)) {
        SiftWait([&] { return fs::exists(out/"round-1.json") && fs::exists(role/"result-1.json"); },
                 "first insert attempt complete");
        f.Idle();
        const auto state = SiftInsertObserve(*f.db, Read(out/"mapping.json"));
        Save(out/"after-1.json", state);
        Save(out/"before-2.json", state); // same no-writer boundary, before retry broadcast
    }
    SiftWait([&] { return fs::exists(out/"driver.json"); }, "SIFT insert terminal dispatch result");
    worker.ClearDispatchCallback();
    f.Idle();
    std::fflush(nullptr);
    std::_Exit(0);
}

void SiftInsertDriver(const fs::path& out, const std::string& kind) {
    DispatcherNode dispatcher;
    Require(dispatcher.Initialize(kSiftDispatcher, kSiftWorkers) && dispatcher.Start(), "SIFT insert dispatcher");
    Save(out/"driver-listening.json", true);
    SiftWait([&] {
        for (int i=0; i<3; ++i)
            if (!fs::exists(out/("worker-"+std::to_string(i))/"ready.json")) return false;
        return dispatcher.AllWorkersAcked();
    }, "three armed SIFT insert workers");
    if (kind == "unknown_written") Faults().Arm({"insert.dispatch.drop-result", -1, 1, Action::Fail});
    Json rounds = Json::array();
    for (unsigned round = 1; round <= (SiftInsertRepeat(kind) ? 2u : 1u); ++round) {
        if (round == 2)
            SiftWait([&] { return fs::exists(out/"before-2.json"); }, "observe first attempt before reissuing");
        const int timeout = kind == "unknown_written" && round == 1 ? 12 : 120;
        const auto start = std::chrono::steady_clock::now();
        const auto id = dispatcher.BroadcastDispatchCommand(DispatchCommand::Type::Insert, round);
        auto times = dispatcher.WaitForAllResults(id, timeout);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        Json receipts = Json::array();
        for (const auto& event : Faults().Events()) {
            if (event.subject == static_cast<int64_t>(id) && event.point.rfind("insert.dispatch.", 0) == 0)
                receipts.push_back({{"sequence", event.sequence}, {"point", event.point}, {"injected", event.injected}});
        }
        rounds.push_back({{"round", round}, {"id", id}, {"deadline_sec", timeout}, {"wait_sec", seconds},
            {"worker_times", times}, {"receipts", receipts}, {"ring_nodes", dispatcher.GetHashRing()->NodeCount()},
            {"all_acked", dispatcher.AllWorkersAcked()}});
        Save(out/("round-"+std::to_string(round)+".json"), rounds.back());
    }
    Save(out/"driver.json", {{"scenario", kind}, {"rounds", rounds}});
    std::fflush(nullptr);
    std::_Exit(0);
}

void SiftInsertInspect(const std::string& pd, const std::string& prefix, const fs::path& out,
                       const std::string& kind) {
    SiftInsertNamespace(pd, prefix);
    Require(Read(out/"driver.json").at("scenario") == kind, "snapshot scenario mismatch");
    TiKVIO db(pd, prefix, false, 0);
    Require(db.Available(), "read-only inspector could not connect to TiKV");
    Save(out/(SiftInsertRepeat(kind) ? "after-2.json" : "after-1.json"),
         SiftInsertObserve(db, Read(out/"mapping.json")));
}
