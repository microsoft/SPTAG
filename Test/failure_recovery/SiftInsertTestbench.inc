// Included in the FailureRecoveryCases anonymous namespace.
std::string SiftInsertKind(std::string value) {
    const std::string prefix = "insert_dispatch_";
    if (value.rfind(prefix, 0) == 0) value.erase(0, prefix.size());
    static const std::set<std::string> valid{"control", "request_not_delivered", "response_lost",
        "before_commit", "partial_commit", "after_commit", "unknown_written", "receiver_crash",
        "receiver_crash_partial", "receiver_crash_written", "flush_barrier",
        "local_before_write", "local_partial_write", "local_after_write",
        "merge_stale", "split_visibility", "i4_split_producer", "fallback_barrier", "reassign_conflict",
        "sender_crash", "receiver_crash_wal", "request_retry", "local_before_write_retry", "local_partial_write_retry",
        "local_after_write_retry"};
    Require(valid.count(value) != 0, "unsupported SIFT insert scenario: " + value);
    return value;
}

bool SiftInsertRepeat(const std::string& kind) {
    return kind == "unknown_written" || kind == "before_commit" ||
        (kind.rfind("local_",0)==0 && kind.find("_retry") != std::string::npos);
}

bool SiftInsertProjection(const std::string& kind) {
    return kind=="merge_stale" || kind=="split_visibility" || kind=="fallback_barrier";
}

int64_t SiftInsertClock() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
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

Json SiftInsertWal(std::shared_ptr<Helper::KeyValueIO> db) {
    Distributed::BatchAppendWAL wal(std::move(db),1);
    std::vector<std::pair<std::uint64_t,std::string>> pending;
    Check(wal.Scan(pending),"read receiver admission WAL");
    Json batches=Json::array();
    for (const auto& p:pending) {
        BatchRemoteAppendRequest batch;
        Require(batch.Read(reinterpret_cast<const uint8_t*>(p.second.data()),static_cast<uint32_t>(p.second.size()))!=nullptr,
                "malformed durable batch");
        Json items=Json::array();
        for (const auto& item:batch.m_items) items.push_back({{"head",item.m_headID},{"layer",item.m_layer},
            {"count",item.m_appendNum},{"record",Hex(item.m_appendPosting)}});
        batches.push_back({{"id",p.first},{"items",items}});
    }
    return batches;
}

SiftInsertInput SiftInsertSelect(Fixture& f, WorkerNode& origin, bool localOnly) {
    auto tail = SiftRead("insert.fbin", kSiftInsertCount);
    int remaining[] = {localOnly ? 5 : 1, localOnly ? 0 : 2, localOnly ? 0 : 2};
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

// The structural producer and its three workers have exited. Reopen the original
// cold head projection paired with its original (zero) cursors, NOT a rolled-back
// posting store. The product reconciler consumes the producer's actual shard log.
struct SiftInsertCut {
    SizeType head = -1;
    int owner = 1, sender = 0;
    uint64_t version = 0;
};

Json SiftSplitRecords(const std::string&);
void SiftSplitExecute(Fixture&, WorkerNode&, int, const fs::path&, const std::string&, const Json&);
void SiftMaintenanceWorker(const std::string&, const std::string&, const fs::path&, const std::string&, int,
                           void (*)(Fixture&, WorkerNode&, int, const fs::path&, const std::string&));

// Shape two separated lobes of distinct, unmodified base records. Every possible
// medoid of the remote lobe beats the held-out query's actual cold first choice.
void SiftInsertSplitSource(Fixture& f,WorkerNode& w,const fs::path& out) {
    const auto heads=f.Heads();
    const auto base=SiftRead("base.fbin",kSiftInsertBaseCount), tail=SiftRead("insert.fbin",kSiftInsertCount);
    auto distance=[](const float* a,const float* b) {
        float s=0; for(int j=0;j<kSiftDimension;++j) {float d=a[j]-b[j];s+=d*d;} return s;
    };
    auto vec=[&](SizeType id){return (const float*)base->GetVector(id);};
    Require(f.extra->PostingSizeLimitForTest()==7,"I4 requires a seven-record split");
    f.index->GetOptions()->m_replicaCount=1;
    for (int q=0;q<256;++q) {
        auto query=(const float*)tail->GetVector(q);
        std::vector<BasicResult> sel(1);
        int n=0; f.extra->RNGSelection(&f.workspace,sel,(float*)query,n);
        Require(n==1,"missing cold route");
        auto owner=w.GetOwner(sel[0].VID).nodeIndex;
        std::vector<std::pair<float,SizeType>> near;
        for (int i=0;i<kSiftInsertBaseCount;++i) {
            float d=distance(query,vec(i));
            if (d>=sel[0].Dist*.93f || std::binary_search(heads.begin(),heads.end(),i) ||
                w.GetOwner(i).nodeIndex!=owner) continue;
            near.emplace_back(d,i);
        }
        if (near.size()<4) continue;
        std::partial_sort(near.begin(),near.begin()+4,near.end());
        for (auto h:heads) {
            auto sender=w.GetOwner(h).nodeIndex;
            if (sender==owner || distance(vec(h),query)<200000) continue;
            std::string raw;
            Check(f.db->Get(h,&raw,MaxTimeout,nullptr),"read candidate source");
            if (raw.size()!=kSiftInsertRecord) continue;
            SizeType id; std::memcpy(&id,raw.data(),sizeof(id));
            if (id!=h) continue;
            auto original=raw;
            std::vector<std::pair<float,SizeType>> local;
            for (int i=0;i<32768;++i)
                if (!std::binary_search(heads.begin(),heads.end(),i) && w.GetOwner(i).nodeIndex==sender)
                    local.emplace_back(distance(vec(h),vec(i)),i);
            std::partial_sort(local.begin(),local.begin()+2,local.end());
            auto append=[&](SizeType i){
                raw.append(reinterpret_cast<const char*>(&i),sizeof(i));
                raw.push_back(char(f.extra->InspectVersionForTest(i)));
                raw.append(reinterpret_cast<const char*>(vec(i)),kSiftDimension*sizeof(float));
            };
            append(local[0].second); append(local[1].second);
            for(int j=0;j<4;++j) append(near[j].second);
            Check(f.db->Put(h,raw,MaxTimeout,nullptr),"prepare I4 split source");
            Save(out/"cold-heads.json",heads);
            Save(out/"route-setup.json",{{"held_out",q},{"fallback",sel[0].VID},{"cold_distance",sel[0].Dist},
                {"remote_max_distance",near[3].first},{"cold_records",SiftSplitRecords(original)}});
            Save(out/"split-before.json",{{"source",h},{"key",h},{"worker",sender-1},{"posting_limit",7},
                 {"records",SiftSplitRecords(raw)}});
            Save(out/"source.json",{{"head",h},{"key",h},{"owner",sender-1}});
            return;
        }
    }
    throw std::runtime_error("no separated remote lobe for a held-out SIFT row");
}

// Keep the splitting worker's real searchable projection. The owner will reopen
// its own cold projection; neither its head nor a HeadSync entry is synthesized.
void SiftInsertSplitProducer(Fixture& f, WorkerNode& worker, int wi, const fs::path& out, const std::string&) {
    if (wi==0) SiftInsertSplitSource(f,worker,out);
    SiftWait([&]{return fs::exists(out/"source.json");},"I4 split source");
    const auto source=Read(out/"source.json");
    if (wi!=source.at("owner").get<int>()) return;
    SiftSplitExecute(f,worker,wi,out,"control",source); // NO producer fault
    f.Idle();
    const auto cold=Read(out/"cold-heads.json").get<std::vector<SizeType>>();
    auto op=Read(out/"split-operation.json");
    Require(op.at("success")==true,"I4 split failed");
    f.index->GetOptions()->m_replicaCount=1;
    auto tail=SiftRead("insert.fbin",kSiftInsertCount);
    std::set<SizeType> eligible;
    for (auto h:op.at("children").get<std::vector<SizeType>>())
        if (!worker.GetOwner(h).isLocal && !std::binary_search(cold.begin(),cold.end(),h)) eligible.insert(h);
    Require(!eligible.empty(),"I4 split elected no new remote child");
    const int i=Read(out/"route-setup.json").at("held_out").get<int>();
    std::vector<BasicResult> sel(1);
    int n=0;
    f.extra->RNGSelection(&f.workspace,sel,(float*)tail->GetVector(i),n);
    Require(n && eligible.count(sel[0].VID),"chosen held-out route missed the elected remote child");
    Check(f.index->SaveIndex((out/"sender-index").string()),"checkpoint real splitter projection");
    Save(out/"i4-route.json",{{"sender",wi},{"head",sel[0].VID},{"input_offset",i}});
}

SiftInsertCut SiftInsertReplay(Fixture& f, int wi, const fs::path& out, const std::string& kind) {
    const bool child = kind == "split_visibility";
    const auto op = Read(out/"producer"/(child ? "split-operation.json" : "operation.json"));
    Require(op.at("success") == true, "structural producer failed");
    const auto plan = child ? Read(out/"producer"/"i4-route.json") : Json();
    const auto cold = child ? Read(out/"producer"/"cold-heads.json").get<std::vector<SizeType>>() : f.Heads();
    if (wi==0) Save(out/"cold-mapping.json",cold);
    Distributed::HeadSyncLog reader(f.db,wi);
    SiftInsertCut cut;
    for (int shard=0; shard<3; ++shard) {
        const auto last = reader.GetLatestVersion(shard);
        for (const auto& e : reader.ReadSince(shard,0,last)) {
            const auto h = e.entry.headVID;
            const bool wasLive = std::binary_search(cold.begin(),cold.end(),h);
            if (cut.head >= 0) continue;
            if (child) {
                if (wasLive || h!=plan.at("head").get<SizeType>() || e.entry.op != HeadSyncEntry::Op::Add ||
                    std::find(op.at("children").begin(),op.at("children").end(),Json(h)) == op.at("children").end()) continue;
            } else if (!wasLive || e.entry.op != HeadSyncEntry::Op::Delete) continue;
            cut = {h,shard,child ? plan.at("sender").get<int>() : (shard+1)%3,e.version};
        }
        Require(reader.StoreCursor(shard,0) && reader.LoadCursor(shard)==0,"cold projection cursor not restored");
    }
    Require(cut.head>=0,"producer did not publish requested topology change");
    return cut;
}

SizeType SiftInsertConflict(Fixture& f, WorkerNode& worker, const fs::path& out) {
    for (auto h : f.Heads()) {
        if (!worker.GetOwner(h).isLocal) continue;
        std::string bytes;
        Check(f.db->Get(f.extra->DBKey(h),&bytes,MaxTimeout,nullptr),"read real maintenance source");
        Require(bytes.size()%kSiftInsertRecord==0,"misaligned maintenance source");
        for (size_t off=0; off<bytes.size(); off+=kSiftInsertRecord) {
            auto record = bytes.substr(off,kSiftInsertRecord);
            SizeType vid;
            std::memcpy(&vid,record.data(),sizeof(vid));
            if (vid==h || f.extra->InspectDeletedForTest(vid) ||
                f.extra->InspectVersionForTest(vid)!=static_cast<uint8_t>(record[sizeof(vid)])) continue;
            std::vector<float> v(kSiftDimension);
            std::memcpy(v.data(),record.data()+sizeof(vid)+1,v.size()*sizeof(float));
            std::vector<BasicResult> selected(1);
            int n=0;
            if (!f.extra->RNGSelection(&f.workspace,selected,v.data(),n,h) || !n) continue;
            auto dest=selected[0].VID;
            if (dest==h || !worker.GetOwner(dest).isLocal) continue;
            std::string posting;
            Check(f.db->Get(f.extra->DBKey(dest),&posting,MaxTimeout,nullptr),"read contention target");
            if (posting.size()/kSiftInsertRecord+4 >= size_t(f.extra->PostingSizeLimitForTest())) continue;
            Save(out/"conflict.json",{{"source",h},{"head",dest},{"vid",vid},{"record",Hex(record)},
                {"destination_before",Hex(posting)}});
            return dest;
        }
    }
    throw std::runtime_error("no real replica for same-owner Reassign");
}

// Two distinct destinations on one receiver select synchronous BatchAppend.
// Use the original SIFT centroid row if it really routes to the target;
// otherwise find a held-out row. Both are independently checked.
SiftInsertInput SiftInsertPair(Fixture& f, WorkerNode& worker, const SiftInsertCut& cut, int heldOut=-1) {
    SiftInsertInput input;
    auto tail=SiftRead("insert.fbin",kSiftInsertCount);
    auto consider=[&](const float* vec,int offset,const char* file,bool target) {
        std::vector<BasicResult> sel(1);
        int n=0;
        f.extra->RNGSelection(&f.workspace,sel,(float*)vec,n);
        if (!n || (sel[0].VID==cut.head)!=target || worker.GetOwner(sel[0].VID).nodeIndex!=cut.owner+1) return false;
        input.rows.push_back({{"matrix",file},{"input_offset",offset},{"head",sel[0].VID},{"owner",cut.owner},
            {"vector_hex",Hex(std::string(reinterpret_cast<const char*>(vec),kSiftDimension*sizeof(float)))}});
        input.vectors.insert(input.vectors.end(),vec,vec+kSiftDimension);
        return true;
    };
    for (bool target : {true,false}) {
        bool found=false;
        // Centroid is the most deterministic witness; never force routing.
        if (target && heldOut>=0) {
            Require(heldOut<kSiftInsertCount && consider((const float*)tail->GetVector(heldOut),heldOut,"insert.fbin",true),
                    "checkpoint did not preserve the elected held-out route");
            found=true;
        } else if (target && cut.head>=0 && cut.head<kSiftInsertBaseCount) {
            std::ifstream in("/data/base.fbin",std::ios::binary);
            std::vector<float> v(kSiftDimension);
            in.seekg(8+std::streamoff(cut.head)*kSiftDimension*sizeof(float));
            Require(bool(in.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(float))),"read SIFT centroid");
            found=consider(v.data(),cut.head,"base.fbin",true);
        }
        for (int i=0; !found && i<kSiftInsertCount; ++i)
            found=consider((const float*)tail->GetVector(i),i,"insert.fbin",target);
        Require(found,"no actual SIFT route to requested receiver/head");
    }
    return input;
}

void SiftInsertWorker(const std::string& pd, const std::string& prefix, const fs::path& out,
                      const std::string& kind, int wi) {
    if (kind=="i4_split_producer") {
        SiftMaintenanceWorker(pd,prefix,out,"control",wi,SiftInsertSplitProducer);
        return;
    }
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
    const bool projection=SiftInsertProjection(kind), conflict=kind=="reassign_conflict";
    SiftInsertCut cut;
    RuleHandle sync, derived;
    if (projection) {
        cut=SiftInsertReplay(f,wi,out,kind);
        const bool child=kind=="split_visibility";
        if (wi==(child ? cut.owner : cut.sender))
            sync=Faults().ArmIsolated({child ? "insert.sync.before-add" : "insert.sync.before-delete",cut.head,1,Action::Pause});
    }
    f.index->SetWorker(&worker);
    const bool barrier = kind.rfind("receiver_crash",0)==0 || kind == "flush_barrier" || kind=="sender_crash";
    worker.SetBatchAppendWalPendingItemsCap(kind=="receiver_crash_wal" && wi==1 ? 8 : 1);
    worker.SetRpcRetry(kind == "response_lost" || kind=="request_retry" ? 2 : 1);
    worker.SetRpcTimeoutSec(barrier || projection || conflict ? 90 : 4);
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
            if (wi != cut.sender) return;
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
    if (fs::exists(out/"expect-wal-replay") && wi==1) {
        f.Idle(); // SetWorker, not this harness, schedules recovery
        Save(out/"wal-replayed.json",SiftInsertWal(f.db));
    }
    if (conflict) {
        if (wi==cut.owner) SiftInsertConflict(f,worker,out);
        SiftWait([&]{return fs::exists(out/"conflict.json");},"maintenance target");
        cut.head=Read(out/"conflict.json").at("head").get<SizeType>();
    }
    if (projection) {
        bool lag=wi==(kind=="split_visibility" ? cut.owner : cut.sender);
        if (lag) Require(sync.WaitForPausedOrFinished()==WaitResult::Paused,"missing replay cut");
        else SiftWait([&]{return f.index->ContainSample(cut.head,1)==(kind=="split_visibility") &&
            Distributed::HeadSyncLog(f.db,wi).LoadCursor(cut.owner)>=cut.version;},"peer replay");
        Require(worker.GetOwner(cut.head).nodeIndex==cut.owner+1 &&
            f.index->ContainSample(cut.head,1)==(wi==cut.sender || (wi!=cut.owner && kind=="split_visibility")),
            "wrong sender/owner projections");
        Distributed::HeadSyncLog reader(f.db,wi);
        Save(role/"view.json",{{"head",cut.head},{"owner",cut.owner},{"sender",cut.sender},{"version",cut.version},
            {"cursor",reader.LoadCursor(cut.owner)},{"present",f.index->ContainSample(cut.head,1)}});
    }
    if (wi == cut.sender) {
        if (fs::exists(out/"expect-wal-replay"))
            SiftWait([&]{return fs::exists(out/"wal-replayed.json");},"reopened receiver jobs");
        if (fs::exists(out/"retry-input.json")) {
            // Replay original source offsets, not a second selection from potentially changed postings.
            const auto prior=Read(out/"retry-input.json");
            auto tail=SiftRead("insert.fbin",kSiftInsertCount);
            input.vectors.clear();
            input.rows=prior.at("rows");
            for (auto& r:input.rows) {
                int off=r.at("input_offset").get<int>();
                Require(off>=0 && off<kSiftInsertCount,"retry input out of range");
                auto v=(float*)tail->GetVector(off);
                input.vectors.insert(input.vectors.end(),v,v+kSiftDimension);
            }
        } else input = projection || conflict ? SiftInsertPair(f,worker,cut,
            kind=="split_visibility" ? Read(out/"producer"/"i4-route.json").at("input_offset").get<int>() : -1)
            : SiftInsertSelect(f, worker, kind.rfind("local_",0)==0);
        if (kind=="fallback_barrier") Save(out/"derived-input.json",input.rows.at(0));
        Save(out/"base-samples.json", input.baseSamples);
        Json mapping = Json::array();
        auto heads=f.Heads();
        if (projection) {
            SiftWait([&]{return fs::exists(out/"cold-mapping.json");},"cold head mapping");
            auto cold=Read(out/"cold-mapping.json").get<std::vector<SizeType>>();
            heads.insert(heads.end(),cold.begin(),cold.end());
            for (int shard=0; shard<3; ++shard) {
                Distributed::HeadSyncLog reader(f.db,wi);
                for (auto& e:reader.ReadSince(shard,0,reader.GetLatestVersion(shard))) heads.push_back(e.entry.headVID);
            }
        }
        for (auto h : std::set<SizeType>(heads.begin(),heads.end())) mapping.push_back({{"head", h}, {"key", f.extra->DBKey(h)}});
        Save(out/"mapping.json", mapping);
        Save(out/"before-1.json", SiftInsertObserve(*f.db, mapping));
        if (kind == "request_not_delivered" || kind=="request_retry") Faults().Arm({"remote.before-send", -1, 1, Action::Fail});
        if (kind.rfind("local_",0)==0) {
            const char* cut = kind.rfind("local_before_write",0)==0 ? "storage.multimerge.before" :
                kind.rfind("local_partial_write",0)==0 ? "storage.multimerge.partial" : "storage.multimerge.after";
            Faults().Arm({cut,-1,1,Action::Fail});
        }
    } else if (wi == cut.owner) {
        if (kind=="fallback_barrier") {
            SiftWait([&]{return fs::exists(out/"derived-input.json");},"forecast fallback destination");
            auto bytes=Unhex(Read(out/"derived-input.json").at("vector_hex").get<std::string>());
            std::vector<float> v(kSiftDimension);
            Require(bytes.size()==v.size()*sizeof(float),"invalid planned fallback input");
            std::memcpy(v.data(),bytes.data(),bytes.size());
            std::vector<BasicResult> sel(1);
            int n=0;
            Require(f.extra->RNGSelection(&f.workspace,sel,v.data(),n,cut.head) && n==1 &&
                !worker.GetOwner(sel[0].VID).isLocal,"retired route has no remote fallback on this build");
            derived=Faults().ArmIsolated({"insert.reassigned-remote."+std::to_string(sel[0].VID),-1,1,Action::Pause});
        }
        if (barrier || conflict) {
            const char* cut = conflict ? "storage.multimerge.before" : kind == "receiver_crash_written" ? "storage.multimerge.after" :
                kind == "receiver_crash_partial" ? "storage.multimerge.partial-written" : "remote.before-apply";
            if (kind == "receiver_crash_partial")
                f.extra->SetPostingIOForTest(std::make_shared<FaultStorage>(f.db, true));
            pause = Faults().ArmScoped({cut, -1, 1, Action::Pause});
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
    if (conflict && wi==cut.owner) {
        Require(pause.WaitForPausedOrFinished()==WaitResult::Paused,"append not holding destination lock");
        auto setup=Read(out/"conflict.json");
        auto record=std::make_shared<std::string>(Unhex(setup.at("record").get<std::string>()));
        auto job=std::async(std::launch::async,[&]{return f.extra->Reassign(&f.workspace,record,setup.at("source").get<SizeType>());});
        try {
            Wait([&]{
                for (const auto& e:Faults().Events()) if (e.point=="append.posting-lock-busy" && e.subject==cut.head) return true;
                return job.wait_for(std::chrono::seconds(0))==std::future_status::ready;
            },"Reassign contention");
            pause.Resume();
        } catch (...) { pause.Cancel(); throw; }
        Save(out/"maintenance.json",{{"code",int(job.get())}});
    }
    if (kind=="fallback_barrier" && wi==cut.owner) {
        Require(derived.WaitForPausedOrFinished()==WaitResult::Paused,"missing derived Reassign cut");
        Save(out/"derived-paused.json",{{"queued",worker.GetRemoteQueueSize()},{"head",cut.head}});
        SiftWait([&]{return fs::exists(out/"release-derived");},"derived release");
        auto release=SiftInsertClock();
        derived.Resume();
        Save(out/"derived-release.json",{{"head",cut.head},{"before_resume_ns",release}});
    }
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
        Require(kind == "flush_barrier" || kind=="sender_crash", "crash case must not resume");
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
    if (projection) {
        if (wi==(kind=="split_visibility" ? cut.owner : cut.sender)) sync.Resume();
        Distributed::HeadSyncLog reader(f.db,wi);
        SiftWait([&]{return reader.LoadCursor(cut.owner)>=cut.version;},"released replay");
        Save(role/"converged.json",{{"present",f.index->ContainSample(cut.head,1)},{"cursor",reader.LoadCursor(cut.owner)}});
    }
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
        const int timeout = (kind == "unknown_written" || kind=="sender_crash") && round == 1 ? 20 : 120;
        const auto start = std::chrono::steady_clock::now();
        const auto id = dispatcher.BroadcastDispatchCommand(DispatchCommand::Type::Insert, round);
        auto times = dispatcher.WaitForAllResults(id, timeout);
        auto completed=SiftInsertClock();
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        Json receipts = Json::array();
        for (const auto& event : Faults().Events()) {
            if (event.subject == static_cast<int64_t>(id) && event.point.rfind("insert.dispatch.", 0) == 0)
                receipts.push_back({{"sequence", event.sequence}, {"point", event.point}, {"injected", event.injected}});
        }
        rounds.push_back({{"round", round}, {"id", id}, {"deadline_sec", timeout}, {"wait_sec", seconds},
            {"worker_times", times}, {"receipts", receipts}, {"ring_nodes", dispatcher.GetHashRing()->NodeCount()},
            {"all_acked", dispatcher.AllWorkersAcked()}});
        if (kind=="fallback_barrier") rounds.back()["wait_return_ns"]=completed;
        Save(out/("round-"+std::to_string(round)+".json"), rounds.back());
        if (SiftInsertProjection(kind)) {
            auto build=Read(SiftIndexRoot()/"build.json");
            TiKVIO reader(build.at("pd").get<std::string>(),build.at("prefix").get<std::string>(),false,0);
            Save(out/"at-result.json",SiftInsertObserve(reader,Read(out/"mapping.json")));
        }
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
    auto state=SiftInsertObserve(db,Read(out/"mapping.json"));
    if (kind=="receiver_crash_wal" || fs::exists(out/"expect-wal-replay"))
        Save(out/"durable-wal.json",SiftInsertWal(std::shared_ptr<Helper::KeyValueIO>(&db,[](Helper::KeyValueIO*){})));
    if (kind=="reassign_conflict") {
        auto setup=Read(out/"conflict.json");
        auto head=setup.at("head").get<SizeType>(), vid=setup.at("vid").get<SizeType>();
        std::string bytes,version;
        Check(db.Get(head,&bytes,MaxTimeout,nullptr),"independent contention destination read");
        std::ostringstream key;
        key<<"v:0:"<<std::setw(10)<<std::setfill('0')<<vid;
        auto ec=db.Get(key.str(),&version,MaxTimeout,nullptr);
        if (ec!=ErrorCode::Key_NotFound) Check(ec,"independent maintenance version");
        Require(version.size()<=1 && bytes.size()%kSiftInsertRecord==0,"bad contention readback");
        Json records=Json::array();
        for (size_t i=0;i<bytes.size();i+=kSiftInsertRecord) records.push_back(Hex(bytes.substr(i,kSiftInsertRecord)));
        Save(out/"conflict-after.json",{{"head",head},{"records",records},{"current",version.empty()?255:int(uint8_t(version[0]))}});
    }
    if (SiftInsertProjection(kind)) {
        Distributed::HeadSyncLog reader(std::shared_ptr<Helper::KeyValueIO>(&db,[](Helper::KeyValueIO*){}),0);
        Json pubs=Json::array();
        for (int shard=0;shard<3;++shard) {
            auto last=reader.GetLatestVersion(shard);
            auto entries=reader.ReadSince(shard,0,last);
            Require(entries.size()==last,"incomplete independent shard history");
            for (const auto& e:entries) pubs.push_back({{"owner",shard},{"version",e.version},{"head",e.entry.headVID},
                {"add",e.entry.op==HeadSyncEntry::Op::Add}});
        }
        Save(out/"publications.json",pubs);
    }
    Save(out/(SiftInsertRepeat(kind) ? "after-2.json" : "after-1.json"),state);
}
