// Control producers for Insert projection cases only.

Json SiftSplitRecords(const std::string& bytes) {
    Require(bytes.size() % kSiftInsertRecord == 0, "misaligned SIFT split posting");
    Json records = Json::array();
    for (size_t off = 0; off < bytes.size(); off += kSiftInsertRecord)
        records.push_back(Hex(bytes.substr(off, kSiftInsertRecord)));
    return records;
}

Json SiftSplitWal(Helper::KeyValueIO& db) {
    std::vector<std::pair<std::string,std::string>> entries;
    Check(db.ScanPrefix("wal/split/", entries), "read SplitWAL");
    Json rows = Json::array();
    for (const auto& pair : entries) {
        Distributed::SplitWAL::Record r{};
        Require(r.Decode(pair.second), "malformed SplitWAL");
        rows.push_back({{"key",pair.first},{"source",r.srcHeadID},{"remote",r.remoteChildHeadID},
                        {"owner",r.remoteOwnerNodeIndex},{"stage",int(r.stage)}});
    }
    return rows;
}

void SiftSplitExecute(Fixture& f, WorkerNode& worker, int wi, const fs::path& out,
                      const std::string& kind, const Json& source) {
    const auto head = source.at("head").get<SizeType>(), key = f.extra->DBKey(head);
    Require(source.at("key") == key && source.at("owner") == wi && worker.GetOwner(head).isLocal,
            "attempt must run on the live source owner");
    std::string bytes;
    Check(f.db->Get(key, &bytes, MaxTimeout, nullptr), "verify source at owner before split");
    Require(SiftSplitRecords(bytes) == Read(out/"split-before.json").at("records"),
            "owner source differs from selected cold posting");

    const auto start = Faults().Events().size();
    const auto ec = f.extra->Split(&f.workspace, head);
    int written = 0;
    std::vector<SizeType> children;
    const auto events = Faults().Events();
    for (size_t i = start; i < events.size(); ++i) {
        const auto& e = events[i];
        if (e.point == "split.planned-child") children.push_back(e.subject);
        if (e.point == "split.children-written" && e.subject == head) ++written;
    }
    Save(out/"split-operation.json", {{"scenario",kind},{"source",head},{"worker",wi},
        {"success",ec==ErrorCode::Success},{"children_written",written},{"children",children}});
}

// Read the contiguous published HeadSync log, never a worker's in-memory head view
// or reconciler cursor. The cold build cannot already contain any publications.
std::map<SizeType, bool> SiftSplitPublished(Helper::KeyValueIO& db) {
    std::map<SizeType, bool> live;
    // HeadSync uses compute-shard numbers (0..2), not socket slots (1..3).
    for (int shard = 0; shard < 3; ++shard) {
        std::string raw;
        auto ec = db.Get("hs/v/" + std::to_string(shard), &raw, MaxTimeout, nullptr);
        std::uint64_t last = 0;
        if (ec != ErrorCode::Key_NotFound) {
            Check(ec, "read HeadSync published version");
            Require(raw.size() == sizeof(last), "invalid HeadSync version");
            std::memcpy(&last, raw.data(), sizeof(last));
        }
        Require(last <= 3u, "unexpected number of HeadSync publications");
        for (std::uint64_t v = 1; v <= last; ++v) {
            std::string key = "hs/e/" + std::to_string(shard) + "/";
            for (int shift = 56; shift >= 0; shift -= 8) key.push_back(static_cast<char>(v >> shift));
            raw.clear();
            Check(db.Get(key, &raw, MaxTimeout, nullptr), "read published HeadSync entry");
            HeadSyncEntry entry{};
            const size_t header = entry.EstimateBufferSize();
            Require(raw.size() >= header, "truncated HeadSync entry");
            std::uint32_t length;
            std::memcpy(&length, raw.data()+1+sizeof(SizeType), sizeof(length));
            Require(raw.size()-header == length, "invalid HeadSync vector length");
            entry.Read(reinterpret_cast<const uint8_t*>(raw.data()));
            Require(entry.m_layer == 0 && entry.m_shard == shard &&
                    (entry.op == HeadSyncEntry::Op::Add || entry.op == HeadSyncEntry::Op::Delete),
                    "wrong HeadSync entry");
            // Each shard's version order is authoritative within that shard.
            // Identical broadcasts from different shards agree on visibility.
            const bool add = entry.op == HeadSyncEntry::Op::Add;
            auto prior = live.emplace(entry.headVID, add);

            Require(prior.second || prior.first->second == add, "conflicting split publications");
        }
    }
    return live;
}

using SiftMaintenanceTask = void (*)(Fixture&, WorkerNode&, int, const fs::path&, const std::string&);

void SiftMaintenanceWorker(const std::string& pd, const std::string& prefix, const fs::path& out,
                     const std::string& kind, int wi, SiftMaintenanceTask task) {
    SiftInsertNamespace(pd, prefix);
    auto root = SiftIndexRoot(), role = out/("worker-"+std::to_string(wi));

    fs::create_directories(role);
    std::shared_ptr<VectorIndex> index;
    Check(VectorIndex::LoadIndex((root/"index").string(), index), "load cold SIFT index for split");
    WorkerNode worker;
    Fixture f(index, root);

    Require(index->GetFeatureDim() == kSiftDimension && f.index->GetOptions()->m_vectorSize == kSiftInsertBaseCount,
            "wrong split worker baseline");
    f.index->GetOptions()->m_disableReassign = true; // isolate Split from follow-on Reassign operations
    Require(worker.Initialize(f.db, wi, kSiftDispatcher, kSiftWorkers, {"tikv:20160"}), "split worker init");
    f.index->SetWorker(&worker);
    SiftWait([&] { return fs::exists(out/"driver-listening.json"); }, "producer driver listener");

    Require(worker.Start() && worker.WaitForRing(180) && worker.GetHashRing()->NodeCount()==3,
            "three-worker producer ring");
    Save(role/"ready.json", {{"worker",wi},{"scenario",kind},{"ring_nodes",3}});
    SiftWait([&]{return fs::exists(out/"ring-ready.json");}, "producer ring");

    task(f, worker, wi, out, kind);
    f.Idle();
    Save(role/"done.json", {{"worker", wi}});

    SiftWait([&]{return fs::exists(out/"driver.json");}, "producer terminal barrier");

    std::fflush(nullptr);
    std::_Exit(0);
}

void SiftSplitDriver(const fs::path& out, const std::string& kind) {
    DispatcherNode dispatcher;
    Require(dispatcher.Initialize(kSiftDispatcher, kSiftWorkers) && dispatcher.Start(), "SIFT split dispatcher");
    Save(out/"driver-listening.json", true);
    auto all = [&](const char* file) {
        for (int i = 0; i < 3; ++i)
            if (!fs::exists(out/("worker-"+std::to_string(i))/file)) return false;
        return true;
    };
    SiftWait([&] { return all("ready.json") && dispatcher.AllWorkersAcked(); }, "three split ring ACKs");
    Save(out/"ring-ready.json", true);
    SiftWait([&] { return all("done.json"); }, "split workers drained");
    Save(out/"driver.json", {{"scenario", kind}, {"ring_nodes", dispatcher.GetHashRing()->NodeCount()},
        {"all_acked", dispatcher.AllWorkersAcked()}});
    std::fflush(nullptr);
    std::_Exit(0);
}


// Check reachability at the base-vector layer too. The posting bytes alone
// could survive while every corresponding durable VID version was invalidated.
bool SiftSplitLivePosting(TiKVIO& db, SizeType head, const std::string& bytes) {
    bool hasHead = false;
    std::vector<std::string> keys, versions;
    for (size_t off = 0; off < bytes.size(); off += kSiftInsertRecord) {
        SizeType vid;
        std::memcpy(&vid, bytes.data()+off, sizeof(vid));
        if (vid < 0 || vid >= kSiftInsertBaseCount) return false;
        hasHead |= vid == head;
        std::ostringstream key;
        key << "v:0:" << std::setw(10) << std::setfill('0') << vid;
        keys.push_back(key.str());
    }
    Check(db.MultiGet(keys, &versions, MaxTimeout, nullptr), "inspect split VID versions");
    Require(versions.size() == keys.size(), "incomplete durable VID version read");
    for (size_t i = 0; i < keys.size(); ++i) {
        Require(versions[i].size() <= 1, "invalid durable VID version");
        const auto v = versions[i].empty() ? 255 : static_cast<unsigned char>(versions[i][0]);
        if (v == 254 || v != static_cast<unsigned char>(bytes[i*kSiftInsertRecord+sizeof(SizeType)]))
            return false;
    }
    return hasHead;
}

void SiftSplitInspect(const std::string& pd, const std::string& prefix, const fs::path& out,
                      const std::string& kind) {
    SiftInsertNamespace(pd, prefix);
    const auto before = Read(out/"split-before.json"), op = Read(out/"split-operation.json");
    const auto driver = Read(out/"driver.json");
    const auto head = before.at("source").get<SizeType>();
    Require(driver.at("scenario") == kind && driver.at("all_acked") == true && driver.at("ring_nodes") == 3 &&
        op.at("scenario") == kind && op.at("source") == head && op.at("worker") == before.at("worker") &&
        before.at("key") == head, "mismatched split evidence");
    TiKVIO db(pd, prefix, false, 0);
    Require(db.Available(), "split inspector cannot open TiKV");

    const auto publications = SiftSplitPublished(db);
    auto cold = Read(out/"cold-heads.json").get<std::vector<SizeType>>();
    Require(std::binary_search(cold.begin(), cold.end(), head), "source not in cold mapping");
    auto children = op.at("children").get<std::vector<SizeType>>();
    std::set<SizeType> affected{head};
    affected.insert(children.begin(), children.end());

    bool ok = true;
    for (const auto& p : publications) affected.insert(p.first);
    Json heads = Json::array(), childSummary = Json::array();
    std::multiset<std::string> reachable;
    bool sourcePresent = false, sourceUnchanged = false;
    for (auto h : affected) {
        auto it = publications.find(h);
        bool live = it != publications.end() ? it->second : std::binary_search(cold.begin(), cold.end(), h);
        std::string bytes;
        auto ec = db.Get(h, &bytes, MaxTimeout, nullptr); // layer zero: key == VID
        if (ec != ErrorCode::Key_NotFound) Check(ec, "read physical split result");
        const bool present = ec == ErrorCode::Success;
        auto records = SiftSplitRecords(bytes);
        const bool current = live && present && SiftSplitLivePosting(db, h, bytes);
        ok = ok && present == live && (!live || current);
        heads.push_back({{"head", h}, {"key", h}, {"live", live}, {"present", present}, {"records", records},
            {"current", current}, {"published", it != publications.end()}});
        if (h == head) {
            sourcePresent = present;
            sourceUnchanged = present && records == before.at("records");
        }
        if (std::find(children.begin(), children.end(), h) != children.end())
            childSummary.push_back({{"head", h}, {"key", h}, {"record_count", records.size()},
                {"fnv64", SiftFNV(bytes.data(), bytes.size())}});
        if (live) for (const auto& r : records) reachable.insert(r.get<std::string>());
    }
    bool covered = true;
    for (const auto& record : before.at("records")) {
        auto it = reachable.find(record.get<std::string>());
        if (it == reachable.end()) { covered = false; break; }
        reachable.erase(it);
    }
    ok = ok && covered;
    ok=ok && !sourceUnchanged && children.size()==2 && children[0]!=children[1] &&
        op.at("success")==true && op.at("children_written")==1;
    Save(out/"split-after.json", {{"heads", heads}, {"ok", ok},{"wal",SiftSplitWal(db)}});
    Save(out/"inspection.json", {{"scenario", kind}, {"head", head}, {"key", head}, {"owner", op.at("worker")},
        {"ok", ok}, {"source_present", sourcePresent}, {"source_unchanged", sourceUnchanged},
        {"children", childSummary}, {"source_records_covered", covered}});
}

void MergeAwait(const fs::path& path) {
    SiftWait([&] { return fs::is_regular_file(path); }, "merge phase receipt");
}

void MergeAll(const fs::path& out, const char* file) {
    for (int i=0; i<3; ++i) MergeAwait(out/("worker-"+std::to_string(i))/file);
}

Json MergePosting(Helper::KeyValueIO& db, SizeType head) {
    std::string bytes;
    auto ec=db.Get(head,&bytes,MaxTimeout,nullptr);
    if (ec != ErrorCode::Key_NotFound) Check(ec,"read physical merge posting");
    return {{"present",ec==ErrorCode::Success},{"records",SiftSplitRecords(bytes)}};
}

Json MergePair(Helper::KeyValueIO& db, const Json& pair) {
    return {{"source",MergePosting(db,pair.at("source").get<SizeType>())},
            {"candidate",MergePosting(db,pair.at("candidate").get<SizeType>())}};
}

Json MergeDurablePair(TiKVIO& db,const Json& pair) {
    auto snap=MergePair(db,pair);
    for (auto k:{"source","candidate"}) {
        std::string bytes;
        for (const auto& r:snap[k]["records"]) bytes+=Unhex(r.get<std::string>());
        snap[k]["current"]=!bytes.empty() && SiftSplitLivePosting(db,pair.at(k).get<SizeType>(),bytes);
    }
    return snap;
}

bool MergeLiveRecords(Fixture& f, SizeType head, const std::string& bytes,
                      std::map<SizeType,std::string>& unique) {
    bool self=false;
    std::set<SizeType> ids;
    for (const auto& r:SiftSplitRecords(bytes)) {
        auto record=Unhex(r.get<std::string>());
        SizeType vid;
        std::memcpy(&vid,record.data(),sizeof(vid));
        if (vid<0 || vid>=kSiftInsertBaseCount || !ids.insert(vid).second) return false;
        auto v=static_cast<uint8_t>(record[sizeof(vid)]);
        if (v==254 || f.extra->InspectVersionForTest(vid)!=v) return false;
        auto entry=unique.emplace(vid,record);
        if (entry.first->second!=record) return false;
        self |= vid==head;
    }
    return self;
}

Json MergeSelect(Fixture& f, WorkerNode& worker, const std::string& kind) {
    const int threshold=f.index->GetOptions()->m_mergeThreshold;
    const auto heads=f.Heads();
    for (auto h:heads) {
        if (!worker.GetOwner(h).isLocal) continue;
        std::string a,b;
        Require(f.extra->DBKey(h)==h,"merge requires layer-zero key");
        Check(f.db->Get(h,&a,MaxTimeout,nullptr),"select merge source");
        if (a.size()>size_t(threshold)*kSiftInsertRecord) continue;
        std::map<SizeType,std::string> unique;
        if (!MergeLiveRecords(f,h,a,unique)) continue;
        std::vector<float> center(kSiftDimension);
        std::memcpy(center.data(),unique.at(h).data()+sizeof(h)+1,center.size()*sizeof(float));
        COMMON::QueryResultSet<float> q(center.data(),f.index->GetOptions()->m_internalResultNum,false,false);
        Check(f.index->SearchHeadIndex(q,1,&f.workspace),"select first merge neighbor");
        auto c=q.GetResult(1)->VID;

        if (c<0 || c==h || worker.GetOwner(c).isLocal) continue;

        if (COMMON::FineGrainedRWLock::BucketIndex(c)==COMMON::FineGrainedRWLock::BucketIndex(h)) continue;
        Check(f.db->Get(c,&b,MaxTimeout,nullptr),"select candidate posting");
        if (!MergeLiveRecords(f,c,b,unique)) continue;
        // Keep the survivor clear of follow-on merge/split thresholds.
        if (unique.size()<=size_t(threshold) ||
            unique.size()+8>=size_t(f.extra->PostingSizeLimitForTest())) continue;
        const auto loser=a.size()>=b.size()?c:h;

        Json pair{{"scenario",kind},{"source",h},{"candidate",c},{"survivor",loser==h?c:h},{"loser",loser},
            {"peer",worker.GetOwner(c).nodeIndex-1},{"source_records",SiftSplitRecords(a)},
            {"candidate_records",SiftSplitRecords(b)},{"source_vector",Hex(unique.at(h).substr(sizeof(h)+1))}};

        return pair;
    }
    throw std::runtime_error("no eligible first merge neighbor for "+kind);
}

void SiftMergeTask(Fixture& f, WorkerNode& worker, int wi, const fs::path& out, const std::string& kind) {

    if (!wi) {
        Require(SiftSplitPublished(*f.db).empty(), "nonpristine merge namespace");
        Save(out/"merge-before.json",MergeSelect(f,worker,kind));
    }
    MergeAwait(out/"merge-before.json");
    const auto pair=Read(out/"merge-before.json");

    const SizeType source=pair.at("source"), c=pair.at("candidate");
    const int peer=pair.at("peer");
    Require(worker.GetOwner(source).nodeIndex==1 && worker.GetOwner(c).nodeIndex==peer+1,"merge route drift");

    const auto role=out/("worker-"+std::to_string(wi));

    Distributed::HeadSyncLog log(f.db,wi);

    Require(f.index->ContainSample(source,1) && f.index->ContainSample(c,1),"pair not reachable at baseline");
    Save(role/"merge-ready.json",true);
    MergeAll(out,"merge-ready.json");

    if (!wi) {
        auto ec=f.extra->MergeForTest(&f.workspace,source);
        Save(out/"operation.json",{{"scenario",kind},{"success",ec==ErrorCode::Success}});
    }
    MergeAwait(out/"operation.json");
    const int shard=pair.at("loser")==source?0:peer;
    auto end=std::chrono::steady_clock::now()+std::chrono::seconds(15);
    while (log.LoadCursor(shard)!=1 && std::chrono::steady_clock::now()<end)
        std::this_thread::sleep_for(std::chrono::milliseconds(25));

    Save(role/"visibility.json",{{"source",f.index->ContainSample(source,1)},
        {"candidate",f.index->ContainSample(c,1)},{"cursor",log.LoadCursor(shard)}});
}

void SiftMergeInspect(const std::string& pd,const std::string& prefix,const fs::path& out,const std::string&) {
    SiftInsertNamespace(pd,prefix);
    auto db=std::make_shared<TiKVIO>(pd,prefix,false,0);
    Require(db->Available(),"merge inspector cannot open TiKV");
    auto pair=Read(out/"merge-before.json"), after=MergeDurablePair(*db,pair);
    after["history"]=Json::array();
    after["cursors"]=Json::array();
    const int owner=pair.at("loser")==pair.at("source")?0:pair.at("peer").get<int>();
    for (int wi=0; wi<3; ++wi) {
        std::string raw;
        auto ec=db->Get("hs/c/"+std::to_string(wi)+"/"+std::to_string(owner),&raw,MaxTimeout,nullptr);
        uint64_t cursor=0;
        if (ec!=ErrorCode::Key_NotFound) {
            Check(ec,"inspect worker cursor");
            Require(raw.size()==sizeof(cursor),"malformed worker cursor");
            std::memcpy(&cursor,raw.data(),sizeof(cursor));
        }
        after["cursors"].push_back(cursor);
    }
    for (int shard=0; shard<3; ++shard) {
        Distributed::HeadSyncLog reader(db,0);
        std::string raw;
        auto ec=db->Get("hs/v/"+std::to_string(shard),&raw,MaxTimeout,nullptr);
        if (ec==ErrorCode::Key_NotFound) continue;
        Check(ec,"inspect merge log watermark");
        uint64_t end;
        Require(raw.size()==sizeof(end),"invalid merge log watermark");
        std::memcpy(&end,raw.data(),sizeof(end));
        Require(end<=16,"unexpected cascading merge log");
        auto entries=reader.ReadSince(shard,0,end);
        Require(entries.size()==end,"incomplete merge log");
        for (auto& e:entries) {
            Require(e.entry.m_shard==shard && !e.entry.m_layer &&
                (e.entry.op==HeadSyncEntry::Op::Add || e.entry.op==HeadSyncEntry::Op::Delete),"invalid merge log entry");
            after["history"].push_back({shard,e.version,e.entry.op==HeadSyncEntry::Op::Add?"add":"delete",e.entry.headVID});
        }
    }
    Save(out/"merge-after.json",after);
}
