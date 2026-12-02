// Merge control producer for Insert projection cases.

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
