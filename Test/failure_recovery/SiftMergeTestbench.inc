// Included after the shared three-worker maintenance harness.
bool SiftMergeCase(const std::string& kind) {
    static const std::set<std::string> cases{
        "control", "source_read_failure", "retired_source", "local_candidate_busy",
        "remote_candidate_busy", "candidate_read_failure", "survivor_put_failure",
        "survivor_reply_lost", "loser_delete_failure", "loser_reply_lost",
        "lease_holder_crash", "lease_holder_crash_after_delete", "delay_delete", "duplicate_delete", "reorder_delete"};
    return cases.count(kind) != 0;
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
        if (c<0 || c==h || worker.GetOwner(c).isLocal!=(kind=="local_candidate_busy")) continue;
        if (COMMON::FineGrainedRWLock::BucketIndex(c)==COMMON::FineGrainedRWLock::BucketIndex(h)) continue;
        Check(f.db->Get(c,&b,MaxTimeout,nullptr),"select candidate posting");
        if (!MergeLiveRecords(f,c,b,unique)) continue;
        // No follow-on merge/split, including the small M6 fenced append probes.
        if (unique.size()<=size_t(threshold) ||
            unique.size()+8>=size_t(f.extra->PostingSizeLimitForTest())) continue;
        const auto loser=a.size()>=b.size()?c:h;
        if ((kind=="retired_source" || kind.find("lease_holder_crash")==0 || kind=="delay_delete" ||
             kind=="duplicate_delete" || kind=="reorder_delete") && loser!=h) continue;
        Json pair{{"scenario",kind},{"source",h},{"candidate",c},{"survivor",loser==h?c:h},{"loser",loser},
            {"peer",worker.GetOwner(c).nodeIndex-1},{"source_records",SiftSplitRecords(a)},
            {"candidate_records",SiftSplitRecords(b)},{"source_vector",Hex(unique.at(h).substr(sizeof(h)+1))}};
        if (kind.find("lease_holder_crash")==0) {
            Json markers=Json::array();
            for (auto donor:heads) {
                if (donor==h || donor==c) continue;
                std::string bytes;
                Check(f.db->Get(donor,&bytes,MaxTimeout,nullptr),"select fenced append markers");
                for (const auto& r:SiftSplitRecords(bytes)) {
                    auto record=Unhex(r.get<std::string>());
                    SizeType vid;
                    std::memcpy(&vid,record.data(),sizeof(vid));
                    const auto v=static_cast<uint8_t>(record[sizeof(vid)]);
                    if (vid<0 || vid>=kSiftInsertBaseCount || v==254 || f.extra->InspectVersionForTest(vid)!=v ||
                        !unique.emplace(vid,record).second) continue;
                    markers.push_back(r);
                    if (markers.size()==6) break;
                }
                if (markers.size()==6) break;
            }
            Require(markers.size()==6,"six distinct current SIFT markers outside merge pair required");
            pair["markers"]=markers;
        }
        return pair;
    }
    throw std::runtime_error("no eligible first merge neighbor for "+kind);
}

// Only product events recorded after entry into this attempt.
Json MergeTrace(size_t start) {
    Json trace=Json::array();
    auto events=Faults().Events();
    for (size_t i=start; i<events.size(); ++i) {
        const auto& e=events[i];
        if (e.point.find("merge.")==0 || e.point.find("storage.")==0 ||
            e.point=="insert.sync.send-delete")
            trace.push_back({{"point",e.point},{"head",e.subject},{"injected",e.injected}});
    }
    return trace;
}

void MergeContention(Fixture& f, int wi, const fs::path& out,
                     const Json& pair, Json& op) {
    const auto source=pair.at("source").get<SizeType>(), c=pair.at("candidate").get<SizeType>();
    const int peer=pair.at("peer");
    if (peer && wi==peer) {
        auto lock=f.extra->TryPostingLockForTest(c);
        Require(lock.owns_lock(),"remote owner competing lock denied");
        auto start=Faults().Events().size();
        Save(out/"busy.json",{{"candidate",c},{"worker",wi}});
        MergeAwait(out/"first-attempt.json");
        auto events=Faults().Events();
        int denied=0;
        for (size_t i=start; i<events.size(); ++i)
            denied+=events[i].point=="lease.remote-denied-source-busy" && events[i].subject==c;
        lock.unlock();
        Save(out/"released.json",{{"candidate",c},{"denied",denied}});
    }
    if (wi) return;
    std::unique_lock<std::shared_timed_mutex> local;
    if (peer) MergeAwait(out/"busy.json");
    else {
        local=f.extra->TryPostingLockForTest(c);
        Require(local.owns_lock(),"local competing lock denied");
    }
    std::atomic<int> attempts{0};
    Json jobs=Json::array();
    f.extra->m_mergeTaskForTest=[&](SizeType h,std::function<ErrorCode()> run) {
        auto start=Faults().Events().size();
        auto rc=run();
        jobs.push_back({{"source",h},{"failed",rc==ErrorCode::Fail},{"success",rc==ErrorCode::Success},
                        {"trace",MergeTrace(start)}});
        if (++attempts==1) {
            Save(out/"first-attempt.json",MergePair(*f.db,pair));
            MergeAwait(out/"released.json"); // backoff/requeue is exclusively the executor's
        }
        return rc;
    };
    std::promise<void> drained;
    auto done=drained.get_future();
    f.extra->MergeAsync(source,[&]{drained.set_value();});
    MergeAwait(out/"first-attempt.json");
    if (!peer) { local.unlock(); Save(out/"released.json",true); }
    Require(done.wait_for(kTimeout)==std::future_status::ready,"queued merge did not terminate");
    f.Idle();
    f.extra->m_mergeTaskForTest=nullptr;
    op["jobs"]=jobs;
}

ErrorCode MergeFenced(WorkerNode& worker,const Json& pair,uint64_t token,size_t i) {
    auto marker=Unhex(pair.at("markers").at(i).get<std::string>());
    return worker.SendFencedRemoteAppend(pair.at("peer").get<int>()+1,0,pair.at("candidate").get<SizeType>(),
                                         nullptr,1,marker,token);
}

unsigned MergeDeniedReplies(WorkerNode& worker);

void MergeLeaseProbe(Fixture& f,WorkerNode& worker,const fs::path& out,const Json& pair,bool reopen) {
    const int peer=pair.at("peer");
    auto c=pair.at("candidate").get<SizeType>();
    auto old=Read(out/"lease-cut.json").at("grant").get<uint64_t>();
    uint64_t fresh=0;
    SiftWait([&]{fresh=worker.SendRemoteLock(peer+1,0,c,true); return fresh!=0;},
             "replacement lease after holder death");
    Json probe{{"fresh",fresh},{"stale",old},{"before",MergePosting(*f.db,c)}};
    const size_t base=reopen?3:0;
    probe["positive"]=MergeFenced(worker,pair,fresh,base)==ErrorCode::Success;
    probe["after_positive"]=MergePosting(*f.db,c);
    probe["stale_write"]=MergeFenced(worker,pair,old,base+1)==ErrorCode::Success;
    const unsigned prior=MergeDeniedReplies(worker);
    probe["stale_unlock"]=worker.SendRemoteLock(peer+1,0,c,false,old);
    probe["unlock_reply_denied"]=MergeDeniedReplies(worker)==prior+1;
    probe["still_writable"]=MergeFenced(worker,pair,fresh,base+2)==ErrorCode::Success;
    probe["after"]=MergePosting(*f.db,c);
    probe["release"]=worker.SendRemoteLock(peer+1,0,c,false,fresh);
    Save(out/(reopen?"restarted-probe.json":"expiry-probe.json"),probe);
}

// Observe the real grant without guessing the token or substituting a lock
// callback. All packets, including the observed response, go to the original handler.
class MergeLeaseWitness : public WorkerNode {
public:
    std::atomic<uint64_t> grant{0};
    std::atomic<unsigned> grants{0};
    std::atomic<unsigned> denials{0};
protected:
    void RegisterClientHandlers(Socket::PacketHandlerMapPtr& handlers) override {
        WorkerNode::RegisterClientHandlers(handlers);
        auto& handle=handlers->at(Socket::PacketType::RemoteLockResponse);
        auto next=handle;
        handle=[this,next](Socket::ConnectionID connection,Socket::Packet packet) {
            RemoteLockResponse response{};
            if (packet.Header().m_processStatus==Socket::PacketProcessStatus::Ok &&
                packet.Header().m_bodyLength==response.EstimateBufferSize() && response.Read(packet.Body())) {
                if (response.m_status==RemoteLockResponse::Status::Granted && response.m_token) {
                    grant.store(response.m_token);
                    ++grants;
                } else if (response.m_status==RemoteLockResponse::Status::Denied) ++denials;
            }
            next(connection,std::move(packet));
        };
    }
};

unsigned MergeDeniedReplies(WorkerNode& worker) {
    return dynamic_cast<MergeLeaseWitness&>(worker).denials.load();
}

void SiftMergeTask(Fixture& f, WorkerNode& worker, int wi, const fs::path& out, const std::string& kind) {
    Require(SiftMergeCase(kind),"unknown merge case");
    const bool crash=kind.find("lease_holder_crash")==0, reopen=crash && out.filename()=="reopen";
    const auto base=reopen?out.parent_path():out;
    if (!wi && !reopen) {
        Require(SiftSplitPublished(*f.db).empty(),"nonpristine merge namespace");
        Save(base/"merge-before.json",MergeSelect(f,worker,kind));
    }
    MergeAwait(base/"merge-before.json");
    const auto pair=Read(base/"merge-before.json");
    const SizeType source=pair.at("source"), c=pair.at("candidate"), loser=pair.at("loser"),
                   survivor=pair.at("survivor");
    const int peer=pair.at("peer");
    Require(worker.GetOwner(source).nodeIndex==1 && worker.GetOwner(c).nodeIndex==peer+1,"merge route drift");
    if (reopen) {
        if (wi==3-peer) MergeLeaseProbe(f,worker,base,pair,true);
        MergeAwait(base/"restarted-probe.json");
        return;
    }
    const auto role=out/("worker-"+std::to_string(wi));
    const bool delay=kind=="delay_delete", duplicate=kind=="duplicate_delete", reorder=kind=="reorder_delete";
    Distributed::HeadSyncLog log(f.db,wi);
    // The marker is the last entry in the SAME packet as a replay, on an otherwise unused
    // layer. Its callback runs only after the actual layer-zero receiver callback returned.
    constexpr int markerLayer=77;
    if ((duplicate || reorder) && wi)
        worker.SetHeadSyncCallback(markerLayer,[&,role,loser](const HeadSyncEntry& e) {
            if (e.headVID==loser) Save(role/"replay-received.json",{{"present",f.index->ContainSample(loser,1)}});
        });
    Require(f.index->ContainSample(source,1) && f.index->ContainSample(c,1),"pair not reachable at baseline");
    Save(role/"merge-ready.json",true);
    MergeAll(out,"merge-ready.json");
    if (reorder) {
        if (!wi) {
            HeadSyncEntry add{}; add.op=HeadSyncEntry::Op::Add; add.headVID=loser;
            add.headVector=Unhex(pair.at("source_vector").get<std::string>());
            std::vector<HeadSyncEntry> entries{add};
            Require(log.Append(0,entries)==1,"seed earlier owner Add");
        }
        SiftWait([&]{return log.LoadCursor(0)==1;},"earlier Add applied");
        Require(f.index->ContainSample(loser,1),"earlier Add not live");
        Save(role/"prior-add.json",true);
        MergeAll(out,"prior-add.json");
    }
    Json op{{"scenario",kind}};
    const bool busy=kind=="local_candidate_busy" || kind=="remote_candidate_busy";
    const bool storage=kind=="source_read_failure" || kind=="candidate_read_failure" ||
        kind=="survivor_put_failure" || kind=="survivor_reply_lost" ||
        kind=="loser_delete_failure" || kind=="loser_reply_lost";
    if (storage && wi==1) {
        MergeAwait(out/"fault-cut.json");
        auto snap=MergeDurablePair(dynamic_cast<TiKVIO&>(*f.db),pair);
        snap["visible"]={{"source",f.index->ContainSample(source,1)},{"candidate",f.index->ContainSample(c,1)}};
        Save(out/"fault-readback.json",snap);
    }
    if (busy) MergeContention(f,wi,out,pair,op);
    if (!wi) {
        auto apply=[&]{return f.extra->MergeForTest(&f.workspace,source);};
        auto start=Faults().Events().size();
        ErrorCode ec=ErrorCode::Undefined;
        if (busy) { /* job return codes recorded in op */ }
        else if (crash || delay) {
            const char* point=delay?"insert.sync.send-delete":
                kind=="lease_holder_crash"?"merge.before-loser-cleanup":"merge.loser-deleted";
            auto rule=Faults().ArmScoped({point,loser,1,Action::Pause});
            auto job=std::async(std::launch::async,[&]{return rule.Track(apply);});
            try {
                Require(rule.WaitForPausedOrFinished()==WaitResult::Paused,"merge missed selected cut");
                Json cut{{"trace",MergeTrace(start)},{"postings",MergePair(*f.db,pair)}};
                if (crash) {
                    auto* witness=dynamic_cast<MergeLeaseWitness*>(&worker);
                    Require(witness && witness->grants.load()==1,"missing unique holder grant response");
                    cut["grant"]=witness->grant.load();
                    const unsigned prior=witness->denials.load();
                    Require(worker.SendRemoteLock(peer+1,0,c,true)==0 && witness->denials.load()==prior+1,
                            "owner did not explicitly reject competing grant at cut");
                    Save(out/"lease-cut.json",cut);
                    std::promise<void> killed; killed.get_future().wait();
                } else {
                    auto entries=log.ReadSince(0,0,1);
                    Require(entries.size()==1 && entries[0].entry.op==HeadSyncEntry::Op::Delete &&
                        entries[0].entry.headVID==loser,"notification delay before durability");
                    Save(out/"delay-cut.json",cut);
                    for (int i:{1,2}) MergeAwait(out/("worker-"+std::to_string(i))/"during-delay.json");
                }
                rule.Resume();
            } catch (...) { rule.Cancel(); throw; }
            ec=job.get();
        } else if (kind=="retired_source") {
            Check(apply(),"retire source by real merge");
            Require(!f.index->ContainSample(source,1),"source not retired");
            Save(out/"before-retired-attempt.json",MergePair(*f.db,pair));
            start=Faults().Events().size();
            auto watch=Faults().ArmScoped({"storage.get.before",source,1,Action::Fail});
            ec=watch.Track(apply);
            op["retired_read"]=watch.Triggered();
        } else if (kind=="control" || duplicate || reorder) ec=apply();
        else {
            const std::map<std::string,std::pair<std::string,SizeType>> faults{
                {"source_read_failure",{"storage.get.before",source}},
                {"candidate_read_failure",{"storage.get.before",c}},
                {"survivor_put_failure",{"storage.put.before",survivor}},
                {"survivor_reply_lost",{"storage.put.after",survivor}},
                {"loser_delete_failure",{"storage.delete.before",loser}},
                {"loser_reply_lost",{"storage.delete.after",loser}}};
            auto fault=faults.at(kind);
            auto rule=Faults().ArmScoped({fault.first,fault.second,1,Action::Fail});
            // The decorator hasn't returned to Merge yet. Block only on files:
            // re-entering this process's controller from its sink would deadlock.
            Faults().SetEventSink([&](const Event& e) {
                if (!e.injected) return;
                Save(out/"fault-cut.json",{{"point",e.point},{"head",e.subject}});
                Wait([&]{return fs::exists(out/"fault-readback.json");},"independent fault-cut readback");
            });
            ec=rule.Track(apply);
            EventsTo(out/"sift-merge-worker0-events.jsonl");
            Require(rule.Triggered(),"merge missed target storage boundary");
            if (kind=="candidate_read_failure") {
                auto local=f.extra->TryPostingLockForTest(source);
                auto token=worker.SendRemoteLock(peer+1,0,c,true);
                op["locks_free"]=local.owns_lock() && token && worker.SendRemoteLock(peer+1,0,c,false,token)==1;
            }
        }
        op.update(Json{{"success",ec==ErrorCode::Success},{"disk_error",ec==ErrorCode::DiskIOFail},
                       {"trace",MergeTrace(start)}});
        Save(out/"operation.json",op);
    }
    if (crash) {
        MergeAwait(out/"kill.json");
        if (wi==3-peer) MergeLeaseProbe(f,worker,out,pair,false);
        MergeAwait(out/"expiry-probe.json");
        return;
    }
    if (delay) {
        MergeAwait(out/"delay-cut.json");
        // Publisher is paused; its own Delete was applied before publication.
        if (wi) {
            auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(6);
            while (log.LoadCursor(0)!=1 && std::chrono::steady_clock::now()<deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            Save(role/"during-delay.json",{{"present",f.index->ContainSample(loser,1)},{"cursor",log.LoadCursor(0)}});
        }
    }
    MergeAwait(out/"operation.json");
    const bool committed=busy || delay || duplicate || reorder || kind=="retired_source" || kind=="control";
    const int shard=loser==source?0:peer;
    const uint64_t version=reorder?2:1;
    if (committed || kind=="loser_delete_failure" || kind=="loser_reply_lost") {
        auto end=std::chrono::steady_clock::now()+std::chrono::seconds(15);
        while (log.LoadCursor(shard)!=version && std::chrono::steady_clock::now()<end)
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (duplicate || reorder) {
        Save(role/"pre-replay.json",{{"cursor",log.LoadCursor(shard)},{"present",f.index->ContainSample(loser,1)}});
        MergeAll(out,"pre-replay.json");
        if (!wi) {
            auto entries=log.ReadSince(shard,0,version);
            Require(entries.size()==version && entries.front().entry.headVID==loser &&
                    entries.back().entry.headVID==loser && entries.back().entry.op==HeadSyncEntry::Op::Delete &&
                    entries.front().entry.op==(reorder?HeadSyncEntry::Op::Add:HeadSyncEntry::Op::Delete),
                    "wrong notification replay");
            auto marker=entries.back().entry; marker.m_layer=markerLayer;
            for (int node:{2,3}) worker.SendHeadSyncTo(node,{entries.back().entry,entries.front().entry,marker});
        } else MergeAwait(role/"replay-received.json");
    }
    Save(role/"visibility.json",{{"source",f.index->ContainSample(source,1)},
        {"candidate",f.index->ContainSample(c,1)},{"cursor",log.LoadCursor(shard)}});
}

// M6 alone observes actual RPC response payloads. Keep the shared worker's
// interface and the on-disk maintenance readiness/drain protocol unchanged.
void SiftMergeLeaseWorker(const std::string& pd,const std::string& prefix,const fs::path& out,
                          const std::string& kind,int wi) {
    Require(kind.find("lease_holder_crash")==0,"grant witness only for M6");
    SiftInsertNamespace(pd,prefix);
    auto root=SiftIndexRoot(), role=out/("worker-"+std::to_string(wi));
    fs::create_directories(role);
    std::shared_ptr<VectorIndex> index;
    Check(VectorIndex::LoadIndex((root/"index").string(),index),"load merge holder");
    MergeLeaseWitness worker;
    Fixture f(index,root);
    Require(index->GetFeatureDim()==kSiftDimension && f.index->GetOptions()->m_vectorSize==kSiftInsertBaseCount,
            "wrong holder baseline");
    f.index->GetOptions()->m_disableReassign=true;
    Require(worker.Initialize(f.db,wi,kSiftDispatcher,kSiftWorkers,{"tikv:20160"}),"merge witness init");
    f.index->SetWorker(&worker);
    MergeAwait(out/"driver-listening.json");
    Require(worker.Start() && worker.WaitForRing(180) && worker.GetHashRing()->NodeCount()==3,"merge holder ring");
    Save(role/"ready.json",{{"worker",wi},{"scenario",kind},{"ring_nodes",3}});
    MergeAwait(out/"ring-ready.json");
    SiftMergeTask(f,worker,wi,out,kind);
    f.Idle();
    Save(role/"done.json",{{"worker",wi}});
    MergeAwait(out/"driver.json");
    std::fflush(nullptr);
    std::_Exit(0);
}

void SiftMergeWorker(const std::string& pd,const std::string& prefix,const fs::path& out,
                     const std::string& kind,int wi) {
    if (kind.find("lease_holder_crash")==0) SiftMergeLeaseWorker(pd,prefix,out,kind,wi);
    else SiftMaintenanceWorker(pd,prefix,out,kind,wi,SiftMergeTask);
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
