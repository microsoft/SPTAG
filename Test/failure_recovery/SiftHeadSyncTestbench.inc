// Only the owner publishes test stimuli. The workers' real SetWorker callbacks
// own ALL replay and cursor changes, including after process replacement.
bool SiftHeadSyncCase(const std::string& kind) {
    static const std::set<std::string> cases{"control","no_notification","duplicate_notification",
        "reordered_notification","publication_crash","commit_reply_lost","stale_checkpoint",
        "compacted_gap","snapshot_install_crash","read_six_failure","apply_six_failure","checkpoint_crash"};
    return cases.count(kind) != 0;
}

std::string HSKey(uint64_t version) {
    std::string key = "hs/e/0/";
    for (int shift=56; shift>=0; shift-=8) key.push_back(char(version >> shift));
    return key;
}

uint64_t HSCounter(Helper::KeyValueIO& db, const std::string& key) {
    std::string raw;
    auto ec=db.Get(key,&raw,MaxTimeout,nullptr);
    if (ec==ErrorCode::Key_NotFound) return 0;
    Check(ec,"inspect HeadSync counter");
    uint64_t v;
    Require(raw.size()==sizeof(v),"invalid HeadSync counter");
    std::memcpy(&v,raw.data(),sizeof(v)); return v;
}

bool HSWithin(const std::function<bool()>& predicate) {
    auto end=std::chrono::steady_clock::now()+std::chrono::seconds(15);
    do {
        if (predicate()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    } while (std::chrono::steady_clock::now()<end);
    return predicate();
}

bool HSCheckpoint(const std::string& kind) {
    return kind=="stale_checkpoint" || kind=="checkpoint_crash";
}

// Use the SAME product TiKV implementation; intercept just the target peer's
// first real request for entries 6..7. The writer and other peers are untouched.
class HSSuffixIO : public TiKVIO {
    fs::path out;
    std::string kind;
    bool first=true; // shard's ReconcileShard mutex serializes these reads
public:
    HSSuffixIO(const std::string& pd,const std::string& prefix,fs::path o,std::string k)
        : TiKVIO(pd,prefix,false,0),out(std::move(o)),kind(std::move(k)) {}
    ErrorCode MultiGet(const std::vector<std::string>& keys,std::vector<std::string>* values,
                       const std::chrono::microseconds& t,std::vector<Helper::AsyncReadRequest>* r) override {
        if(keys!=std::vector<std::string>{HSKey(6),HSKey(7)})
            return TiKVIO::MultiGet(keys,values,t,r);
        const bool inject=first; first=false;
        if(inject && kind=="compacted_gap") {
            Save(out/"gap-ready.json",true);
            SiftWait([&]{return fs::exists(out/"compacted.json");},"remove retained entry");
        }
        if(!inject && (kind=="read_six_failure" || kind=="apply_six_failure") &&
           !fs::exists(out/"retry-allowed.json")) {
            Save(out/"retry-pending.json",true);
            SiftWait([&]{return fs::exists(out/"retry-allowed.json");},"read failure observation");
        }
        auto ec=TiKVIO::MultiGet(keys,values,t,r);
        if (!inject || ec!=ErrorCode::Success) return ec;
        Require(values->size()==2 && !values->back().empty(),"missing real version seven");
        if(kind=="compacted_gap") Require(values->front().empty(),"entry six still present");
        else Require(!values->front().empty(),"entry six not durable");
        if(kind=="apply_six_failure") {
            // Return a decodable Add with one extra float. Product BKT rejects
            // the dimension of this previously unmapped VID, before mutation.
            HeadSyncEntry e{};
            e.Read(reinterpret_cast<const uint8_t*>(values->front().data()));
            Require(e.op==HeadSyncEntry::Op::Add && e.headVector.size()==128*sizeof(float),
                    "expected a valid 128-D SIFT Add");
            e.headVector.append(sizeof(float),'\0');
            values->front().resize(e.EstimateBufferSize());
            e.Write(reinterpret_cast<uint8_t*>(&values->front()[0]));
        }
        Save(out/"suffix-fault.json",{{"scenario",kind},{"versions",{6,7}}});
        if(kind=="read_six_failure") {values->clear(); return ErrorCode::DiskIOFail;}
        return ec;
    }
};

Json HSState(Fixture& f,int wi,const std::vector<SizeType>& heads) {
    Json present=Json::array();
    for(auto h:heads) present.push_back(f.index->ContainSample(h,1));
    return {{"present",present},{"cursor",HSCounter(*f.db,"hs/c/"+std::to_string(wi)+"/0")}};
}

void HSAwaitFile(const fs::path& path) {
    SiftWait([&]{return fs::exists(path);},path.filename().string().c_str());
}

void HSSelect(Fixture& f,WorkerNode& worker,const fs::path& out,const std::string& kind,int count) {
    Require(SiftSplitPublished(*f.db).empty(),"nonpristine log");
    auto mapping=f.Heads();
    std::vector<SizeType> heads;
    for(auto h:mapping) {
        if(worker.GetOwner(h).isLocal && f.index->ContainSample(h,1)) heads.push_back(h);
        if(int(heads.size())==count) break;
    }
    Require(int(heads.size())==count,"not enough live locally owned subjects");
    if(kind=="apply_six_failure") {
        Require(!f.index->GetDiskIndex(1),"dimension fault requires top-index apply");
        SizeType h=0;
        while(h<kSiftInsertBaseCount && (!worker.GetOwner(h).isLocal ||
              std::binary_search(mapping.begin(),mapping.end(),h))) ++h;
        Require(h<kSiftInsertBaseCount,"cannot select new owned SIFT head");
        heads[5]=h;
    }
    Save(out/"subjects.json",heads);
}

std::vector<HeadSyncEntry> HSEntries(const std::vector<SizeType>& heads,const std::string& kind,
                                     size_t begin,size_t end) {
    std::vector<HeadSyncEntry> entries;
    for(size_t i=begin;i<end;++i) {
        HeadSyncEntry e{}; e.op=HeadSyncEntry::Op::Delete; e.headVID=heads.at(i);
        if(i==5 && kind=="apply_six_failure") {
            e.op=HeadSyncEntry::Op::Add;
            std::ifstream in("/data/base.fbin",std::ios::binary);
            in.exceptions(std::ios::badbit|std::ios::failbit);
            e.headVector.resize(kSiftDimension*sizeof(float));
            in.seekg(2*sizeof(int32_t)+size_t(e.headVID)*e.headVector.size());
            in.read(&e.headVector[0],e.headVector.size());
        }
        entries.push_back(std::move(e));
    }
    return entries;
}

void HSCrashPause(Fixture& f,const fs::path& out,const std::string& point,
                  const std::function<void()>& operation) {
    auto rule=Faults().ArmScoped({point,-1,1,Action::Pause});
    auto call=std::async(std::launch::async,[&]{rule.Track(operation);});
    Require(rule.WaitForPausedOrFinished()==WaitResult::Paused,"crash point not reached");
    Json cut{{"point",point},{"version",HSCounter(*f.db,"hs/v/0")}};
    if(point=="storage.multiput.after") {
        std::string raw;
        Check(f.db->Get(HSKey(1),&raw,MaxTimeout,nullptr),"inspect publication at crash cut");
        cut["entry"]=Hex(raw);
    }
    Save(out/"kill-ready.json",cut);
    call.get(); // runner kills the paused container; never resume
}

void SiftHeadSyncTask(Fixture& f,WorkerNode& worker,int wi,const fs::path& out,const std::string& kind) {
    const bool crashPub=kind=="publication_crash", reply=kind=="commit_reply_lost";
    const bool duplicate=kind=="duplicate_notification", reverse=kind=="reordered_notification";
    const bool readFail=kind=="read_six_failure", gap=kind=="compacted_gap";
    const bool checkpoint=HSCheckpoint(kind), seven=checkpoint || readFail || gap || kind=="apply_six_failure";
    const int count=seven?7:((reverse || duplicate)?2:1);
    const auto role=out/("worker-"+std::to_string(wi));
    const bool reopened=fs::exists(out/"killed.json") && ((wi==0 && crashPub) || (wi==1 && checkpoint));
    if(wi==0 && !reopened) HSSelect(f,worker,out,kind,count);
    HSAwaitFile(out/"subjects.json");
    const auto heads=Read(out/"subjects.json").get<std::vector<SizeType>>();
    if(!reopened) Save(role/"sync-before.json",HSState(f,wi,heads));
    for(int i=0;i<3;++i) HSAwaitFile(out/("worker-"+std::to_string(i))/"sync-before.json");

    auto appendIO=std::make_shared<FaultStorage>(f.db);
    Distributed::HeadSyncLog writer(appendIO,wi);
    if(seven && !reopened) {
        if(wi==0) {
            auto prefix=HSEntries(heads,kind,0,5);
            Require(writer.Append(0,prefix)==5,"cannot establish checkpoint prefix");
        }
        Require(HSWithin([&]{return HSCounter(*f.db,"hs/c/"+std::to_string(wi)+"/0")==5;}),
                "could not establish required version-five precondition");
        auto base=HSState(f,wi,heads);
        if(wi==1 && checkpoint) Check(f.index->Checkpoint(),"checkpoint at five");
        Save(role/"five.json",base);
        for(int i=0;i<3;++i) HSAwaitFile(out/("worker-"+std::to_string(i))/"five.json");
    }
    if(wi==0) {
        auto entries=HSEntries(heads,kind,seven?5:0,count);
        if(crashPub && !reopened)
            HSCrashPause(f,out,"storage.multiput.after",[&]{writer.Append(0,entries);});
        uint64_t first=0;
        if(reply) {
            auto rule=Faults().ArmScoped({"storage.put-string.after",-1,1,Action::Fail});
            first=rule.Track([&]{return writer.Append(0,entries);});
            Require(rule.Triggered(),"committed version reply not lost");
        }
        if(reply || crashPub) {
            std::string raw;
            auto ec=f.db->Get(HSKey(1),&raw,MaxTimeout,nullptr);
            if(ec!=ErrorCode::Key_NotFound) Check(ec,"inspect uncertain publication");
            Save(out/"before-retry.json",{{"entry",Hex(raw)},{"version",HSCounter(*f.db,"hs/v/0")},
                                          {"first_return",first}});
            for(int i:{1,2}) HSAwaitFile(out/("worker-"+std::to_string(i))/"uncertain.json");
        }
        auto version=writer.Append(0,entries);
        if(kind=="control") worker.BroadcastHeadSync(entries);
        if(duplicate || reverse) {
            if(duplicate) entries={entries[0],entries[0],entries[1]};
            else std::reverse(entries.begin(),entries.end());
            // One real HeadSyncRequest: TCP cannot reorder its encoded hints.
            worker.SendHeadSyncTo(2,entries); // network slot 2 = worker1
        }
        Save(out/"operation.json",{{"scenario",kind},{"return_version",version}});
        if(gap) {
            HSAwaitFile(out/"gap-ready.json");
            Require(HSWithin([&]{return HSCounter(*f.db,"hs/c/2/0")==7;}),"healthy peer not current");
            Check(f.db->MultiDelete({HSKey(6)},MaxTimeout),"compact version six");
            Save(out/"compacted.json",true);
        }
    }
    if(wi!=0 && (crashPub || reply)) {
        HSAwaitFile(out/"before-retry.json");
        auto visible=Read(out/"before-retry.json").at("version").get<uint64_t>();
        HSWithin([&]{return HSCounter(*f.db,"hs/c/"+std::to_string(wi)+"/0")==visible;});
        Save(role/"uncertain.json",HSState(f,wi,heads));
    }
    HSAwaitFile(out/"operation.json");
    if(wi==1 && (readFail || kind=="apply_six_failure")) {
        HSAwaitFile(out/"suffix-fault.json");
        // After the failed attempt: next retry blocked OR bad cursor advance.
        // Do not sample while the first call is merely about to fail.
        HSWithin([&]{return fs::exists(out/"retry-pending.json") ||
                            HSCounter(*f.db,"hs/c/1/0")>5;});
        Save(out/"blocked.json",HSState(f,wi,heads));
        Save(out/"retry-allowed.json",true);
    }
    const auto target=std::max<uint64_t>(count,HSCounter(*f.db,"hs/v/0"));
    HSWithin([&]{return HSCounter(*f.db,"hs/c/"+std::to_string(wi)+"/0")>=target;});
    if(wi==1 && checkpoint && !reopened) {
        Save(role/"precrash.json",HSState(f,wi,heads));
        if(kind=="checkpoint_crash")
            HSCrashPause(f,out,"storage.checkpoint.after",[&]{f.index->Checkpoint();});
        Save(out/"kill-ready.json",{{"point","after-seven"},{"version",HSCounter(*f.db,"hs/v/0")}});
        std::promise<void>().get_future().wait();
    }
    if(reopened && checkpoint) {
        // A separately persisted cursor can already equal target. Give the
        // ordinary periodic reconciler a chance even in that case.
        HSWithin([&]{return !f.index->ContainSample(heads[6],1);});
        // Verify that the reopened native index can actually answer a query;
        // membership and replay order remain separate requirements.
        std::ifstream in("/data/base.fbin",std::ios::binary);
        in.exceptions(std::ios::badbit|std::ios::failbit);
        std::vector<float> vector(kSiftDimension);
        in.seekg(2*sizeof(int32_t));
        in.read(reinterpret_cast<char*>(vector.data()),kSiftDimension*sizeof(float));
        COMMON::QueryResultSet<float> q(vector.data(),10,false,false);
        auto ec=f.index->SearchIndex(q);
        Save(role/"reopen-query.json",{{"success",ec==ErrorCode::Success},{"vid",q.GetResult(0)->VID}});
    }
    if(wi==1 && (duplicate || reverse)) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        worker.DumpHeadSyncStats("H2-receiver");
    }
    Json applied=Json::array();
    for(const auto& e:Faults().Events())
        if(e.point=="insert.sync.applied-delete" || e.point=="insert.sync.applied-add")
            applied.push_back(e.subject);
    auto after=HSState(f,wi,heads);
    after["applied"]=applied;
    Save(role/"sync-after.json",after);
}

#include "SiftHeadSyncInstall.inc"

void SiftHeadSyncWorker(const std::string& pd,const std::string& prefix,const fs::path& out,
                        const std::string& kind,int wi) {
    SiftInsertNamespace(pd,prefix);
    auto root=SiftIndexRoot(),role=out/("worker-"+std::to_string(wi));
    fs::create_directories(role);
    const bool recovery=wi==1 && HSCheckpoint(kind) && fs::exists(out/"killed.json");
    std::shared_ptr<VectorIndex> index;
    auto ec=VectorIndex::LoadIndex((root/"index").string(),index);
    if(recovery && ec!=ErrorCode::Success) {
        Save(role/"reopen.json",{{"load_code",int(ec)}});
        Save(role/"done.json",true);
        std::_Exit(0);
    }
    Check(ec,"load SIFT worker index");
    Fixture f(index,root);
    Require(index->GetFeatureDim()==kSiftDimension && f.index->GetOptions()->m_vectorSize==kSiftInsertBaseCount,
            "not a cold 900k SIFT index");
    if(wi==1 && (kind=="read_six_failure" || kind=="apply_six_failure" || kind=="compacted_gap"))
        f.extra->SetPostingIOForTest(std::make_shared<HSSuffixIO>(pd,prefix,out,kind));
    const bool install=kind=="snapshot_install_crash";
    if(install && wi==1) {
        if(fs::exists(out/"killed.json")) HSInstallState(f,wi,out,"normal-reopen");
        f.extra->SetPostingIOForTest(std::make_shared<HSInstallIO>(pd,prefix,out));
    }
    if(recovery) Save(role/"reopen.json",HSState(f,wi,Read(out/"subjects.json").get<std::vector<SizeType>>()));
    WorkerNode worker;
    Require(worker.Initialize(f.db,wi,kSiftDispatcher,kSiftWorkers,{"tikv:20160"}),"HeadSync worker init");
    f.index->SetWorker(&worker);
    HSAwaitFile(out/"driver-listening.json");
    Require(worker.Start(),"HeadSync worker start");
    const bool replacing=fs::exists(out/"killed.json");
    // The existing dispatcher may keep a stale outbound connection to the
    // killed worker. Don't repair it, fabricate an ACK, or throw away TiKV
    // replay observations merely because re-registration didn't finish.
    const bool received=worker.WaitForRing(replacing?15:180);
    auto ring=worker.GetHashRing();
    int nodes=received && ring?ring->NodeCount():0;
    if(!replacing) Require(nodes==3,"initial HeadSync ring");
    Save(role/(replacing?"reopened-network.json":"ready.json"),
         {{"worker",wi},{"scenario",kind},{"ring_nodes",nodes}});
    HSAwaitFile(out/"ring-ready.json");
    if(install) HSInstallTask(f,worker,wi,out,replacing && wi==1);
    else SiftHeadSyncTask(f,worker,wi,out,kind);
    f.Idle(); Save(role/"done.json",true);
    HSAwaitFile(out/"driver.json"); std::fflush(nullptr); std::_Exit(0);
}

void SiftHeadSyncInspect(const std::string& pd,const std::string& prefix,const fs::path& out) {
    SiftInsertNamespace(pd,prefix);
    if(fs::exists(out/"worker-1"/"installed-seven.json")) {
        auto root=SiftIndexRoot();
        std::shared_ptr<VectorIndex> index;
        Check(VectorIndex::LoadIndex((root/"index").string(),index),"post-suffix ordinary LoadIndex");
        Fixture f(index,root);
        HSInstallState(f,1,out,"post-suffix-reopen");
    }
    TiKVIO db(pd,prefix,false,0);
    Require(db.Available(),"HeadSync inspector cannot open database");
    const auto latest=HSCounter(db,"hs/v/0");
    Require(latest<=256,"unbounded HeadSync inspection");
    Json entries=Json::array(),cursors=Json::array();
    for(uint64_t v=1;v<=latest;++v) {
        std::string raw;
        auto ec=db.Get(HSKey(v),&raw,MaxTimeout,nullptr);
        if(ec!=ErrorCode::Key_NotFound) Check(ec,"inspect published entry");
        entries.push_back(Hex(raw)); // Python decodes independently, including gaps
    }
    for(int i=0;i<3;++i) cursors.push_back(HSCounter(db,"hs/c/"+std::to_string(i)+"/0"));
    Save(out/"sync-inspection.json",{{"version",latest},{"entries",entries},{"cursors",cursors}});
}
