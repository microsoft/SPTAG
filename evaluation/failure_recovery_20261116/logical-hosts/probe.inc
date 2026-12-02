// Append to the private FailureRecoveryCases translation unit, renaming its main.
#include "inc/SPANNFailureObserver.h"
namespace {
constexpr DimensionType kDimension = 8;
constexpr SizeType kBaseCount = 512;
constexpr size_t kRecordSize = sizeof(SizeType) + 1 + kDimension * sizeof(float);

struct LogicalFixture : Fixture {
    LogicalFixture(const std::string& pd, const std::string& prefix, const fs::path& root, bool maintenance = false)
        : Fixture(Open(pd, prefix, root, maintenance), root) {}

    static std::shared_ptr<VectorIndex> Open(const std::string& pd, const std::string& prefix,
                                             const fs::path& root, bool maintenance) {
        std::shared_ptr<VectorIndex> owner;
        fs::create_directories(root);
        fs::create_directories(root / "checkpoint");
        auto indexPath = (root / "index").string();
        if (fs::exists(root / "index" / "indexloader.ini")) {
            Check(VectorIndex::LoadIndex(indexPath, owner), "LoadIndex");
        } else {
            owner = VectorIndex::CreateInstance(IndexAlgoType::SPANN, VectorValueType::Float);
            Require(bool(owner), "CreateInstance");
            auto set = [&](const char* section, const char* key, std::string value) {
                Check(owner->SetParameter(key, value.c_str(), section), key);
            };
            set("Base", "IndexDirectory", indexPath);
            set("Base", "ValueType", "Float");
            set("Base", "Dim", std::to_string(kDimension));
            set("Base", "DistCalcMethod", "L2");
            set("SelectHead", "isExecute", "true");
            set("SelectHead", "SelectHeadType", "BKT");
            set("SelectHead", "Ratio", "0.1");
            set("SelectHead", "NumberOfThreads", "2");
            set("BuildHead", "isExecute", "true");
            set("BuildHead", "NumberOfThreads", "2");
            set("BuildSSDIndex", "isExecute", "true");
            set("BuildSSDIndex", "BuildSsdIndex", "true");
            set("BuildSSDIndex", "Storage", "TIKVIO");
            set("BuildSSDIndex", "TiKVPDAddresses", pd);
            set("BuildSSDIndex", "TiKVKeyPrefix", prefix);
            set("BuildSSDIndex", "NumberOfThreads", "2");
            set("BuildSSDIndex", "TmpDir", (root / "tmp").string());
            set("BuildSSDIndex", "Update", "true");
            set("BuildSSDIndex", "AppendThreadNum", "1");
            set("BuildSSDIndex", "ReassignThreadNum", "0");
            set("BuildSSDIndex", "ReplicaCount", "2");
            set("BuildSSDIndex", "InternalResultNum", "16");
            set("BuildSSDIndex", "SearchInternalResultNum", "16");
            set("BuildSSDIndex", "PostingPageLimit", "1");
            set("BuildSSDIndex", "BufferLength", "1");
            set("BuildSSDIndex", "InPlace", "true");
            set("BuildSSDIndex", "AsyncMergeInSearch", "false");
            if (maintenance) {
                set("BuildSSDIndex", "MergeThreshold", "32");
                set("BuildSSDIndex", "DisableReassign", "true");
            }
            set("BuildSSDIndex", "UseMultiChunkPosting", "false");
            set("BuildSSDIndex", "EnableWAL", "false");
            set("BuildSSDIndex", "PersistentBufferPath", (root / "checkpoint").string());
            ByteArray data = ByteArray::Alloc(kBaseCount * kDimension * sizeof(float));
            std::mt19937 rng(1701);
            auto* values = reinterpret_cast<float*>(data.Data());
            for (size_t i = 0; i < kBaseCount * kDimension; ++i)
                values[i] = static_cast<float>(rng() % 10000) / 1000.0f;
            auto vectors = std::make_shared<BasicVectorSet>(
                data, VectorValueType::Float, kDimension, kBaseCount);
            auto metadata = std::make_shared<MemMetadataSet>(1024, 4096, 32);
            for (SizeType i = 0; i < kBaseCount; ++i) {
                std::string text = "base-" + std::to_string(i);
                metadata->Add(ByteArray(reinterpret_cast<std::uint8_t*>(text.data()), text.size(), false));
            }
            Check(owner->BuildIndex(vectors, metadata, true, false, false), "BuildIndex");
            Check(owner->SaveIndex(indexPath), "SaveIndex seed");
        }
        return owner;
    }

    std::string Record(SizeType vid, float value) {
        extra->ResetIndex(vid);
        std::vector<float> vector(kDimension, value);
        std::string record(kRecordSize, '\0');
        extra->Serialize(record.data(), vid, extra->InspectVersionForTest(vid), vector.data());
        return record;
    }

    Json Inspect(const char* boundary) {
        return ObserveSPANN(*index, *extra, *db, kDimension, boundary, true);
    }

};

void SeedTwoLobeSplit(LogicalFixture& fixture, SizeType source, std::function<bool(SizeType)> eligible) {
    // Two well-separated groups; each child fits on one page. No cascade
    // writer races the crash snapshot and the old centroid is not retained.
    std::string posting;
    SizeType vid = kBaseCount;
    const int count = fixture.extra->PostingSizeLimitForTest() + 2;
    for (int i = 0; i < count; ++i) {
        while (!eligible(vid)) ++vid;
        posting += fixture.Record(vid++, (i % 2 ? 8000.f : -8000.f) + i * .01f);
    }
    std::unordered_map<SizeType, std::string> appends{{source, posting}};
    Check(fixture.extra->BatchAppend(&fixture.workspace, appends, "StructuralSeed", false, true),
          "seed two-cluster split");
}

template <class Operation, class AtPause>
ErrorCode StructuralPaused(const char* point, SizeType subject, Operation operation, AtPause atPause) {
    auto rule = Faults().ArmScoped({point, subject, 1, Action::Pause});
    auto worker = std::async(std::launch::async, [&] { return rule.Track(operation); });
    try {
        if (rule.WaitForPausedOrFinished() != WaitResult::Paused) {
            worker.get(); // propagate an exception in the selected operation
            throw std::runtime_error(std::string("selected operation missed ") + point);
        }
        const auto events = Faults().Events();
        const auto hit = std::find_if(events.rbegin(), events.rend(), [&](const Event& e) {
            return e.injected && e.point == point;
        });
        Require(hit != events.rend(), "missing selected structural event");
        atPause(static_cast<SizeType>(hit->subject));
        rule.Resume();
    } catch (...) {
        rule.Cancel(); // std::async future destruction below can now join
        throw;
    }
    return worker.get();
}

SizeType InsertMergeSource(LogicalFixture& fixture, WorkerNode& worker) {
    auto baseline = fixture.Inspect("producer-selection");
    for (const auto& head : fixture.index->InspectHeadsForTest()) {
        if (!head.alive || !worker.GetOwner(head.globalID).isLocal) continue;
        auto eligible = [&](SizeType id) {
            const auto& records = baseline.at("postings").at(std::to_string(id));
            return records.size() <= 30 && std::any_of(records.begin(), records.end(),
                [&](const Json& r) { return r.at("vid") == id; });
        };
        if (!eligible(head.globalID)) continue;
        std::vector<float> center(kDimension);
        std::memcpy(center.data(), head.vector.data(), kDimension * sizeof(float));
        COMMON::QueryResultSet<float> neighbors(center.data(), 16, false, false);
        Check(fixture.index->SearchHeadIndex(neighbors, 1, &fixture.workspace), "structural producer neighbors");
        auto neighbor = neighbors.GetResult(1)->VID;
        if (neighbor < 0 || !worker.GetOwner(neighbor).isLocal || !eligible(neighbor)) continue;
        return head.globalID;
    }
    throw std::runtime_error("no small same-owner structural source and neighbor on the live ring");
}

// Fill a real posting through ordinary AddIndex, VID allocation and RNG routing.
// Two separated lobes outside a hull head both route to that head. Other
// allocated IDs go to real, lightly loaded local heads. Ownership is never
// changed. SplitAsync (not the fixture) elects and publishes the child heads.
struct InsertSplitWorkload {
    SizeType source = -1;
    std::vector<float> vectors;
    std::vector<SizeType> expected;
};

InsertSplitWorkload PlanInsertSplit(LogicalFixture& fixture, WorkerNode& worker, bool remoteChildren) {
    auto heads = fixture.index->InspectHeadsForTest();
    auto baseline = fixture.Inspect("before-producer-workload");
    auto coords = [](const auto& head) {
        std::vector<float> v(kDimension);
        std::memcpy(v.data(), head.vector.data(), kDimension * sizeof(float));
        return v;
    };
    auto nearest = [&](std::vector<float>& v) {
        COMMON::QueryResultSet<float> q(v.data(), 16, false, false);
        Check(fixture.index->SearchHeadIndex(q, 1, &fixture.workspace), "split workload route");
        return q.GetResult(0)->VID;
    };
    const auto begin = fixture.index->GetOptions()->m_vectorSize;
    for (const auto& head : heads) {
        if (!head.alive || !worker.GetOwner(head.globalID).isLocal ||
            baseline["postings"].at(std::to_string(head.globalID)).size() > 25) continue;
        auto center = coords(head);
        for (int axis = 0; axis < kDimension; ++axis) for (float sign : {-1.f, 1.f}) {
            auto a = center, b = center;
            a[axis] += sign * 512.f;
            b[axis] += sign * 2048.f;
            if (nearest(a) != head.globalID || nearest(b) != head.globalID) continue;
            std::vector<std::vector<float>> filler;
            for (const auto& h : heads) {
                if (!h.alive || h.globalID == head.globalID || !worker.GetOwner(h.globalID).isLocal ||
                    baseline["postings"].at(std::to_string(h.globalID)).size() > 25) continue;
                auto v = coords(h);
                if (nearest(v) == h.globalID) filler.push_back(std::move(v));
            }
            Require(filler.size() >= 4, "insufficient local filler heads for split workload");
            InsertSplitWorkload work;
            work.source = head.globalID;
            size_t fillers = 0;
            const int count = fixture.extra->PostingSizeLimitForTest() + 2;
            for (int n = 0; n < count;) {
                auto vid = fixture.extra->AllocateGlobalVID(begin + static_cast<SizeType>(work.expected.size()));
                work.expected.push_back(vid);
                const bool onSource = worker.GetOwner(vid).isLocal != remoteChildren;
                const auto& vector = onSource ? (n++ % 2 ? a : b) : filler[(fillers++) % filler.size()];
                work.vectors.insert(work.vectors.end(), vector.begin(), vector.end());
                Require(fillers <= filler.size() * 50, "filler postings would also split");
            }
            return work;
        }
    }
    throw std::runtime_error("no local hull head reached by both split workload lobes");
}

void RunInsertSplit(LogicalFixture& fixture, const InsertSplitWorkload& work) {
    Hit("insert.producer.split", work.source);
    std::vector<SizeType> allocated(work.expected.size(), -1);
    Check(fixture.index->AddIndex(work.vectors.data(), static_cast<SizeType>(allocated.size()), kDimension,
                                  nullptr, false, true, allocated.data()), "split-producing AddIndex");
    Require(allocated == work.expected, "split workload allocation differed from planned input");
    while (!fixture.index->AllFinished()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const auto events = Faults().Events();
    Require(std::any_of(events.begin(), events.end(), [&](const Event& e) {
        return e.point == "split.job-succeeded" && e.subject == work.source;
    }), "AddIndex did not complete a real split on the planned source");
}

SizeType InsertPausedHead(const RuleHandle& gate, const char* point) {
    Require(gate.WaitForPausedOrFinished() == WaitResult::Paused, "missing real HeadSync boundary");
    for (const auto& event : Faults().Events())
        if (event.injected && event.point == point) return static_cast<SizeType>(event.subject);
    throw std::runtime_error("missing injected HeadSync subject");
}

const fs::path bus("/bus");
const fs::path disk("/disk");
void signalFile(std::string name, Json value=true) { Save(bus/name,value); }
void awaitFile(std::string name) {
    auto until=std::chrono::steady_clock::now()+std::chrono::seconds(150);
    while(!fs::exists(bus/name)) {
        Require(std::chrono::steady_clock::now()<until,"missing "+name);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
}
void hold() { std::promise<void> idle; idle.get_future().wait(); }
void probe(std::string role,std::string scenario,std::string prefix,int phase,int count,int wi) {
    const std::string pd="pd:2379", p=std::to_string(phase);
    const bool e6=scenario=="former-owner-restart";
    const bool delayed=scenario=="peer", insert=scenario=="retry" || scenario=="reconfigure" || e6;
    const bool newRing=(scenario=="reconfigure" || e6) && phase>=2;
    std::string group=newRing?"new":(!insert && !delayed && phase>1?"g"+p:"");
    const std::pair<std::string,std::string> dispatcher{group+"dispatch","19001"};
    std::vector<std::pair<std::string,std::string>> nodes;
    for(int i=0;i<count;++i) nodes.emplace_back(group+"w"+std::to_string(i),"19000");
    if(role=="seed") { LogicalFixture f(pd,prefix,disk,true); return; }
    if(role=="observer") {
        TiKVIO db(pd,prefix,false,0);
        Require(db.Available(),"observer storage");
        for(int i=0;i<(e6?5:3);++i) {
            std::string num=std::to_string(i);
            awaitFile("scan"+num);
            std::vector<std::pair<std::string,std::string>> pairs;
            Check(db.ScanPrefix("",pairs,0),"independent raw scan");
            Json bytes=Json::object(); for(auto& kv:pairs) bytes[Hex(kv.first)]=Hex(kv.second);
            signalFile("snapshot"+num,bytes);
        }
        return;
    }
    if(role=="driver") {
        DispatcherNode d; Require(d.Initialize(dispatcher,nodes)&&d.Start(),"dispatcher start");
        if((!insert && !delayed) || (e6 && newRing)) hold();
        awaitFile("request"+p);
        if(phase==2 && !newRing) {
            for(int i=1;i<=count;++i) Require(d.GetPeerConnection(i)!=Socket::c_invalidConnectionID,"replacement forward socket");
        } else Wait([&]{return d.AllWorkersAcked();},"registered cohort");
        auto id=d.BroadcastDispatchCommand(DispatchCommand::Type::Insert,phase);
        auto times=d.WaitForAllResults(id,20);
        signalFile("completed"+p,{{"id",id},{"times",times},{"ring",d.GetHashRing()->GetNodes()},
                                  {"acked",d.AllWorkersAcked()}});
        if(phase==1) Require(times.size()==size_t(count),"first dispatch incomplete");
        // First dispatcher is killed in the reply path, AFTER public completion.
        if(insert && phase==1) hold();
        signalFile("reply"+p,{{"id",id},{"success",times.size()==size_t(count)}});
        hold();
    }
    WorkerNode w;
    RuleHandle cleanup;
    if(!insert && !delayed && phase==2 && wi==1)
        cleanup=Faults().ArmIsolated({"storage.delete.before",-1,1,Action::Pause});
    LogicalFixture f(pd,prefix,disk);
    f.index->GetOptions()->m_replicaCount=1;
    Require(w.Initialize(f.db,wi,dispatcher,nodes,{"tikv:20160"}),"worker init");
    RuleHandle gate;
    if(delayed && wi==0)
        gate=Faults().ArmIsolated({"insert.sync.before-add",-1,1,Action::Pause});
    if(insert && phase==1 && wi==1) {
        gate=Faults().ArmScoped({"remote.before-apply",-1,1,Action::Pause});
        w.SetBatchTaskForTest([&](std::function<void()> run){gate.Track(std::move(run));});
    }
    if(e6 && phase==3)
        signalFile("restart-loading",{{"worker",wi},{"wal",SiftInsertWal(f.db)}});
    f.index->SetWorker(&w);
    w.SetBatchAppendWalPendingItemsCap(8);
    w.SetDispatchCallback([&](const DispatchCommand& cmd){
        return SPFreshTest::ExecuteWorkerInsert(cmd,[&]{
            if(wi!=(delayed?1:0)) return;
            auto input=Read(bus/("request"+std::to_string(cmd.m_round)));
            auto vec=input.at("vector").get<std::vector<float>>();
            SizeType id=-1;
            Check(f.index->AddIndex(vec.data(),1,kDimension,nullptr,false,true,&id),"AddIndex");
            Check(w.FlushRemoteAppends(),"flush");
            signalFile("allocated"+std::to_string(cmd.m_round),{{"vid",id},{"head",input["head"]},
                     {"owner",w.GetOwner(input["head"].get<SizeType>()).nodeIndex}});
        });
    });
    Require(w.Start() && w.WaitForRing(30),"worker start");
    Distributed::HeadSyncLog log(f.db,wi);
    auto query=[&](std::string cut) {
        auto input=Read(bus/"input"); auto vec=input.at("vector").get<std::vector<float>>();
        auto vid=Read(bus/"allocated1").at("vid").get<SizeType>();
        COMMON::QueryResultSet<float> q(vec.data(),16,false,false);
        Check(f.index->SearchHeadIndex(q,1,&f.workspace),"client head query");
        Json routes=Json::array(), found=Json::array();
        bool reachable=false;
        // SearchDiskIndex consumes the candidate list, not just its first head.
        // Check each routed posting rather than requiring a particular top-K rank.
        for(int i=0;i<q.GetResultNum();++i) {
            auto h=q.GetResult(i)->VID; if(h<0) continue;
            routes.push_back(h);
            std::string bytes;
            auto ec=f.db->Get(f.extra->DBKey(h),&bytes,MaxTimeout,nullptr);
            Require(ec==ErrorCode::Success || ec==ErrorCode::Key_NotFound,"route read");
            for(size_t j=0;j+kRecordSize<=bytes.size();j+=kRecordSize) {
                SizeType id; std::memcpy(&id,bytes.data()+j,sizeof(id));
                if(id==vid && !f.extra->InspectDeletedForTest(id) &&
                   uint8_t(bytes[j+sizeof(id)])==f.extra->InspectVersionForTest(id) &&
                   !std::memcmp(bytes.data()+j+sizeof(id)+1,vec.data(),sizeof(float)*kDimension)) {
                    reachable=true; found.push_back(h);
                }
            }
        }
        COMMON::QueryResultSet<float> full(vec.data(),16,false,false);
        Check(f.index->SearchIndex(full),"full-client-search");
        signalFile(cut+std::to_string(wi),{{"routes",routes},{"matching_heads",found},{"reachable",reachable},{"cursor",log.LoadCursor(1)},
            {"child_present",f.index->ContainSample(input["head"].get<SizeType>(),1)}});
    };
    auto input=[&](SizeType h,const std::string& raw){
        Require(raw.size()==kDimension*sizeof(float),"child vector size");
        std::vector<float> v(kDimension); std::memcpy(v.data(),raw.data(),sizeof(float)*kDimension);
        v[0]+=0.0001f;
        std::vector<BasicResult> selected(1); int n=0;
        if(!f.extra->RNGSelection(&f.workspace,selected,v.data(),n) || n!=1 || selected[0].VID!=h)
            return false;
        signalFile("input",{{"vector",v},{"head",h},{"key",f.extra->DBKey(h)},
                            {"payload",Hex(std::string((char*)v.data(),sizeof(float)*kDimension))}});
        return true;
    };
    signalFile("ready"+p+"-"+std::to_string(wi));
    if(delayed) {
        if(wi==1) {
            awaitFile("ready1-0");
            auto work=PlanInsertSplit(f,w,false);
            RunInsertSplit(f,work);
            auto latest=log.GetLatestVersion(1);
            for(auto& e:log.ReadSince(1,0,latest)) if(e.entry.op==HeadSyncEntry::Op::Add &&
                e.entry.headVID!=work.source && f.index->ContainSample(e.entry.headVID,1)) {
                bool selected=input(e.entry.headVID,e.entry.headVector);
                std::string bytes;
                Check(f.db->Get(f.extra->DBKey(e.entry.headVID),&bytes,MaxTimeout,nullptr),"child posting");
                for(size_t j=0;!selected && j+kRecordSize<=bytes.size();j+=kRecordSize)
                    selected=input(e.entry.headVID,bytes.substr(j+sizeof(SizeType)+1,sizeof(float)*kDimension));
                if(selected) {
                    signalFile("publication",{{"version",e.version},{"source",work.source},{"latest",latest}}); break;
                }
            }
            Require(fs::exists(bus/"publication"),"neither published child reachable for candidate probes");
        } else {
            auto h=InsertPausedHead(gate,"insert.sync.before-add");
            signalFile("paused",{{"head",h}});
        }
        awaitFile("read-ack"+std::to_string(wi)); query("ack-query");
        awaitFile("release");
        if(wi==0) {
            gate.Resume();
            auto latest=Read(bus/"publication").at("latest").get<uint64_t>();
            Wait([&]{return log.LoadCursor(1)>=latest;},"peer replay");
        }
        awaitFile("read-final"+std::to_string(wi)); query("final-query");
    } else if(insert) {
        if(phase==1 && wi==0) {
            ConsistentHashRing next(150); for(int i=1;i<=3;i++)next.AddNode(i);
            for(auto& h:f.index->InspectHeadsForTest()) if(h.alive && !w.GetOwner(h.globalID).isLocal &&
                ((scenario!="reconfigure" && !e6) || next.GetOwner(h.globalID)==3) && input(h.globalID,h.vector)) break;
            Require(fs::exists(bus/"input"),"no input reached requested owner");
        }
        if(phase==1 && wi==1) {
            Require(gate.WaitForPausedOrFinished()==WaitResult::Paused,"old chunk missing");
            signalFile("paused",{{"wal",SiftInsertWal(f.db)}});
            awaitFile("release"); gate.Resume(); f.Idle(); signalFile("drained");
        }
        if(e6 && phase==2 && wi==2) {
            awaitFile("activate");
            auto req=Read(bus/"activate");
            auto h=req.at("head").get<SizeType>();
            auto v=req.at("vector").get<std::vector<float>>();
            std::vector<BasicResult> selected(1); int n=0;
            Require(w.GetHashRing()->NodeCount()==3 && w.GetOwner(h).isLocal &&
                f.extra->RNGSelection(&f.workspace,selected,v.data(),n) && n==1 && selected[0].VID==h,
                "replacement not serving intended posting");
            SizeType id=-1;
            Check(f.index->AddIndex(v.data(),1,kDimension,nullptr,false,true,&id),"B AddIndex");
            Check(w.FlushRemoteAppends(),"B flush");
            f.Idle();
            signalFile("activated",{{"vid",id},{"owner",w.GetOwner(h).nodeIndex},{"head",h},
                {"payload",Hex(std::string((char*)v.data(),sizeof(float)*kDimension))},
                {"ring",w.GetHashRing()->GetNodes()}});
        }
        if(e6 && phase==3) {
            f.Idle();
            auto h=Read(bus/"input").at("head").get<SizeType>();
            signalFile("restart-finished",{{"owner",w.GetOwner(h).nodeIndex},{"ring",w.GetHashRing()->GetNodes()},
                {"wal",SiftInsertWal(f.db)}});
        }
    } else if(wi==1) {
        if(phase==1) {
            awaitFile("request1");
            const bool split=scenario.find("split")==0, pre=scenario.find("pre")!=std::string::npos;
            auto h=InsertMergeSource(f,w);
            if(split) SeedTwoLobeSplit(f,h,[&](SizeType id){return w.GetOwner(id).isLocal;});
            signalFile("before",f.Inspect("before-operation"));
            const char* point=split?(pre?"split.children-written":"insert.split-parent-deleted"):
                                    (pre?"merge.before-loser-cleanup":"merge.loser-deleted");
            auto cut=[&](SizeType subject){
                signalFile("cut",{{"source",h},{"subject",subject},{"point",point},{"key",f.extra->DBKey(subject)},
                                  {"published",log.GetLatestVersion(1)}}); hold();
            };
            if(split) StructuralPaused(point,-1,[&]{return f.extra->Split(&f.workspace,h);},cut);
            else {
                auto job=Faults().ArmScoped({point,-1,1,Action::Pause});
                f.extra->m_mergeTaskForTest=[&](SizeType id,std::function<ErrorCode()> run) {
                    return id==h?job.Track(run):run();
                };
                f.extra->MergeAsync(h);
                cut(InsertPausedHead(job,point));
            }
        } else {
            // No mutation by the test. Cold local routing seed + shared TiKV,
            // normal SetWorker/startup recovery only.
            f.Idle();
            std::this_thread::sleep_for(std::chrono::seconds(6));
            signalFile("reopened"+p,f.Inspect("after-normal-recovery"));
        }
    }
    hold();
}
}
int main(int argc,char** argv) {
    try {
        Require(argc==7,"probe ROLE CASE PREFIX PHASE COUNT WORKER");
        EventsTo(disk/"events.jsonl");
        probe(argv[1],argv[2],argv[3],std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]));
        std::_Exit(0);
    } catch(const std::exception& e){ std::cerr<<"HARNESS_ERROR: "<<e.what()<<std::endl; return 2; }
}
