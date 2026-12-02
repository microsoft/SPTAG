// Read-only evidence at a quiescent boundary. Include every slot, not just
// the eight selected subjects: partial installs can corrupt untouched heads.
void HSInstallState(Fixture& f,int wi,const fs::path& out,const std::string& phase) {
    auto stem=out/("worker-"+std::to_string(wi))/phase;
    auto heads=Read(out/"subjects.json").get<std::vector<SizeType>>();
    auto records=f.index->InspectHeadsForTest();
    std::ofstream file(stem.string()+".bin",std::ios::binary);
    file.exceptions(std::ios::badbit|std::ios::failbit);
    for(const auto& r:records) {
        file.write(reinterpret_cast<const char*>(&r.localID),sizeof(r.localID));
        file.write(reinterpret_cast<const char*>(&r.globalID),sizeof(r.globalID));
        file.put(r.alive?1:0);
        Require(r.vector.size()==512,"H4 expected 128 floats");
        file.write(r.vector.data(),r.vector.size());
    }
    file.close();
    auto state=HSState(f,wi,heads);
    state["slots"]=records.size();
    if(wi==1 && phase!="cold") {
        std::ifstream pointer(fs::path(f.index->GetOptions()->m_persistentBufferPath)/"headsync"/"CURRENT");
        std::string generation;
        if(std::getline(pointer,generation)) state["active_generation"]=generation;
    }
    Save(stem.string()+".json",state);
}

class HSInstallIO : public TiKVIO {
    fs::path out;
    bool restart, first5=true, first7=true;
public:
    HSInstallIO(const std::string& pd,const std::string& prefix,const fs::path& o)
        : TiKVIO(pd,prefix,false,0),out(o),restart(fs::exists(o/"killed.json")) {}
    ErrorCode MultiGet(const std::vector<std::string>& keys,std::vector<std::string>* values,
            const std::chrono::microseconds& t,std::vector<Helper::AsyncReadRequest>* r) override {
        int v=0;
        if(first5 && !restart && keys==std::vector<std::string>{HSKey(1),HSKey(2),HSKey(3),HSKey(4),HSKey(5)})
            {v=5;first5=false;}
        if(first7 && keys==std::vector<std::string>{HSKey(6),HSKey(7)}) {v=7;first7=false;}
        if(!v) return TiKVIO::MultiGet(keys,values,t,r);
        auto tag=std::to_string(v);
        if(!restart) {
            Save(out/("reading-"+tag+".json"),true);
            HSAwaitFile(out/("compacted-"+tag+".json"));
        }
        auto ec=TiKVIO::MultiGet(keys,values,t,r);
        Require(ec==ErrorCode::Success && values->size()==keys.size() && values->front().empty()
                && !values->back().empty(),"H4 gap not observed in real read");
        Save(out/((restart?"reopened-gap-":"observed-gap-")+tag+".json"),
             {{"first_missing",v==5?1:6},{"last_retained",v},{"last_bytes",Hex(values->back())}});
        return ec;
    }
};

void HSInstallTask(Fixture& f,WorkerNode& worker,int wi,const fs::path& out,bool reopened) {
    const std::string kind="snapshot_install_crash";
    const auto role=out/("worker-"+std::to_string(wi));
    if(wi==0) HSSelect(f,worker,out,kind,8);
    HSAwaitFile(out/"subjects.json");
    const auto heads=Read(out/"subjects.json").get<std::vector<SizeType>>();
    Distributed::HeadSyncLog writer(f.db,wi);
    auto all=[&](const std::string& phase) {
        for(int i=0;i<3;++i) HSAwaitFile(out/("worker-"+std::to_string(i))/(phase+".json"));
    };
    auto append=[&](int from,int to) {
        auto entries=HSEntries(heads,kind,from,to);
        Require(writer.Append(0,entries)==uint64_t(to),"H4 append");
    };
    auto at=[&](int node,int v) {return HSCounter(*f.db,"hs/c/"+std::to_string(node)+"/0")==uint64_t(v);};
    auto compact=[&](int v,int missing) {
        auto tag=std::to_string(v);
        HSAwaitFile(out/("reading-"+tag+".json"));
        SiftWait([&]{return at(0,v) && at(2,v);},"healthy peers at publication");
        std::string before;
        Check(f.db->Get(HSKey(missing),&before,MaxTimeout,nullptr),"inspect retained log entry");
        Check(f.db->MultiDelete({HSKey(missing)},MaxTimeout),"compact log entry");
        Save(out/("compacted-"+tag+".json"),{{"removed",missing},{"before",Hex(before)},{"healthy_cursor",v}});
    };
    if(!reopened) {
        HSInstallState(f,wi,out,"cold");
        all("cold");
        if(wi==0) {append(0,5);compact(5,1);}
        SiftWait([&]{return at(wi,5);},"complete base five");
        HSInstallState(f,wi,out,"installed-five");
        all("installed-five");
        if(wi==1) {
            auto cut=Faults().ArmIsolated({"headsync.snapshot-staged",7,1,Action::Pause});
            Save(out/"armed.json",true);
            Require(cut.WaitForPausedOrFinished()==WaitResult::Paused,"installer not paused");
            Save(out/"kill-ready.json",{{"point","headsync.snapshot-staged"},{"version",7},
                 {"old_cursor",HSCounter(*f.db,"hs/c/1/0")}});
            std::promise<void>().get_future().wait();
        }
        if(wi==0) {HSAwaitFile(out/"armed.json");append(5,7);compact(7,6);}
    }
    SiftWait([&]{return at(wi,7);},"complete base seven");
    HSInstallState(f,wi,out,"installed-seven");
    all("installed-seven");
    if(wi==0) {append(7,8);Save(out/"operation.json",{{"scenario",kind},{"return_version",8}});}
    SiftWait([&]{return at(wi,8);},"suffix eight");
    HSInstallState(f,wi,out,"after-suffix");
    if(wi==1) {
        std::ifstream in("/data/base.fbin",std::ios::binary);
        in.exceptions(std::ios::badbit|std::ios::failbit);
        float vector[kSiftDimension];
        in.seekg(2*sizeof(int32_t));
        in.read(reinterpret_cast<char*>(vector),sizeof(vector));
        COMMON::QueryResultSet<float> q(vector,10,false,false);
        auto ec=f.index->SearchIndex(q);
        Save(role/"reopen-query.json",{{"success",ec==ErrorCode::Success},{"vid",q.GetResult(0)->VID}});
    }
}
