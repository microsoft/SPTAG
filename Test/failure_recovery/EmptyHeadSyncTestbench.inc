// Only the publisher can access the saved cold index. Every role has a
// private command/evidence directory; no replacement reads peer evidence.
void EmptyHeadSync(const std::string& role,const std::string& pd,const std::string& prefix,const fs::path& out) {
    using Native=Index<float>;
    auto root=SiftIndexRoot();
    auto db=std::make_shared<TiKVIO>(pd,prefix,false,0);
    Require(db->Available(),"open private TiKV");
    auto wait=[&](const std::string& s){HSAwaitFile(out/("allow-"+s));};
    auto raw=[&](const std::string& phase){
        Json entries=Json::array(), cursors=Json::array();
        auto version=HSCounter(*db,"hs/v/0");
        Require(version<=8,"unexpected version");
        for(uint64_t i=1;i<=version;++i){
            std::string value;
            auto ec=db->Get(HSKey(i),&value,MaxTimeout,nullptr);
            if(ec!=ErrorCode::Key_NotFound) Check(ec,"observer raw entry");
            entries.push_back(ec==ErrorCode::Key_NotFound?Json(nullptr):Json(Hex(value)));
        }
        for(int i=0;i<3;++i) cursors.push_back(HSCounter(*db,"hs/c/1/"+std::to_string(i)));
        Save(out/(phase+".json"),{{"version",version},{"entries",entries},{"cursors",cursors}});
    };
    if(role=="observer"){
        for(const auto& phase:{"before-compact","after-compact","after-kill","at-five","final"}){
            wait(phase);
            int target=std::string(phase)=="at-five"?5:std::string(phase)=="final"?8:0;
            if(target) HSWithin([&]{return HSCounter(*db,"hs/c/1/0")==uint64_t(target);});
            raw(phase);
        }
        return;
    }
    std::shared_ptr<VectorIndex> owner;
    auto dump=[&](const std::string& phase){
        auto index=dynamic_cast<Native*>(owner.get());
        Require(index && index->GetFeatureDim()==128,"not native 128D SPANN");
        auto records=index->InspectHeadsForTest();
        std::ofstream file(out/(phase+".bin"),std::ios::binary);
        file.exceptions(std::ios::badbit|std::ios::failbit);
        for(const auto& r:records){
            file.write(reinterpret_cast<const char*>(&r.localID),4);
            file.write(reinterpret_cast<const char*>(&r.globalID),4);
            file.put(r.alive?1:0);
            Require(r.vector.size()==512,"wrong dimension in native heads");
            file.write(r.vector.data(),512);
        }
        file.close();
        Json cut=Json::object();
        for(auto c:index->LoadedHeadCut()) cut[std::to_string(c.first)]=c.second;
        Save(out/(phase+".json"),{{"slots",records.size()},{"cut",cut}});
    };
    if(role=="caller"){
        SiftInsertNamespace(pd,prefix);
        Require(Native::PublishDistributedBase((root/"index").string(),pd,prefix,3),"publish native shared base");
        Check(VectorIndex::LoadIndex((root/"index").string(),owner),"load publisher origin");
        dump("cold");
        auto index=dynamic_cast<Native*>(owner.get());
        std::vector<SizeType> subjects;
        for(const auto& r:index->InspectHeadsForTest()){
            if(r.alive) subjects.push_back(r.globalID);
            if(subjects.size()==8) break;
        }
        Require(subjects.size()==8,"not enough live subjects");
        Save(out/"subjects.json",subjects);
        Distributed::HeadSyncLog writer(db,0);
        auto append=[&](int from,int to){
            auto entries=HSEntries(subjects,"empty",from,to);
            Require(writer.Append(0,entries)==uint64_t(to),"publish HeadSync batch");
            Save(out/("published-"+std::to_string(to)+".json"),to);
        };
        append(0,5);
        wait("compact");
        std::vector<std::string> keys;
        for(int v=1;v<=5;++v) keys.push_back(HSKey(v));
        Check(db->MultiDelete(keys,MaxTimeout),"compact prefix in TiKV");
        Save(out/"compacted.json",true);
        wait("suffix"); append(5,8);
        wait("done"); return;
    }
    auto open=[&](){return Native::OpenDistributedBase(root.string(),pd,prefix,owner);};
    if(role=="interrupted"){
        Require(fs::is_empty(root),"first host disk is not empty");
        auto rule=Faults().ArmScoped({"headsync.snapshot-staged",5,1,Action::Pause});
        auto call=std::async(std::launch::async,[&]{return rule.Track(open);});
        Require(rule.WaitForPausedOrFinished()==WaitResult::Paused,"open never staged generation five");
        Save(out/"staged.json",{{"version",5}});
        call.get(); throw std::runtime_error("paused installer returned");
    }
    Require(role=="resume" || role=="reopen","invalid empty install role");
    if(role=="resume") Require(fs::is_empty(root),"second host disk is not empty");
    Require(open(),"normal OpenDistributedBase failed");
    dump("opened");
    if(role=="reopen") return;
    Fixture f(owner,root);
    WorkerNode worker;
    Require(worker.Initialize(f.db,1,kSiftDispatcher,kSiftWorkers,{"tikv:20160"}),"worker init");
    f.index->SetWorker(&worker);
    wait("sample");
    dump("applied");
    std::array<float,128> vector{};
    COMMON::QueryResultSet<float> q(vector.data(),10,false,false);
    auto ec=owner->SearchIndex(q);
    Save(out/"query.json",{{"code",int(ec)},{"vid",q.GetResult(0)->VID}});
    std::fflush(nullptr); std::_Exit(0);
}
