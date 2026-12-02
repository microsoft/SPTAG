#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ExtraDynamicSearcher.h"
#include "inc/Core/SPANN/Distributed/DispatcherNode.h"
#include "inc/SPFreshWorkerSearch.h"
#include "inc/FailureTestStorage.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace SPTAG;
using namespace SPTAG::SPANN;
using J = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
namespace {
const std::pair<std::string,std::string> driver{"driver","19001"};
const std::vector<std::pair<std::string,std::string>> workers{
    {"a","19000"},{"b","19000"},{"c","19000"}};
void check(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
void save(std::string name, J data) {
    std::ofstream out(name+".new");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << data.dump() << '\n'; out.close();
    fs::rename(name+".new",name);
}
template<class F> void until(F ready, const std::string& why) {
    auto end=Clock::now()+std::chrono::seconds(150);
    while (!ready()) {
        check(Clock::now()<end, why);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}
void gate(std::string name) { until([&]{return fs::exists(name);}, name); }
J read(std::string name) { gate(name); return J::parse(std::ifstream(name)); }
std::string receipt(int slot, unsigned round) {
    return "beat-"+std::to_string(slot)+"-"+std::to_string(round)+".json";
}

class Driver : public DispatcherNode {
public:
    Socket::ConnectionID dropPeer = Socket::c_invalidConnectionID;
    void SendPacket(Socket::ConnectionID conn, Socket::Packet&& pkt, std::function<void(bool)> cb) override {
        if (pkt.Header().m_packetType == Socket::PacketType::DispatchCommand) {
            DispatchCommand cmd;
            check(cmd.Read(pkt.Body())!=nullptr,"decode command");
            if (conn==dropPeer && cmd.m_type==DispatchCommand::Type::Heartbeat && cmd.m_round==2) {
                save("drop.json",{{"id",cmd.m_dispatchId},{"slot",1},{"round",2}});
                return; // discard only this serialized outbound packet
            }
        }
        DispatcherNode::SendPacket(conn,std::move(pkt),std::move(cb));
    }
};

void dispatch() {
    Driver d;
    check(d.Initialize(driver,workers) && d.Start(),"start dispatcher");
    until([&]{return d.AllWorkersAcked();},"ring ACKs");
    auto search=[&](unsigned round) {
        auto t=Clock::now();
        auto id=d.BroadcastDispatchCommand(DispatchCommand::Type::Search,round);
        auto begin=Clock::now();
        auto times=d.WaitForAllResults(id,3);
        save("search-"+std::to_string(round)+".json",{{"id",id},{"times",times},{"deadline",3},
             {"broadcast_sec",std::chrono::duration<double>(begin-t).count()},
             {"wait_sec",std::chrono::duration<double>(Clock::now()-begin).count()},
             {"nodes",d.GetHashRing()->GetNodes()},{"all_acked",d.AllWorkersAcked()}});
    };
    search(0);
    d.dropPeer=d.GetPeerConnection(1);
    for (unsigned round : {1u,2u}) {
        auto id=d.BroadcastDispatchCommand(DispatchCommand::Type::Heartbeat,round);
        for (int slot=1;slot<=3;++slot) if (!(slot==1 && round==2))
            check(read(receipt(slot,round)).at("id")==id,"heartbeat receipt");
    }
    save("start-lease.json",true);
    gate("lease-done.json");
    auto id=d.BroadcastDispatchCommand(DispatchCommand::Type::Heartbeat,3);
    check(read(receipt(1,3)).at("id")==id,"heartbeat restored");
    search(1);
    gate("departed.json"); // controller has verified SIGKILL exit, not merely requested it
    search(2);
    std::this_thread::sleep_for(std::chrono::seconds(5));
    search(3);
}

void worker(int slot) {
    std::shared_ptr<VectorIndex> index;
    check(VectorIndex::LoadIndex("/case/local/index",index)==ErrorCode::Success,"load saved index");
    auto* spann=dynamic_cast<Index<float>*>(index.get());
    check(spann!=nullptr,"SPANN index");
    auto extra=std::dynamic_pointer_cast<ExtraDynamicSearcher<float>>(spann->GetDiskIndex());
    check(extra!=nullptr,"posting searcher");
    auto db=extra->GetDB();
    WorkerNode w;
    check(w.Initialize(db,slot-1,driver,workers,{"tikv:20160"}),"worker init");
    spann->SetWorker(&w);
    ByteArray bytes=ByteArray::Alloc(3*8*sizeof(float));
    std::memset(bytes.Data(),0,bytes.Length());
    std::shared_ptr<VectorSet> queries=std::make_shared<BasicVectorSet>(bytes,VectorValueType::Float,8,3);
    w.SetDispatchCallback([&](const DispatchCommand& cmd) {
        if (cmd.m_type==DispatchCommand::Type::Heartbeat) {
            save(receipt(slot,cmd.m_round),{{"id",cmd.m_dispatchId},{"nodes",w.GetHashRing()->GetNodes()}});
            DispatchResult r; r.m_status=DispatchResult::Status::Success; return r;
        }
        check(cmd.m_type==DispatchCommand::Type::Search,"unexpected command");
        return SPFreshTest::ExecuteWorkerSearch<float>(cmd,slot-1,3,3,5,1,index.get(),queries,&w,
            [&](const std::vector<QueryResult>& rows,int n){
                check(n==1 && rows[0].GetResult(0)->VID>=0,"empty control search");
                save("query-"+std::to_string(slot)+"-"+std::to_string(cmd.m_round)+".json",
                     {{"id",cmd.m_dispatchId},{"top",rows[0].GetResult(0)->VID},{"nodes",w.GetHashRing()->GetNodes()}});
            });
    });
    check(w.Start() && w.WaitForRing(60),"start real worker");
    gate("start-lease.json");
    if (slot==1) { gate("finished"); return; }
    // Both clients use the same physical posting in private TiKV; the receiver
    // runs SetWorker's real lease and append callbacks. Duplicate an existing
    // serialized record so no test-only VID or grant allocator is required.
    constexpr size_t recordSize=sizeof(SizeType)+1+8*sizeof(float);
    auto get=[&](SizeType h) {
        std::string s;
        check(db->Get(extra->DBKey(h),&s,MaxTimeout,nullptr)==ErrorCode::Success,"read posting");
        return s;
    };
    SizeType head=-1;
    if (slot==2) {
        std::vector<SizeType> heads;
        check(spann->GetHeadIndexMapping(1,heads)==ErrorCode::Success,"head list");
        for (auto h:heads) if (w.GetOwner(h).nodeIndex==1) {
            auto s=get(h);
            if (s.size()>=4*recordSize && s.size()<2048 && s.size()%recordSize==0) { head=h; break; }
        }
        check(head>=0,"small live head on A");
    } else head=read("held.json").at("head").get<SizeType>();
    auto before=get(head);
    auto append=[&](uint64_t token,size_t record) {
        auto item=before.substr(record*recordSize,recordSize);
        return w.SendFencedRemoteAppend(1,0,head,nullptr,1,item,token);
    };
    if (slot==2) {
        auto token=w.SendRemoteLock(1,0,head,true);
        check(token!=0,"initial lease");
        auto ec=append(token,0);
        auto after=get(head);
        save("held.json",{{"head",head},{"owner",w.GetOwner(head).nodeIndex},{"token",token},
             {"write_ok",ec==ErrorCode::Success},{"prior_bytes",before.size()},{"after_bytes",after.size()},
             {"exact",after==before+before.substr(0,recordSize)}});
        gate("resume-stale"); // controller pauses this process before activating C
        auto prior=get(head);
        auto stale=append(token,1);
        auto unlock=w.SendRemoteLock(1,0,head,false,token);
        save("stale.json",{{"write_code",int(stale)},{"write_ok",stale==ErrorCode::Success},
             {"unlock_api",unlock},{"unchanged",get(head)==prior}});
    } else {
        gate("holder-paused.json");
        uint64_t fresh=0; int denied=0;
        until([&]{
            fresh=w.SendRemoteLock(1,0,head,true);
            if (!fresh) { ++denied; std::this_thread::sleep_for(std::chrono::milliseconds(300)); }
            return fresh!=0;
        },"replacement lease");
        auto ec=append(fresh,2);
        auto after=get(head);
        save("replacement.json",{{"head",head},{"token",fresh},{"denials",denied},
             {"write_ok",ec==ErrorCode::Success},{"exact",after==before+before.substr(2*recordSize,recordSize)}});
        gate("stale.json");
        auto again=append(fresh,3);
        auto final=get(head);
        auto release=w.SendRemoteLock(1,0,head,false,fresh);
        save("lease-done.json",{{"write_ok",again==ErrorCode::Success},{"release_api",release},
             {"exact",final==after+before.substr(3*recordSize,recordSize)},{"bytes",final.size()}});
    }
    gate("finished");
}

// Reconfigure via two real dispatcher boot configurations, not via a made-up
// transfer API. Logical slot 1 names a different endpoint after restart.
void reconfig(const std::string& role) {
    using namespace SPTAG::FailureTest;
    const bool old=role.find("old")!=std::string::npos;
    const std::string endpoint=old?"source":"target";
    const std::vector<std::pair<std::string,std::string>> one{{endpoint,"19000"}};
    if (role.find("driver")!=std::string::npos) {
        DispatcherNode d;
        check(d.Initialize(driver,one) && d.Start(),"start reconfigured dispatcher");
        until([&]{return d.AllWorkersAcked();},"new ring ACK");
        save(endpoint+"-acked.json",{{"endpoint",endpoint},{"nodes",d.GetHashRing()->GetNodes()}});
        gate("observed.json");
        std::fflush(nullptr); std::_Exit(0);
    }
    std::shared_ptr<VectorIndex> index;
    check(VectorIndex::LoadIndex("/case/local/index",index)==ErrorCode::Success,"load saved index");
    auto* spann=dynamic_cast<Index<float>*>(index.get());
    check(spann!=nullptr,"expected SPANN");
    auto extra=std::dynamic_pointer_cast<ExtraDynamicSearcher<float>>(spann->GetDiskIndex());
    check(extra!=nullptr,"expected dynamic searcher");
    auto db=extra->GetDB();
    auto get=[&](SizeType h) {
        std::string p;
        check(db->Get(extra->DBKey(h),&p,MaxTimeout,nullptr)==ErrorCode::Success,"posting read");
        return p;
    };
    constexpr size_t n=sizeof(SizeType)+1+8*sizeof(float);
    if (role=="observe") {
        gate("late.json");
        auto h=read("precut.json").at("head").get<SizeType>();
        std::ifstream in("baseline.bin",std::ios::binary);
        std::string base((std::istreambuf_iterator<char>(in)),{});
        auto final=get(h);
        save("observed.json",{{"head",h},{"base_bytes",base.size()},{"final_bytes",final.size()},
             {"pre_and_target_only",final==base+base.substr(0,n)+base.substr(n,n)},
             {"includes_stale_append",final==base+base.substr(0,n)+base.substr(n,n)+base.substr(2*n,n)}});
        return;
    }
    WorkerNode w;
    check(w.Initialize(db,0,driver,one,{"tikv:20160"}),"worker init");
    spann->SetWorker(&w);
    check(w.Start() && w.WaitForRing(60),"startup ring");
    gate(endpoint+"-acked.json");
    SizeType head=-1;
    if (old) {
        std::vector<SizeType> heads;
        check(spann->GetHeadIndexMapping(1,heads)==ErrorCode::Success,"head list");
        for (auto h:heads) {
            auto s=get(h);
            if (s.size()>=3*n && s.size()<2048 && s.size()%n==0) { head=h; break; }
        }
        check(head>=0,"small posting");
    } else head=read("precut.json").at("head").get<SizeType>();
    auto before=get(head);
    ExtraWorkSpace ws;
    spann->InitWorkSpace(&ws);
    auto append=[&](size_t i) {
        std::unordered_map<SizeType,std::string> items{{head,before.substr(i*n,n)}};
        return extra->BatchAppend(&ws,items,"MembershipProbe");
    };
    if (old) {
        std::ofstream out("baseline.bin",std::ios::binary);
        out.write(before.data(),before.size()); out.close();
        check(append(0)==ErrorCode::Success && get(head)==before+before.substr(0,n),"pre-cut write");
        save("precut.json",{{"head",head},{"bytes",before.size()+n},{"owner_endpoint",endpoint}});
        extra->SetPostingIOForTest(std::make_shared<FaultStorage>(db));
        auto pause=Faults().ArmIsolated({"storage.multimerge.before",-1,1,Action::Pause});
        auto task=std::async(std::launch::async,[&]{return pause.Track([&]{return append(2);});});
        check(pause.WaitForPausedOrFinished()==WaitResult::Paused,"not paused before MultiMerge");
        save("at-commit.json",{{"head",head},{"point","storage.multimerge.before"}});
        gate("release-old");
        pause.Resume();
        auto ec=task.get();
        save("late.json",{{"ok",ec==ErrorCode::Success},{"code",int(ec)},{"owner_endpoint",endpoint}});
    } else {
        auto ec=append(1);
        save("new-write.json",{{"head",head},{"owner_endpoint",endpoint},{"ok",ec==ErrorCode::Success},
             {"exact",get(head)==before+before.substr(n,n)}});
    }
    gate("observed.json");
    std::fflush(nullptr); std::_Exit(0);
}
}

int main(int argc,char** argv) {
    try {
        check(argc==2,"usage: MembershipProbe driver|1|2|3");
        if (std::string(argv[1])=="driver") { dispatch(); save("finished",true); }
        else if (std::string(argv[1]).size()==1) worker(std::stoi(argv[1]));
        else reconfig(argv[1]);
        std::fflush(nullptr); std::_Exit(0);
    } catch (const std::exception& e) { std::cerr<<"HARNESS_ERROR: "<<e.what()<<'\n'; return 2; }
}
