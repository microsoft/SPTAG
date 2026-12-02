// Included in the FailureRecoveryCases anonymous namespace.
bool SiftSplitCase(const std::string& kind) {
    static const std::set<std::string> cases{"control", "source_read_failure", "source_retired",
        "watermark_failure", "opposed_owners", "first_child_put", "second_child_put",
        "remote_child_crash", "source_delete_failure", "source_delete_reply_lost",
        "children_written_crash", "peer_checkpoint_replay", "cascade_child_retry"};
    return cases.count(kind) != 0;
}

bool SiftSplitCrash(const std::string& kind) {
    return kind == "remote_child_crash" || kind == "children_written_crash";
}

Json SiftSplitRecords(const std::string& bytes) {
    Require(bytes.size() % kSiftInsertRecord == 0, "misaligned SIFT split posting");
    Json records = Json::array();
    for (size_t off = 0; off < bytes.size(); off += kSiftInsertRecord)
        records.push_back(Hex(bytes.substr(off, kSiftInsertRecord)));
    return records;
}

// Read-only candidate filter. K-means is randomized: this is never evidence
// of the actual election. The owner checks the real product events separately.
std::vector<SizeType> SiftSplitPredict(const std::string& bytes, SizeType head,
                                       std::vector<SizeType>* sizes = nullptr) {
    const SizeType n = static_cast<SizeType>(bytes.size()/kSiftInsertRecord);
    std::vector<float> vectors(size_t(n)*kSiftDimension);
    std::vector<SizeType> ids(n), order(n);
    SizeType src = -1;
    for (SizeType i = 0; i < n; ++i) {
        const char* r = bytes.data()+i*kSiftInsertRecord;
        std::memcpy(&ids[i], r, sizeof(SizeType));
        std::memcpy(&vectors[size_t(i)*kSiftDimension], r+sizeof(SizeType)+1, kSiftDimension*sizeof(float));
        if (ids[i] == head) src = i;
        order[i] = i;
    }
    Require(src >= 0, "source self record missing");
    // Product Split shuffles the source offsets before seeding K-means.
    // Vary these preflight elections too; a single lucky local plan can
    // otherwise turn "first Put" into the second child after a remote append.
    std::shuffle(order.begin(),order.end(),std::mt19937(std::random_device()()));
    COMMON::Dataset<float> sample(n, kSiftDimension, n, n, vectors.data(), true);
    COMMON::KmeansArgs<float> args(2, kSiftDimension, n, 1, DistCalcMethod::L2, nullptr);
    if (COMMON::KmeansClustering(sample, order, 0, n, args) != 2) return {};
    auto distance = [&](int k) {
        float total = 0;
        for (int j = 0; j < kSiftDimension; ++j) {
            float d = vectors[size_t(src)*kSiftDimension+j]-args.centers[k*kSiftDimension+j];
            total += d*d;
        }
        return total;
    };
    const int first = distance(0) < distance(1) ? 1 : 0;
    if (sizes) *sizes = {args.counts[first],args.counts[1-first]};
    return {ids[args.clusterIdx[first]], ids[args.clusterIdx[1-first]]};
}

bool SiftSplitSuitable(const std::string& kind, const std::string& bytes, SizeType head,
                       WorkerNode& worker, const std::vector<SizeType>& heads, int limit) {
    if (kind == "control" || kind == "source_read_failure" ||
        kind == "watermark_failure" || kind == "opposed_owners")
        return true;
    std::vector<SizeType> sizes;
    const auto plan = SiftSplitPredict(bytes, head,&sizes);
    if (plan.size() != 2) return false;
    const int owner = worker.GetOwner(head).nodeIndex;
    for (auto h : plan)
        if (h != head && std::binary_search(heads.begin(), heads.end(), h)) return false;
    if (kind == "remote_child_crash")
        return worker.GetOwner(plan[0]).nodeIndex != owner && worker.GetOwner(plan[1]).nodeIndex == owner;
    if (worker.GetOwner(plan[0]).nodeIndex != owner || worker.GetOwner(plan[1]).nodeIndex != owner)
        return false;
    if (kind=="cascade_child_retry")
        return (sizes[0]>limit && sizes[1]<=limit) || (sizes[1]>limit && sizes[0]<=limit);
    return kind == "first_child_put" || kind == "second_child_put" ||
           (plan[0] != head && plan[1] != head);
}

// Constrain candidate routes, not the product's medoids. The cold SIFT lists
// contain very few exactly-at-limit, always-local two-child elections. Grow a
// small cold list on the private copy using unmodified, versioned base rows.
// Opposite lobes come from different real SIFT neighborhoods. No mock storage,
// artificial VIDs, forced cluster centers, or in-band fault during setup.
struct SiftSplitRows {
    static constexpr int count=32768;
    std::vector<float> rows;
    SiftSplitRows(): rows(size_t(count)*kSiftDimension) {
        std::ifstream in("/data/base.fbin",std::ios::binary);
        in.exceptions(std::ios::badbit|std::ios::failbit);
        std::int32_t shape[2];
        in.read(reinterpret_cast<char*>(shape),sizeof(shape));
        Require(shape[0]==kSiftInsertBaseCount && shape[1]==kSiftDimension,"wrong SIFT base matrix");
        in.read(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(float));
    }
    const float* vector(int i) const {return rows.data()+size_t(i)*kSiftDimension;}
    static float distance(const float* a,const float* b) {
        float s=0;
        for (int j=0;j<kSiftDimension;++j) {float d=a[j]-b[j]; s+=d*d;}
        return s;
    }
    std::string neighbors(Fixture& f,WorkerNode& worker,const std::vector<SizeType>& heads,
                          int node,const float* center,int n,std::set<SizeType>& used) const {
        std::vector<std::pair<float,SizeType>> choices;
        for (SizeType i=0;i<count;++i)
            if (!used.count(i) && !std::binary_search(heads.begin(),heads.end(),i) &&
                worker.GetOwner(i).nodeIndex==node)
                choices.emplace_back(distance(vector(i),center),i);
        Require(int(choices.size())>=n,"not enough same-route base records");
        std::partial_sort(choices.begin(),choices.begin()+n,choices.end());
        std::string bytes;
        for (int j=0;j<n;++j) {
            const auto vid=choices[j].second;
            const auto version=f.extra->InspectVersionForTest(vid);
            Require(version!=0xfe,"unexpected tombstone in cold SIFT rows");
            std::string record(kSiftInsertRecord,'\0');
            std::memcpy(record.data(),&vid,sizeof(vid));
            record[sizeof(vid)]=char(version);
            std::memcpy(record.data()+sizeof(vid)+1,vector(vid),sizeof(float)*kSiftDimension);
            bytes+=record;
            used.insert(vid);
        }
        return bytes;
    }
};

std::string SiftSplitShaped(Fixture& f,WorkerNode& worker,const std::vector<SizeType>& heads,
                            SizeType head,const std::string& self,const std::string& kind,int limit) {
    SiftSplitRows pool;
    float src[kSiftDimension];
    std::memcpy(src,self.data()+sizeof(SizeType)+1,sizeof(src));
    int node=worker.GetOwner(head).nodeIndex;
    for (int attempt=0;attempt<24;++attempt) {
        int near=0,far=0;
        float lo=1e30f,hi=-1;
        for (int j=0;j<32;++j) {
            int i=(1907*j+391*attempt+231)%pool.count;
            float d=pool.distance(src,pool.vector(i));
            if (d<lo) {lo=d;near=i;}
            if (d>hi) {hi=d;far=i;}
        }
        std::set<SizeType> used{head};
        const auto n=kind=="cascade_child_retry"?2*limit+1:limit;
        const auto a=kind=="cascade_child_retry"?n-4:(n-1)/2;
        auto raw=self+pool.neighbors(f,worker,heads,node,pool.vector(near),a,used);
        raw+=pool.neighbors(f,worker,heads,kind=="remote_child_crash"?node%3+1:node,
                            pool.vector(far),n-a-1,used);
        bool ok=true;
        for (int k=0;k<8 && ok;++k) ok=SiftSplitSuitable(kind,raw,head,worker,heads,limit);
        if (ok) return raw;
    }
    return {};
}

void SiftSplitSelect(Fixture& f, WorkerNode& worker, const fs::path& out, const std::string& kind) {
    const auto heads = f.Heads(); // sorted cold layer-zero mapping
    const int limit = f.extra->PostingSizeLimitForTest();
    Require(limit > 1, "invalid split threshold");
    for (size_t begin = 0; begin < heads.size(); begin += 16) {
        std::vector<SizeType> keys;
        for (size_t i = begin; i < (std::min)(heads.size(), begin + 16); ++i)
            keys.push_back(f.extra->DBKey(heads[i]));
        std::vector<std::string> values;
        Check(f.db->MultiGet(keys, &values, MaxTimeout, nullptr), "select cold split source");
        Require(values.size() == keys.size(), "incomplete source selection batch");
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto head = heads[begin+i];
            auto bytes = values[i];
            Require(!bytes.empty() && bytes.size() % kSiftInsertRecord == 0, "bad cold posting");
            const bool shape=kind!="control" && kind!="source_read_failure" && kind!="source_retired" &&
                             kind!="watermark_failure" && kind!="opposed_owners" && kind!="cascade_child_retry";
            if (shape) {
                if (bytes.size()!=kSiftInsertRecord) continue;
                SizeType id;
                std::memcpy(&id,bytes.data(),sizeof(id));
                if (id!=head) continue;
                bytes=SiftSplitShaped(f,worker,heads,head,bytes,kind,limit);
                if (bytes.empty()) continue;
            }
            const auto count = bytes.size() / kSiftInsertRecord;
            // Exactly at the threshold: split, but neither child can overflow
            // and enqueue a second split outside this single-operation oracle.
            if (kind == "cascade_child_retry" ? (count < size_t(2*limit+1) || count > size_t(3*limit)) :
                count != size_t(kind=="opposed_owners"?1:limit)) continue;
            std::set<SizeType> ids;
            bool eligible = true;
            for (size_t off = 0; off < bytes.size(); off += kSiftInsertRecord) {
                SizeType vid;
                std::memcpy(&vid, bytes.data() + off, sizeof(vid));
                const auto version = static_cast<uint8_t>(bytes[off + sizeof(vid)]);
                if (vid < 0 || vid >= kSiftInsertBaseCount || !ids.insert(vid).second ||
                    version == 0xfe || version != f.extra->InspectVersionForTest(vid)) {
                    eligible = false;
                    break;
                }
            }
            if (!eligible || !ids.count(head)) continue;
            if (!shape)
                for (int pass=0;eligible && pass<(kind=="cascade_child_retry"?6:1);++pass)
                    eligible=SiftSplitSuitable(kind,bytes,head,worker,heads,limit);
            if (!eligible) continue;
            const int owner = worker.GetOwner(head).nodeIndex - 1;
            Require(owner >= 0 && owner < 3 && keys[i] == head, "invalid layer-zero source route");
            if (shape) {
                Check(f.db->Put(keys[i],bytes,MaxTimeout,nullptr),"prepare routed SIFT posting");
                std::string reread;
                Check(f.db->Get(keys[i],&reread,MaxTimeout,nullptr),"read prepared SIFT posting");
                Require(reread==bytes,"setup not durable");
                Save(out/"route-setup.json",{{"source",head},{"cold_records",SiftSplitRecords(values[i])},
                    {"added_real_base_rows",count-1},{"base_rows_examined",SiftSplitRows::count}});
            }
            Save(out/"cold-heads.json", heads);
            Save(out/"split-before.json", {{"source", head}, {"key", keys[i]}, {"worker", owner},
                {"posting_limit", limit}, {"records", SiftSplitRecords(bytes)}});
            Save(out/"source.json", {{"scenario", kind}, {"head", head}, {"key", keys[i]},
                {"owner", owner}, {"record_count", count}, {"posting_limit", limit},
                {"fnv64", SiftFNV(bytes.data(), bytes.size())}});
            return;
        }
    }
    throw std::runtime_error("no naturally split-eligible live posting in the cold SIFT build");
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
    bool readFailed = false;
    std::vector<SizeType> retiredChildren;
    if (kind == "source_retired") {
        const auto boundary=Faults().Events().size();
        Check(f.extra->Split(&f.workspace,head), "complete real split before stale job");
        f.Idle();
        Require(!f.index->ContainSample(head, 1), "source not retired");
        const auto events=Faults().Events();
        Json retained=Json::object();
        for (size_t i=boundary;i<events.size();++i) if (events[i].point=="split.planned-child") {
            const auto c=static_cast<SizeType>(events[i].subject);
            std::string raw;
            Check(f.db->Get(c,&raw,MaxTimeout,nullptr),"read child before stale job");
            retained[std::to_string(c)]=SiftSplitRecords(raw);
            retiredChildren.push_back(c);
        }
        Require(retiredChildren.size()==2 && f.db->Get(key,&bytes,MaxTimeout,nullptr)==ErrorCode::Key_NotFound,
                "expected retired physical source");
        Save(out/"retired-children.json",retained);
    }
    if (kind == "watermark_failure") {
        Json mapping = Json::array();
        for (auto h : f.Heads()) mapping.push_back({{"head",h},{"key",f.extra->DBKey(h)}});
        Save(out/"allocation-before.json", SiftInsertObserve(*f.db, mapping));
    }
    const auto start = Faults().Events().size();
    auto split = [&] { return f.extra->Split(&f.workspace, head, true, &readFailed); };
    auto ec = ErrorCode::Undefined;
    Json detail = Json::object();
    std::string point;
    SizeType subject = key;
    unsigned nth = 1;
    if (kind == "source_read_failure") point = "storage.get.before";
    if (kind == "first_child_put" || kind == "second_child_put") {
        point = "storage.put.before"; subject = -1; nth = kind == "first_child_put" ? 1 : 2;
    }
    if (kind == "source_delete_failure") point = "storage.delete.before";
    if (kind == "source_delete_reply_lost") point = "storage.delete.after";
    if (kind == "watermark_failure") {
        point = "storage.version-max-cas.before";
        f.extra->SetVersionIOForTest(std::make_shared<FaultStorage>(f.db));
        auto tail = SiftRead("insert.fbin", kSiftInsertCount);
        auto rule = Faults().ArmScoped({point, -1, 1, Action::Fail});
        SizeType vid = -1;
        ec = rule.Track([&] { return f.index->AddIndex(tail->GetVector(0), 1, kSiftDimension,
                                                           nullptr, false, true, &vid); });
        f.Idle();
        detail["vid"] = vid;
    } else if (SiftSplitCrash(kind)) {
        point = kind == "remote_child_crash" ? "split.remote-child-durable" : "split.children-written";
        auto pause = Faults().ArmScoped({point, -1, 1, Action::Pause});
        auto job = std::async(std::launch::async, [&] { return pause.Track(split); });
        try {
            Require(pause.WaitForPausedOrFinished() == WaitResult::Paused, "Split missed crash cut");
            Json plan = Json::array(), began = Json::array(), physical = Json::object();
            for (const auto& e : Faults().Events()) {
                if (e.point == "split.planned-child") plan.push_back(e.subject);
                if (e.point == "split.before-child") began.push_back(e.subject);
            }
            Require(plan.size() == 2 && began.size() == (kind == "remote_child_crash" ? 1u : 2u) &&
                    began.front() == plan.front(), "wrong crash write ordinal");
            for (auto c : plan.get<std::vector<SizeType>>()) {
                std::string raw;
                auto rc = f.db->Get(c, &raw, MaxTimeout, nullptr);
                if (rc != ErrorCode::Key_NotFound) Check(rc, "read child at crash boundary");
                physical[std::to_string(c)] = SiftSplitRecords(raw);
            }
            const auto first = plan.front().get<SizeType>();
            auto wal = SiftSplitWal(*f.db);
            auto cold=Read(out/"cold-heads.json").get<std::vector<SizeType>>();
            for (auto c:plan.get<std::vector<SizeType>>())
                Require(c==head || !std::binary_search(cold.begin(),cold.end(),c),"crash child already a cold head");
            std::string sourceAtCut;
            Check(f.db->Get(key,&sourceAtCut,MaxTimeout,nullptr),"read physical source at crash");
            Require(sourceAtCut==bytes,"crash not before source cleanup");
            if (kind == "remote_child_crash")
                Require(!worker.GetOwner(first).isLocal && wal.size() == 1 && wal[0]["source"] == head &&
                        wal[0]["remote"] == first && !physical.at(std::to_string(first)).empty(),
                        "partial remote write or WAL absent");
            else Require(std::find(plan.begin(),plan.end(),Json(head)) == plan.end() &&
                         !physical.at(std::to_string(first)).empty() &&
                         !physical.at(std::to_string(plan.back().get<SizeType>())).empty(),
                         "expected two new durable children before source cleanup");
            Save(out/"split-operation.json", {{"scenario",kind},{"source",head},{"worker",wi},
                 {"children",plan},{"started",began},{"cut",point},{"physical",physical},{"wal",wal},
                 {"source_records",SiftSplitRecords(sourceAtCut)}});
            Save(out/"paused.json", {{"scenario",kind},{"worker",wi},{"point",point}});
            std::promise<void>().get_future().wait(); // runner sends verified SIGKILL
        } catch (...) { pause.Cancel(); throw; }
    } else if (kind == "cascade_child_retry") {
        size_t offset=bytes.size()-kSiftInsertRecord;
        SizeType vid;
        std::memcpy(&vid,bytes.data()+offset,sizeof(vid));
        if (vid==head) offset-=kSiftInsertRecord;
        auto trigger=bytes.substr(offset,kSiftInsertRecord);
        bytes.erase(offset,kSiftInsertRecord);
        // Move one actual base record across the production Append boundary.
        // The expected after-state still includes the whole original multiset.
        Check(f.db->Put(key,bytes,MaxTimeout,nullptr),"prepare cascade Append");
        detail["trigger"]=Hex(trigger);
        auto child = std::make_shared<std::atomic<SizeType>>(-1);
        f.extra->m_splitTaskForTest = [&, child](SizeType h, std::function<ErrorCode()> run) {
            const auto prior=Faults().Events();
            if (std::none_of(prior.begin(),prior.end(),[&](const Event& e) {
                return e.point=="split.cascade-scheduled" && e.subject==h;
            })) return run();
            SizeType empty = -1;
            if (!child->compare_exchange_strong(empty,h)) return run();
            std::string raw;
            Check(f.db->Get(f.extra->DBKey(h),&raw,MaxTimeout,nullptr),"read oversized cascade child");
            Save(out/"cascade-before.json",{{"head",h},{"records",SiftSplitRecords(raw)}});
            auto rule = Faults().ArmScoped({"storage.get.before", f.extra->DBKey(h), 1, Action::Fail});
            return rule.Track(run);
        };
        ec = f.extra->Append(&f.workspace,head,1,trigger);
        f.Idle();
        detail["cascade_child"] = child->load();
        f.extra->m_splitTaskForTest = nullptr;
        point = "storage.get.before";
    } else if (!point.empty()) {
        auto rule = Faults().ArmScoped({point, subject, nth, Action::Fail});
        ec = rule.Track(split);
    } else ec = split();
    int hits = 0, written = 0, gets = 0;
    std::vector<SizeType> children = retiredChildren;
    Json childKeys = Json::array(), trace = Json::array();
    const auto events = Faults().Events();
    for (size_t i = start; i < events.size(); ++i) {
        const auto& event = events[i];
        if (event.point == "storage.get.before" && event.subject == key) ++gets;
        if (event.point == point && event.injected) ++hits;
        if (event.point.rfind("split.",0)==0 || event.injected || event.point == "storage.put.before" ||
            event.point == "storage.put.after" || event.point=="storage.get.after")
            trace.push_back({{"point",event.point},{"id",event.subject},{"hit",event.injected}});
        if (event.point == "split.children-written" && event.subject == head) ++written;
        if (event.point == "split.planned-child") {
            auto child = static_cast<SizeType>(event.subject);
            children.push_back(child);
            childKeys.push_back({{"head", child}, {"key", f.extra->DBKey(child)}});
        }
    }
    Json op{{"scenario", kind}, {"source", head}, {"head", head}, {"key", key}, {"owner", wi},
        {"worker", wi}, {"return_code", int(ec)}, {"success", ec == ErrorCode::Success},
        {"fault_hits", hits}, {"source_read_failed", readFailed}, {"children_written", written},
        {"children", children},{"source_gets",gets},{"trace",trace},{"detail",detail}};
    Save(out/"split-operation.json", op);
    op["children"] = childKeys;
    Save(out/"operation.json", op);
    Require(point.empty() || hits == 1, "targeted Split fault did not hit exactly once");
}

// Read the contiguous published HeadSync log, never a worker's in-memory head view
// or reconciler cursor. The cold build cannot already contain any publications.
std::map<SizeType, bool> SiftSplitPublished(Helper::KeyValueIO& db, bool multiple = false) {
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
        Require(last <= (multiple ? 256u : 3u), "unexpected number of HeadSync publications");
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
            Require(multiple || prior.second || prior.first->second == add, "conflicting split publications");
            if (multiple) {
                // Changes to a given VID must all be on its owner's shard.
                prior.first->second = add;
            }
        }
    }
    return live;
}

using SiftMaintenanceTask = void (*)(Fixture&, WorkerNode&, int, const fs::path&, const std::string&);

void SiftSplitOpposed(Fixture& f, WorkerNode& worker, int wi, const fs::path& out, SizeType a, int owner) {
    if (wi == owner) {
        std::string left;
        Check(f.db->Get(a,&left,MaxTimeout,nullptr),"read opposed source");
        auto self = [](const std::string& raw, SizeType h) -> std::string {
            for (size_t i=0; i+kSiftInsertRecord<=raw.size(); i+=kSiftInsertRecord) {
                SizeType id;
                std::memcpy(&id,raw.data()+i,sizeof(id));
                if (id==h) return raw.substr(i,kSiftInsertRecord);
            }
            return {};
        };
        auto heads = f.Heads();
        bool found = false;
        SiftSplitRows pool;
        const auto limit=f.extra->PostingSizeLimitForTest();
        const auto leftSelf=self(left,a);
        float va[kSiftDimension];
        Require(leftSelf.size()==kSiftInsertRecord,"missing first opposed centroid");
        std::memcpy(va,leftSelf.data()+sizeof(SizeType)+1,sizeof(va));
        // Choose three *different*, unmodified neighboring records for which
        // the singleton head is closest to the four-row mean. A lone remote
        // outlier in a 6:1 posting is not reliably elected by balanced K-means.
        auto lobe=[&](SizeType h,const std::string& selfRecord,const float* center) {
            std::set<SizeType> used{h};
            auto choices=pool.neighbors(f,worker,heads,worker.GetOwner(h).nodeIndex,center,32,used);
            float vec[32][kSiftDimension];
            for (int i=0;i<32;++i) std::memcpy(vec[i],choices.data()+i*kSiftInsertRecord+sizeof(SizeType)+1,
                                                sizeof(vec[i]));
            float best=0;
            std::string records;
            for (int i=0;i<30;++i) for (int j=i+1;j<31;++j) for (int k=j+1;k<32;++k) {
                float avg[kSiftDimension];
                for (int d=0;d<kSiftDimension;++d) avg[d]=(center[d]+vec[i][d]+vec[j][d]+vec[k][d])*.25f;
                float margin=std::min({pool.distance(avg,vec[i]),pool.distance(avg,vec[j]),
                                      pool.distance(avg,vec[k])})-pool.distance(avg,center);
                if (margin<=best) continue;
                best=margin;
                records=selfRecord;
                for (int off:{i,j,k}) records+=choices.substr(off*kSiftInsertRecord,kSiftInsertRecord);
            }
            return records;
        };
        auto base=lobe(a,leftSelf,va);
        Require(!base.empty() && limit==7,"no four-row SIFT lobe for first opposed owner");
        for (auto b : heads) {
            if (worker.GetOwner(b).isLocal || !self(left,b).empty()) continue;
            std::string right;
            Check(f.db->Get(b,&right,MaxTimeout,nullptr),"read candidate opposed source");
            if (right.size()!=left.size() || self(right,b).empty() || !self(right,a).empty()) continue;
            float vb[kSiftDimension];
            std::memcpy(vb,right.data()+sizeof(SizeType)+1,sizeof(vb));
            if (pool.distance(va,vb)<270000.f) continue;
            auto remote=lobe(b,right,vb);
            if (remote.empty()) continue;
            auto x=base+remote, y=remote+base;
            bool robust=true;
            for (int pass=0;pass<12 && robust;++pass) {
                auto px=SiftSplitPredict(x,a),py=SiftSplitPredict(y,b);
                robust=std::find(px.begin(),px.end(),b)!=px.end() && std::find(py.begin(),py.end(),a)!=py.end();
            }
            if (!robust) continue;
            Check(f.db->Put(a,x,MaxTimeout,nullptr),"place peer record in first posting");
            Check(f.db->Put(b,y,MaxTimeout,nullptr),"place peer record in second posting");
            auto before=Read(out/"split-before.json");
            before["records"]=SiftSplitRecords(x);
            before["peer"]=b;
            before["peer_records"]=SiftSplitRecords(y);
            before["peer_owner"]=worker.GetOwner(b).nodeIndex-1;
            Save(out/"split-before.json",before);
            Save(out/"opposed-pair.json",before);
            found=true;
            break;
        }
        Require(found,"no natural opposed SIFT medoid pair");
    }
    SiftWait([&]{return fs::exists(out/"opposed-pair.json");},"opposed pair");
    const auto pair=Read(out/"opposed-pair.json");
    const auto b=pair.at("peer").get<SizeType>();
    if (wi != owner && pair.at("peer_owner") != wi) return;
    const bool first=wi==owner;
    const auto src=first?a:b, target=first?b:a;
    const std::string side=first?"a":"b", other=first?"b":"a";
    if (first) SiftWait([&]{return fs::exists(out/"b-paused.json");},"second source locked");
    auto pause=Faults().ArmScoped({first?"split.remote-lock-rejected":"storage.get.before",
                                   first?target:f.extra->DBKey(src),1,Action::Pause});
    std::atomic<bool> claimed{false};
    f.extra->m_splitTaskForTest=[&](SizeType h,std::function<ErrorCode()> run) {
        if (h!=src || claimed.exchange(true)) return run();
        auto ec=pause.Track(run);
        Save(out/(side+"-returned.json"),int(ec));
        return ec;
    };
    try {
        f.extra->SplitAsync(src,static_cast<int>(pair.at(first?"records":"peer_records").size()));
        Require(pause.WaitForPausedOrFinished()==WaitResult::Paused,"opposed owner missed lock cut");
        Save(out/(side+"-paused.json"),src);
        if (!first) SiftWait([&]{return fs::exists(out/"a-paused.json");},"first source locked");
        else SiftWait([&]{return fs::exists(out/"b-returned.json");},"opposing acquisition returned");
        pause.Resume();
        f.Idle();
    } catch (...) { pause.Cancel(); throw; }
    Json trace=Json::array();
    for (const auto& e:Faults().Events()) if (e.point.rfind("split.",0)==0 ||
            e.point=="lease.remote-denied-source-busy")
        trace.push_back({{"point",e.point},{"id",e.subject},{"hit",e.injected}});
    Save(out/(side+"-trace.json"),trace);
    SiftWait([&]{return fs::exists(out/(other+"-trace.json"));},"opposed attempts drained");
    f.extra->m_splitTaskForTest=nullptr;
    if (first) {
        std::set<SizeType> children;
        for (auto log:{trace,Read(out/"b-trace.json")})
            for (const auto& e:log) if (e["point"]=="split.planned-child") children.insert(e["id"].get<SizeType>());
        Json op{{"scenario","opposed_owners"},{"worker",wi},{"source",a},{"children",children}};
        Save(out/"split-operation.json",op);
        Save(out/"operation.json",op);
    }
}

void SiftSplitReopened(Fixture& f, int wi, const fs::path& phase, const std::string& kind) {
    const auto out=phase.parent_path();
    const auto op=Read(out/"split-operation.json");
    const auto src=op.at("source").get<SizeType>();
    auto children=op.at("children").get<std::vector<SizeType>>();
    auto observe=[&] {
        Json heads=Json::object();
        for (auto h:children) heads[std::to_string(h)]=f.index->ContainSample(h,1);
        heads[std::to_string(src)]=f.index->ContainSample(src,1);
        return heads;
    };
    Distributed::HeadSyncLog log(f.db,wi);
    const auto publisher=op.at("worker").get<int>();
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
    while (std::chrono::steady_clock::now()<deadline) {
        if (kind=="peer_checkpoint_replay" && log.LoadCursor(publisher)==log.GetLatestVersion(publisher) &&
            std::all_of(children.begin(),children.end(),[&](SizeType h){return f.index->ContainSample(h,1);}) &&
            !f.index->ContainSample(src,1)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    Save(phase/("worker-"+std::to_string(wi))/"restored.json",{{"heads",observe()},
         {"cursor",log.LoadCursor(publisher)},{"latest",log.GetLatestVersion(publisher)}});
}

void SiftSplitTask(Fixture& f, WorkerNode& worker, int wi, const fs::path& out, const std::string& kind) {
    if (out.filename()=="reopen") { SiftSplitReopened(f,wi,out,kind); return; }
    if (wi == 0) {
        Require(SiftSplitPublished(*f.db).empty(), "cold baseline already has HeadSync entries");
        Require(SiftSplitWal(*f.db).empty(),"cold baseline already has SplitWAL");
        SiftSplitSelect(f, worker, out, kind);
    }
    SiftWait([&] { return fs::exists(out/"source.json"); }, "eligible cold source");
    const auto source = Read(out/"source.json");
    const int owner=source.at("owner").get<int>(), peer=(owner+1)%3;
    auto dropped=std::make_shared<std::atomic<int>>(0);
    if (kind=="peer_checkpoint_replay" && wi==peer) {
        worker.SetHeadSyncCallback(0,[dropped](const HeadSyncEntry& e) {
            // This peer is not a publisher for the selected local-only plan.
            if (e.m_shard>=0) ++*dropped;
        });
        Save(out/"peer-armed.json",peer);
    }
    if (kind=="opposed_owners") SiftSplitOpposed(f,worker,wi,out,source.at("head").get<SizeType>(),owner);
    else if (owner == wi) {
        if (kind=="peer_checkpoint_replay") SiftWait([&]{return fs::exists(out/"peer-armed.json");},"peer armed");
        SiftSplitExecute(f, worker, wi, out, kind, source);
    }
    SiftWait([&] { return fs::exists(out/"operation.json"); }, "owner split result");
    if (kind=="peer_checkpoint_replay" && wi==peer) {
        Distributed::HeadSyncLog log(f.db,wi);
        auto op=Read(out/"split-operation.json");
        auto children=op.at("children").get<std::vector<SizeType>>();
        Require(children.size()==2 && std::all_of(children.begin(),children.end(),[&](SizeType h){
            return h!=source.at("head").get<SizeType>() && worker.GetOwner(h).nodeIndex-1==owner;
        }),"Split did not publish two new children from the selected shard");
        SiftWait([&]{return dropped->load()>0 && log.LoadCursor(owner)==3 &&
            std::all_of(children.begin(),children.end(),[&](SizeType h){return f.index->ContainSample(h,1);});
        },"peer reconciled dropped notification");
        Save(out/"paused.json",{{"scenario",kind},{"worker",wi},{"point","peer-after-reconcile"},
             {"cursor",log.LoadCursor(owner)},{"dropped",dropped->load()}});
        std::promise<void>().get_future().wait();
    }
}

void SiftMaintenanceWorker(const std::string& pd, const std::string& prefix, const fs::path& out,
                     const std::string& kind, int wi, SiftMaintenanceTask task) {
    SiftInsertNamespace(pd, prefix);
    auto root = SiftIndexRoot(), role = out/("worker-"+std::to_string(wi));
    const bool replacing = task == SiftSplitTask && out.filename()=="reopen";
    const auto barriers = replacing ? out.parent_path() : out;
    fs::create_directories(role);
    std::shared_ptr<VectorIndex> index;
    Check(VectorIndex::LoadIndex((root/"index").string(), index), "load cold SIFT index for split");
    WorkerNode worker;
    Fixture f(index, root);
    if (replacing) {
        const auto op=Read(out.parent_path()/"split-operation.json");
        Json restored=Json::object();
        for (auto h:op.at("children").get<std::vector<SizeType>>())
            restored[std::to_string(h)]=f.index->ContainSample(h,1);
        auto src=op.at("source").get<SizeType>();
        restored[std::to_string(src)]=f.index->ContainSample(src,1);
        Save(role/"checkpoint-heads.json",restored); // before SetWorker starts reconciliation
    }
    Require(index->GetFeatureDim() == kSiftDimension && f.index->GetOptions()->m_vectorSize == kSiftInsertBaseCount,
            "wrong split worker baseline");
    f.index->GetOptions()->m_disableReassign = true; // isolate Split from follow-on Reassign operations
    Require(worker.Initialize(f.db, wi, kSiftDispatcher, kSiftWorkers, {"tikv:20160"}), "split worker init");
    f.index->SetWorker(&worker);
    SiftWait([&] { return fs::exists(barriers/"driver-listening.json"); }, "split driver listener");
    Require(worker.Start(),"start split worker");
    const auto joined=worker.WaitForRing(replacing?15:180);
    const int nodes=joined?worker.GetHashRing()->NodeCount():0;
    Require(replacing || nodes==3,"initial three-worker split ring");
    // A replacement may repeatedly register without receiving a new ring
    // on the dispatcher's old socket. Preserve the negative observation and
    // still inspect the cold reload, ordinary reconciler and physical TiKV.
    Save(role/"ready.json", {{"worker", wi}, {"scenario", kind}, {"ring_nodes", nodes}});
    SiftWait([&] { return fs::exists(barriers/"ring-ready.json"); }, "all split owners ready");
    task(f, worker, wi, out, kind);
    f.Idle();
    Save(role/"done.json", {{"worker", wi}});
    if (replacing) {
        if (SiftSplitCrash(kind)) Save(barriers/"operation.json",Read(barriers/"split-operation.json"));
        Save(barriers/("worker-"+std::to_string(wi))/"done.json", {{"worker",wi},{"rejoined",true}});
    }
    SiftWait([&] { return fs::exists(barriers/"driver.json"); }, "split terminal barrier");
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
    const auto publications = SiftSplitPublished(db,kind=="cascade_child_retry" || kind=="opposed_owners");
    auto cold = Read(out/"cold-heads.json").get<std::vector<SizeType>>();
    Require(std::binary_search(cold.begin(), cold.end(), head), "source not in cold mapping");
    auto children = op.at("children").get<std::vector<SizeType>>();
    std::set<SizeType> affected{head};
    affected.insert(children.begin(), children.end());
    if (kind=="opposed_owners") affected.insert(before.at("peer").get<SizeType>());
    if (kind=="watermark_failure") {
        Json mapping=Json::array();
        for (auto h:cold) mapping.push_back({{"head",h},{"key",h}});
        Save(out/"allocation-after.json",SiftInsertObserve(db,mapping));
    }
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
    if (kind=="control") ok=ok && !sourceUnchanged && children.size()==2 && children[0]!=children[1] &&
        op.at("success")==true && op.at("children_written")==1 && op.at("fault_hits")==0;
    if (kind=="source_read_failure") ok=ok && sourceUnchanged && publications.empty() && children.empty() &&
        op.at("source_read_failed")==true && op.at("return_code")==int(ErrorCode::DiskIOFail) &&
        op.at("children_written")==0 && op.at("fault_hits")==1;
    Save(out/"split-after.json", {{"heads", heads}, {"ok", ok},{"wal",SiftSplitWal(db)}});
    Save(out/"inspection.json", {{"scenario", kind}, {"head", head}, {"key", head}, {"owner", op.at("worker")},
        {"ok", ok}, {"source_present", sourcePresent}, {"source_unchanged", sourceUnchanged},
        {"children", childSummary}, {"source_records_covered", covered}});
}
