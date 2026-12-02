// Included in SPANNIndex.cpp. A generation contains a native, unrefined head
// index, its matching local/global mapping, and the complete replay cut.
static std::string HeadFileSeal(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error("missing head file");
    boost::crc_32_type crc;
    char buffer[32768];
    while (in.read(buffer,sizeof(buffer)) || in.gcount())
        crc.process_bytes(buffer,static_cast<size_t>(in.gcount()));
    if (!in.eof()) throw std::runtime_error("head file read failed");
    return std::to_string(std::filesystem::file_size(path))+":"+std::to_string(crc.checksum());
}

static std::string HeadGenerationSeal(const std::filesystem::path& dir) {
    std::map<std::string,std::string> files;
    for (const auto& entry:std::filesystem::recursive_directory_iterator(dir)) {
        if (entry.is_symlink()) throw std::runtime_error("invalid head generation symlink");
        auto name=entry.path().lexically_relative(dir).generic_string();
        if (entry.is_regular_file() && name!="seal" && name!="suffix.pending" &&
            name.compare(0,5,"redo-")!=0)
            files[name]=HeadFileSeal(entry.path());
    }
    std::ostringstream result;
    for (auto& f:files) result<<f.first<<' '<<f.second<<'\n';
    return result.str();
}

template<typename T>
bool Index<T>::ReadHeadGeneration(const std::string& dir, std::shared_ptr<Heads>& out)
{
    auto h = std::make_shared<Heads>();
    if (VectorIndex::LoadIndex(dir, h->index) != ErrorCode::Success ||
        h->index->GetIndexAlgoType() != PinHeads()->index->GetIndexAlgoType() ||
        h->index->GetVectorValueType() != PinHeads()->index->GetVectorValueType() ||
        h->index->GetFeatureDim() != m_options.m_dim ||
        h->ids.Load(dir + "/head.ids", h->index->m_iDataBlockSize, h->index->m_iDataCapacity) != ErrorCode::Success ||
        h->ids.C() != 1 || h->ids.R() != h->index->GetNumSamples()) return false;
    for (SizeType i = 0; i < h->ids.R(); ++i) {
        SizeType vid = *h->ids.At(i);
        if (vid < 0 || h->reverse.find(vid) != h->reverse.end()) return false;
        h->reverse[vid] = i;
    }
    out = std::move(h);
    return true;
}

template<typename T>
bool Index<T>::LoadInstalledHeads(bool& found)
{
    namespace fs = std::filesystem;
    found = false;
    if (m_options.m_storage != Storage::TIKVIO || m_options.m_persistentBufferPath.empty()) return true;
    try {
        auto root = fs::path(m_options.m_persistentBufferPath) / "headsync";
        if (!fs::exists(root / "CURRENT")) return true;
        std::ifstream pointer(root / "CURRENT");
        std::string generation;
        if (!std::getline(pointer, generation) || generation.compare(0, 4, "gen-") ||
            generation.size() <= 4 || generation.find_first_not_of("0123456789",4) != std::string::npos) return false;
        auto dir = root / generation;
        if (!m_distributedBaseDigest.empty()) {
            std::ifstream seal(dir/"seal",std::ios::binary);
            if (!seal || std::string(std::istreambuf_iterator<char>(seal),{})!=HeadGenerationSeal(dir)) return false;
        }
        std::ifstream manifest(dir / "cut");
        std::string prefix;
        size_t count;
        Distributed::HeadSyncLog::Cursors cut;
        if (!std::getline(manifest,prefix) || prefix != m_options.m_tikvKeyPrefix ||
            !(manifest >> count) || !count || count > 65536) return false;
        for (size_t i=0;i<count;++i) {
            int shard; uint64_t version;
            if (!(manifest>>shard>>version) || shard<0 || !cut.emplace(shard,version).second) return false;
        }
        std::string identity;
        if (!m_distributedBaseDigest.empty() &&
            (!(manifest >> identity) || identity != m_distributedBaseDigest)) return false;
        std::shared_ptr<Heads> h;
        uint64_t redo = 0;
        if (!ReadHeadGeneration(dir.string(), h) || !RestoreHeadRedo(dir.string(),h,cut,redo)) return false;
        m_activeHeadDir = dir.string();
        m_headRedo = redo;
        m_loadedHeadCut.swap(cut);
        std::atomic_store(&m_heads,std::move(h));
        found = true;
        return true;
    } catch (const std::exception& e) {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,"Head generation load: %s\n",e.what());
        return false;
    }
}

#ifndef _WIN32
static void SyncHeadPath(const std::filesystem::path& path)
{
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::system_error(errno,std::generic_category(),"open head generation");
    int rc = ::fsync(fd), error = errno;
    ::close(fd);
    if (rc) throw std::system_error(error,std::generic_category(),"fsync head generation");
}
#endif

template<typename T>
bool Index<T>::ProjectHead(const std::shared_ptr<Heads>& staged, const HeadSyncEntry& e)
{
    if (e.op==HeadSyncEntry::Op::Add)
        return e.headVector.size()==m_options.m_dim*sizeof(T) &&
               AddTopHead(staged,e.headVector.data(),e.headVID,m_options.m_dim)==ErrorCode::Success;
    auto it=staged->reverse.find(e.headVID);
    return it==staged->reverse.end() || !staged->index->ContainSample(it->second) ||
           staged->index->DeleteIndex(it->second)==ErrorCode::Success;
}

// Each renamed batch extends this generation in native application order. An
// unfinished .pending is invisible. This avoids saving the whole BKT for each
// suffix, while recovering acknowledged mutations before the worker is bound.
template<typename T>
bool Index<T>::RestoreHeadRedo(const std::string& dir, const std::shared_ptr<Heads>& h,
                               Distributed::HeadSyncLog::Cursors& cut, uint64_t& seq)
{
    namespace fs = std::filesystem;
    size_t files=0;
    for (const auto& f:fs::directory_iterator(dir))
        if (f.path().filename().string().compare(0,5,"redo-")==0) ++files;
    for (seq=0;seq<files;++seq) {
        auto file=fs::path(dir)/("redo-"+std::to_string(seq+1));
        auto bytes=fs::file_size(file);
        std::ifstream in(file,std::ios::binary);
        in.exceptions(std::ios::badbit|std::ios::failbit);
        char magic[4];
        uint32_t count;
        in.read(magic,4); in.read(reinterpret_cast<char*>(&count),sizeof(count));
        if (memcmp(magic,"HSR1",4) || !count || count>256) return false;
        for (uint32_t i=0;i<count;++i) {
            uint64_t ver,len;
            in.read(reinterpret_cast<char*>(&ver),sizeof(ver));
            in.read(reinterpret_cast<char*>(&len),sizeof(len));
            uint64_t pos=static_cast<uint64_t>(in.tellg());
            if (!len || pos>bytes || len>bytes-pos || len>UINT32_MAX) return false;
            std::string data(static_cast<size_t>(len),'\0');
            in.read(&data[0],data.size());
            HeadSyncEntry e{};
            if (!Distributed::HeadSyncLog::DecodeEntry(data,e) || e.m_shard<0 ||
                ver!=cut[e.m_shard]+1 || !ProjectHead(h,e)) return false;
            cut[e.m_shard]=ver;
        }
        if (!m_distributedBaseDigest.empty()) {
            // The final eight bytes cover the exact redo payload (including versions).
            uint64_t expected;
            auto end=in.tellg();
            in.read(reinterpret_cast<char*>(&expected),sizeof(expected));
            if (static_cast<uint64_t>(in.tellg())!=bytes) return false;
            in.seekg(0);
            boost::crc_32_type crc;
            char buffer[32768];
            for (std::streamoff left=end;left>0;) {
                auto n=std::min<std::streamoff>(sizeof(buffer),left);
                in.read(buffer,n);
                crc.process_bytes(buffer,n); left-=n;
            }
            if (expected!=crc.checksum()) return false;
        } else if (static_cast<uint64_t>(in.tellg())!=bytes) return false;
    }
    return true;
}

template<typename T>
bool Index<T>::PersistHeadSuffix(const std::vector<Distributed::HeadSyncLog::VersionedEntry>& entries,size_t n)
{
    if (m_activeHeadDir.empty()) return true; // legacy base, no H4 installation yet
#ifdef _WIN32
    return false;
#else
    namespace fs = std::filesystem;
    try {
        fs::path dir(m_activeHeadDir);
        auto pending=dir/"suffix.pending";
        std::ofstream out(pending,std::ios::binary|std::ios::trunc);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        uint32_t count=static_cast<uint32_t>(n);
        if (!n || n>256 || n>entries.size()) return false;
        out.write("HSR1",4); out.write(reinterpret_cast<const char*>(&count),sizeof(count));
        auto cut=m_loadedHeadCut;
        for (size_t i=0;i<n;++i) {
            const auto& ve=entries[i];
            if (ve.version!=++cut[ve.entry.m_shard]) return false;
            auto data=Distributed::HeadSyncLog::EncodeEntry(ve.entry);
            uint64_t len=data.size();
            out.write(reinterpret_cast<const char*>(&ve.version),sizeof(ve.version));
            out.write(reinterpret_cast<const char*>(&len),sizeof(len));
            out.write(data.data(),data.size());
        }
        out.close();
        if (!m_distributedBaseDigest.empty()) {
            auto seal=HeadFileSeal(pending);
            uint64_t checksum=std::stoull(seal.substr(seal.find(':')+1));
            std::ofstream tail(pending,std::ios::binary|std::ios::app);
            tail.exceptions(std::ios::badbit|std::ios::failbit);
            tail.write(reinterpret_cast<const char*>(&checksum),sizeof(checksum));
            tail.close();
        }
        SyncHeadPath(pending);
        fs::rename(pending,dir/("redo-"+std::to_string(m_headRedo+1)));
        SyncHeadPath(dir);
        m_loadedHeadCut.swap(cut);
        ++m_headRedo;
        return true;
    } catch (const std::exception& e) {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,"Head suffix commit: %s\n",e.what());
        return false;
    }
#endif
}

template<typename T>
bool Index<T>::InstallHeadSnapshot(const std::vector<Distributed::HeadSyncLog::VersionedEntry>& entries,
                                   const Distributed::HeadSyncLog::Cursors& cut, uint64_t version)
{
#ifdef _WIN32
    return false; // Requires durable POSIX directory rename.
#else
    namespace fs = std::filesystem;
    if (m_options.m_storage != Storage::TIKVIO || m_extraSearchers.size()!=1 ||
        m_options.m_persistentBufferPath.empty()) return false;
    // Keep local structural writers out until the pointer swap. Queries pin
    // the old mapping AND its native index and remain available while staging.
    std::lock_guard<std::mutex> writer(m_headWrite);
    try {
        auto root = fs::path(m_options.m_persistentBufferPath) / "headsync";
        fs::create_directories(root);
        SyncHeadPath(root.parent_path());
        uint64_t id = std::chrono::system_clock::now().time_since_epoch().count();
        fs::path dir;
        do { dir=root/("gen-"+std::to_string(id++)); } while (!fs::create_directory(dir));
        auto source = PinHeads();
        auto save = [&](const std::shared_ptr<Heads>& h) {
            return h->index->SaveIndexFolder(dir.string(),nullptr,false)==ErrorCode::Success &&
                   h->ids.Save((dir/"head.ids").string())==ErrorCode::Success;
        };
        std::shared_ptr<Heads> staged;
        if (!save(source) || !ReadHeadGeneration(dir.string(),staged)) return false;
        for (const auto& ve:entries) if (!ProjectHead(staged,ve.entry)) return false;
        if (!save(staged)) return false;
        std::ofstream manifest(dir/"cut");
        manifest.exceptions(std::ios::badbit|std::ios::failbit);
        manifest << m_options.m_tikvKeyPrefix << '\n' << cut.size() << '\n';
        for(auto c:cut) manifest << c.first << ' ' << c.second << '\n';
        if (!m_distributedBaseDigest.empty()) manifest << m_distributedBaseDigest << '\n';
        manifest.close();
        if (!m_distributedBaseDigest.empty()) {
            auto contents=HeadGenerationSeal(dir);
            std::ofstream seal(dir/"seal",std::ios::binary);
            seal.exceptions(std::ios::badbit|std::ios::failbit);
            seal<<contents;
            seal.close();
        }
        for (auto& f:fs::recursive_directory_iterator(dir))
            if(f.is_regular_file()) SyncHeadPath(f.path());
        for (auto& f:fs::recursive_directory_iterator(dir))
            if(f.is_directory()) SyncHeadPath(f.path());
        SyncHeadPath(dir);
        auto next=root/(dir.filename().string()+".next");
        std::ofstream pointer(next);
        pointer.exceptions(std::ios::badbit|std::ios::failbit);
        pointer << dir.filename().string() << '\n';
        pointer.close();
        SyncHeadPath(next);
        SyncHeadPath(root);
        auto active=dir.string();
        auto committed=cut;
#ifdef SPTAG_FAILURE_TESTS
        FailureTest::Hit("headsync.snapshot-staged",version);
#endif
        fs::rename(next,root/"CURRENT");
        SyncHeadPath(root);
        std::atomic_store(&m_heads,std::move(staged));
        m_activeHeadDir.swap(active);
        m_loadedHeadCut.swap(committed);
        m_headRedo=0;
        return true;
    } catch (const std::exception& e) {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,"Head generation install: %s\n",e.what());
        return false;
    }
#endif
}
