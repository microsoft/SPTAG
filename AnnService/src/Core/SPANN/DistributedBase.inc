// Included in SPANNIndex.cpp. Store the immutable inputs of the native
// loader, not a local checkpoint or a list of selected live head vectors.
#if defined(TIKV) && !defined(_WIN32)
namespace base_store {
constexpr char Root[] = "hs/base/v1/root";
constexpr size_t Page = 256 * 1024;
constexpr auto Timeout = std::chrono::seconds(30);
using DB = Helper::KeyValueIO;

std::string Digest(const std::string& data) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), hash);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (auto c : hash) { out += hex[c >> 4]; out += hex[c & 15]; }
    return out;
}

bool Identity(const std::string& id) {
    return !id.empty() && id.size() <= 255 &&
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-") == std::string::npos;
}

bool FileName(const std::string& name) {
    std::filesystem::path path(name);
    if (path.empty() || path.is_absolute()) return false;
    for (const auto& part : path) if (!Identity(part.string()) || part=="." || part=="..") return false;
    return true;
}

std::shared_ptr<Helper::DiskIO> Buffer(const std::string& bytes) {
    auto fp = std::make_shared<Helper::SimpleBufferIO>();
    fp->Initialize(bytes.data(),std::ios::in,bytes.size());
    return fp;
}

template<typename T>
bool Configure(Index<T>& index, const std::string& config, const std::string& prefix) {
    Helper::IniReader ini;
    if (config.empty() || config.size()>1024*1024 || ini.LoadIni(Buffer(config))!=ErrorCode::Success ||
        ini.GetParameter("Index","IndexAlgoType",IndexAlgoType::Undefined)!=IndexAlgoType::SPANN ||
        ini.GetParameter("Index","ValueType",VectorValueType::Undefined)!=GetEnumValueType<T>() ||
        ini.GetParameter("Base","ValueType",VectorValueType::Undefined)!=GetEnumValueType<T>() ||
        ini.DoesSectionExist("MetaData") || ini.DoesSectionExist("Quantizer") ||
        index.LoadConfig(ini)!=ErrorCode::Success) return false;
    auto opt=index.GetOptions();
    return opt->m_storage==Storage::TIKVIO && opt->m_tikvKeyPrefix==prefix && opt->m_layers==1 &&
        opt->m_distributedVersionMap && !opt->m_enableWAL && !opt->m_recovery && opt->m_dim>0;
}

bool VersionMetadata(DB& db, SizeType& initial) {
    auto get=[&](const char* key, SizeType& result) {
        std::string value;
        if (db.Get(key,&value,Timeout,nullptr)!=ErrorCode::Success || value.size()!=sizeof(result)) return false;
        memcpy(&result,value.data(),sizeof(result));
        return true;
    };
    SizeType count,maxID;
    return get("vi:0",initial) && initial>0 && get("vc:0",count) && count>=initial &&
           get("vm:0",maxID) && maxID>=initial-1;
}

std::string PageKey(const std::string& hash,size_t n) {
    return "hs/base/v1/blob/"+hash+"/"+std::to_string(n);
}

bool ReadFile(const std::filesystem::path& file,std::string& data) {
    auto size=std::filesystem::file_size(file);
    if (!size || size>16ull*1024*1024*1024) return false;
    std::ifstream in(file,std::ios::binary);
    data.resize(size);
    return bool(in.read(&data[0],size)) && in.peek()==std::char_traits<char>::eof();
}
} // namespace base_store
#endif

template<typename T>
bool Index<T>::PublishDistributedBase(const std::string& dir,const std::string& pd,
                                      const std::string& prefix,int shards) {
#if defined(TIKV) && !defined(_WIN32)
    using namespace base_store;
    try {
        if (pd.empty() || !Identity(prefix) || shards<1 || shards>65536) return false;
        Index<T> schema;
        std::string data;
        auto folder=std::filesystem::canonical(dir);
        if (!ReadFile(folder/"indexloader.ini",data) || !Configure(schema,data,prefix)) return false;
        auto db=std::make_shared<TiKVIO>(pd,prefix,false,0);
        SizeType initial;
        if (!db->Available() || !VersionMetadata(*db,initial)) return false;
        auto files=*schema.GetIndexFiles();
        files.insert(files.begin(),"indexloader.ini");
        std::ostringstream body;
        body<<"SPB1 "<<prefix<<' '<<shards<<' '<<initial<<' '<<files.size()<<'\n';
        for (size_t i=0;i<files.size();++i) {
            const auto& file=files[i];
            if (!FileName(file) || std::filesystem::canonical(folder/file)!=folder/file ||
                (i && !ReadFile(folder/file,data))) return false;
            auto hash=Digest(data);
            for (size_t pos=0;pos<data.size();pos+=Page)
                if (db->Put(PageKey(hash,pos/Page),data.substr(pos,Page),Timeout,nullptr)!=ErrorCode::Success)
                    return false;
            body<<file<<' '<<data.size()<<' '<<hash<<'\n';
        }
        // Provisioning is performed while the index is quiescent and before
        // the namespace is admitted for writes. Never replace a live root.
        for (int s=0;s<shards;++s) {
            std::string value;
            if (db->Get("hs/v/"+std::to_string(s),&value,Timeout,nullptr)!=ErrorCode::Key_NotFound) return false;
        }
        auto manifest=Digest(body.str())+"\n"+body.str();
        bool swapped=false,missing=false;
        std::string previous;
        return db->CompareAndSwap(Root,manifest,true,"",Timeout,nullptr,&swapped,&missing,&previous)==ErrorCode::Success &&
            (swapped || previous==manifest);
    } catch (const std::exception& e) {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,"Publish distributed base: %s\n",e.what());
    }
#endif
    return false;
}

template<typename T>
bool Index<T>::OpenDistributedBase(const std::string& root,const std::string& pd,
                                   const std::string& prefix,std::shared_ptr<VectorIndex>& out) {
    out.reset();
#if defined(TIKV) && !defined(_WIN32)
    using namespace base_store;
    try {
        if (root.empty() || pd.empty() || !Identity(prefix)) return false;
        auto db=std::make_shared<TiKVIO>(pd,prefix,false,0);
        std::string raw;
        if (!db->Available() || db->Get(Root,&raw,Timeout,nullptr)!=ErrorCode::Success ||
            raw.size()<66 || raw.size()>65536 || raw[64]!='\n' || Digest(raw.substr(65))!=raw.substr(0,64))
            return false;
        std::istringstream manifest(raw.substr(65));
        std::string magic,id;
        int shards;
        size_t count;
        SizeType initial,observed;
        if (!(manifest>>magic>>id>>shards>>initial>>count) || magic!="SPB1" || id!=prefix ||
            shards<1 || shards>65536 || count<3 || count>128 ||
            !VersionMetadata(*db,observed) || observed!=initial) return false;

        auto index=std::make_shared<Index<T>>();
        index->m_distributedBaseDigest=raw.substr(0,64);
        std::vector<std::string> blobs(count), names{"indexloader.ini"};
        std::vector<std::shared_ptr<Helper::DiskIO>> handles;
        for (size_t i=0;i<count;++i) {
            std::string name,hash;
            uint64_t bytes;
            if (!(manifest>>name>>bytes>>hash) || name!=names.at(i) || !FileName(name) ||
                !bytes || bytes>16ull*1024*1024*1024 || (!i && bytes>1024*1024) ||
                hash.size()!=64 || hash.find_first_not_of("0123456789abcdef")!=std::string::npos) return false;
            auto& data=blobs[i];
            for (size_t pos=0;pos<bytes;pos+=Page) {
                std::string page;
                if (db->Get(PageKey(hash,pos/Page),&page,Timeout,nullptr)!=ErrorCode::Success ||
                    page.size()!=std::min<uint64_t>(Page,bytes-pos)) return false;
                data+=page;
            }
            if (Digest(data)!=hash) return false;
            if (i) handles.push_back(Buffer(data));
            else {
                if (!Configure(*index,data,prefix)) return false;
                auto files=index->GetIndexFiles();
                names.insert(names.end(),files->begin(),files->end());
                if (names.size()!=count) return false;
            }
        }
        if (!(manifest>>std::ws).eof()) return false;
        auto path=std::filesystem::absolute(root);
        std::filesystem::create_directories(path);
        // No publisher paths are used for checkpointing, native inputs or WAL.
        auto& options=index->m_options;
        options.m_indexDirectory=options.m_persistentBufferPath=options.m_tmpdir=path.string();
        options.m_tikvPDAddresses=pd;
        if (index->LoadIndexData(handles)!=ErrorCode::Success || index->GetNumSamples()<initial) return false;
        if (index->m_activeHeadDir.empty()) {
            Distributed::HeadSyncLog log(db,0);
            Distributed::HeadSyncLog::Cursors cut;
            std::vector<Distributed::HeadSyncLog::VersionedEntry> entries;
            if (!log.ReadBaseCut(shards,cut,entries)) return false;
            uint64_t latest=0;
            for (auto c:cut) latest=std::max(latest,c.second);
            if (!index->InstallHeadSnapshot(entries,cut,latest)) return false;
        }
        if (index->m_loadedHeadCut.size()!=size_t(shards)) return false;
        for (int s=0;s<shards;++s) if (!index->m_loadedHeadCut.count(s)) return false;
        index->SetReady(true);
        out=std::move(index);
        return true;
    } catch (const std::exception& e) {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,"Open distributed base: %s\n",e.what());
    }
#endif
    return false;
}
