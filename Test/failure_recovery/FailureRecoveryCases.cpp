// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "inc/FailureTestAPI.h"
#include "inc/SPFreshWorkerInsert.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ExtraDynamicSearcher.h"
#include "inc/Core/SPANN/ExtraTiKVController.h"
#include "inc/Core/SPANN/Distributed/NetworkNode.h"
#include "inc/Core/SPANN/Distributed/DispatcherNode.h"
#include "inc/Core/SPANN/Distributed/WorkerNode.h"
#include "inc/FailureTestStorage.h"
#include "inc/SPFreshWorkerSearch.h"

#include <nlohmann/json.hpp>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

using namespace SPTAG;
using namespace SPTAG::SPANN;
using namespace SPTAG::FailureTest;
using Json = nlohmann::json;
namespace fs = std::filesystem;

namespace {
constexpr auto kTimeout = std::chrono::seconds(30);

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void Check(ErrorCode ec, const char* operation) {
    Require(ec == ErrorCode::Success, std::string(operation) + " failed: " + std::to_string(int(ec)));
}
void Save(const fs::path& path, const Json& value) {
    auto tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << value.dump(2) << '\n';
        out.flush();
    }
    fs::rename(tmp, path);
}
Json Read(const fs::path& path) {
    std::ifstream in(path);
    Require(bool(in), "cannot open " + path.string());
    Json value;
    in >> value;
    return value;
}

void EventsTo(const fs::path& path) {
    const auto epoch = std::chrono::system_clock::now().time_since_epoch().count();
    Faults().SetEventSink([path, epoch](const Event& e) {
        std::ofstream out(path, std::ios::app);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << Json{{"process_epoch", epoch}, {"sequence", e.sequence}, {"point", e.point},
                    {"subject", e.subject}, {"injected", e.injected}, {"rule_id", e.ruleId}}.dump() << '\n';
        out.flush();
    });
}

void Wait(const std::function<bool()>& ready, const char* what) {
    auto deadline = std::chrono::steady_clock::now() + kTimeout;
    while (!ready()) {
        Require(std::chrono::steady_clock::now() < deadline, std::string("timeout: ") + what);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

struct Fixture {
    std::shared_ptr<VectorIndex> owner;
    Index<float>* index = nullptr;
    std::shared_ptr<ExtraDynamicSearcher<float>> extra;
    std::shared_ptr<Helper::KeyValueIO> db;
    ExtraWorkSpace workspace;
    fs::path root;

    Fixture(std::shared_ptr<VectorIndex> existing, fs::path directory)
        : owner(std::move(existing)), root(std::move(directory)) { Bind(); }

    void Bind() {
        index = dynamic_cast<Index<float>*>(owner.get());
        Require(index != nullptr, "expected SPANN index");
        extra = std::dynamic_pointer_cast<ExtraDynamicSearcher<float>>(index->GetDiskIndex());
        Require(bool(extra), "expected dynamic searcher");
        db = extra->GetDB();
        index->InitWorkSpace(&workspace);
        extra->SetPostingIOForTest(std::make_shared<FaultStorage>(db));
    }

    void Idle() { Wait([&] { return index->AllFinished(); }, "index idle"); }

    std::vector<SizeType> Heads() {
        std::vector<SizeType> heads;
        Check(index->GetHeadIndexMapping(1, heads), "head mapping");
        std::sort(heads.begin(), heads.end());
        Require(heads.size() >= 2, "fixture needs at least two heads");
        return heads;
    }

};

const char* SearchFaultPoint(const std::string& scenario) {
    if (scenario == "search_s1_store_error") return "storage.multiget.before";
    if (scenario == "search_s1_store_reply_lost") return "storage.multiget.after";
    if (scenario == "search_s1_store_disconnect" || scenario == "search_s1_store_deadline" ||
        scenario == "search_s2_node_crash")
        return "search.tikv.before-posting-rpc";
    if (scenario == "search_s3_dispatch_result_lost") return "search.dispatch.before-send-result";
    if (scenario == "search_s2_resource_rejection") return "search.executor.before-thread";
    throw std::invalid_argument("unknown Search testbench case: " + scenario);
}

std::string Unhex(const std::string& text) {
    Require(text.size() % 2 == 0, "invalid hex");
    std::string result;
    for (size_t i = 0; i < text.size(); i += 2)
        result.push_back(static_cast<char>(std::stoul(text.substr(i, 2), nullptr, 16)));
    return result;
}

#include "SiftSearchTestbench.inc"
#include "SiftInsertTestbench.inc"
#include "SiftSplitTestbench.inc"
#include "SiftMergeTestbench.inc"
#include "SiftHeadSyncTestbench.inc"
#include "EmptyHeadSyncTestbench.inc"
}

int main(int argc, char** argv) {
    try {
        Require(argc == 6, "usage: FailureRecoveryCases MODE PD PREFIX OUTPUT CASE");
        const std::string mode = argv[1], pd = argv[2], prefix = argv[3], scenario = argv[5];
        const fs::path root = argv[4];
        fs::create_directories(root);
        EventsTo(root / (mode + "-events.jsonl"));
        if (mode == "sift-build") SiftBuild(pd, prefix);
        else if (mode == "sift-store-probe") SiftStoreProbe(pd, prefix, root);
        else if (mode == "sift-insert-build") SiftBuild(pd, prefix, kSiftInsertBaseCount);
        else if (mode.rfind("sift-split-", 0) == 0) {
            Require(SiftSplitCase(scenario), "unknown SIFT split case");
            if (mode == "sift-split-driver") SiftSplitDriver(root, scenario);
            else if (mode == "sift-split-inspect") SiftSplitInspect(pd, prefix, root, scenario);
            else if (mode == "sift-split-worker0" || mode == "sift-split-worker1" || mode == "sift-split-worker2")
                SiftMaintenanceWorker(pd, prefix, root, scenario, mode.back()-'0', SiftSplitTask);
            else throw std::runtime_error("unknown SIFT split role");
        }
        else if (mode.rfind("sift-merge-", 0) == 0) {
            Require(SiftMergeCase(scenario), "unknown merge case");
            auto role = mode.substr(11);
            if (role == "driver") SiftSplitDriver(root, scenario);
            else if (role == "inspect") SiftMergeInspect(pd, prefix, root, scenario);
            else if (role == "worker0" || role == "worker1" || role == "worker2")
                SiftMergeWorker(pd, prefix, root, scenario, role.back()-'0');
            else throw std::runtime_error("unknown merge role");
        }
        else if (mode.rfind("empty-hs-", 0) == 0)
            EmptyHeadSync(mode.substr(9), pd, prefix, root);
        else if (mode.rfind("sift-headsync-", 0) == 0) {
            Require(SiftHeadSyncCase(scenario), "unknown HeadSync case");
            auto role = mode.substr(14);
            if (role == "driver") SiftSplitDriver(root, scenario);
            else if (role == "inspect") SiftHeadSyncInspect(pd, prefix, root);
            else if (role == "worker0" || role == "worker1" || role == "worker2")
                SiftHeadSyncWorker(pd, prefix, root, scenario, role.back()-'0');
            else throw std::runtime_error("unknown HeadSync role");
        }
        else if (mode == "sift-insert-driver") SiftInsertDriver(root, SiftInsertKind(scenario));
        else if (mode == "sift-insert-inspect") SiftInsertInspect(pd, prefix, root, SiftInsertKind(scenario));
        else if (mode == "sift-insert-worker0" || mode == "sift-insert-worker1" || mode == "sift-insert-worker2")
            SiftInsertWorker(pd, prefix, root, SiftInsertKind(scenario), mode.back()-'0');
        else if (mode == "sift-driver" || mode == "sift-driver-reopen")
            SiftDriver(root, scenario, mode == "sift-driver-reopen");
        else if (mode.rfind("sift-worker-", 0) == 0) {
            const auto arg = mode.substr(12);
            Require((arg.size() == 1 || (arg.size() == 8 && arg.substr(1) == "-reopen")) &&
                    arg[0] >= '0' && arg[0] <= '2', "invalid sift worker mode");
            SiftWorker(pd, prefix, root, scenario, arg[0] - '0', arg.size() != 1);
        }
        else throw std::runtime_error("unknown mode");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARNESS_ERROR: " << e.what() << '\n';
        return 2;
    }
}
