// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "inc/FailureTestStorage.h"
#include <iostream>

using namespace SPTAG;
using namespace SPTAG::FailureTest;

// A spy only for decorator unit tests; integration cases use actual TiKV.
class StorageSpy final : public Helper::KeyValueIO {
public:
    int batches = 0;
    int merges = 0;
    int puts = 0;
    SizeType mergedKey = -1;
    SizeType storedKey = -1;
    std::string storedValue;
    std::vector<SizeType> batchKeys;
    std::vector<std::string> batchValues;
    std::chrono::microseconds lastTimeout{0};
    std::vector<Helper::AsyncReadRequest>* lastRequests = nullptr;
    ErrorCode result = ErrorCode::Success;
    void ShutDown() override {}
    ErrorCode Get(SizeType, std::string*, const std::chrono::microseconds&,
                  std::vector<Helper::AsyncReadRequest>*) override { return result; }
    ErrorCode MultiGet(const std::vector<SizeType>&, std::vector<std::string>*,
                       const std::chrono::microseconds&,
                       std::vector<Helper::AsyncReadRequest>*) override { return result; }
    ErrorCode Put(SizeType key, const std::string& value, const std::chrono::microseconds& timeout,
                  std::vector<Helper::AsyncReadRequest>* requests) override {
        ++puts;
        lastTimeout = timeout;
        lastRequests = requests;
        if (result == ErrorCode::Success) {
            storedKey = key;
            storedValue = value;
        }
        return result;
    }
    ErrorCode Merge(SizeType key, const std::string&, const std::chrono::microseconds&,
                    std::vector<Helper::AsyncReadRequest>*, int& size) override {
        ++merges;
        mergedKey = key;
        size = 1;
        return result;
    }
    ErrorCode MultiMerge(const std::vector<SizeType>& keys, const std::vector<std::string>& values,
                         const std::chrono::microseconds& timeout,
                         std::vector<Helper::AsyncReadRequest>* requests, std::vector<int>& sizes) override {
        ++batches;
        batchKeys = keys;
        batchValues = values;
        lastTimeout = timeout;
        lastRequests = requests;
        sizes.assign(keys.size(), 42);
        if (keys.size() != values.size()) return ErrorCode::Undefined;
        return result;
    }
    ErrorCode Delete(SizeType) override { return result; }
};

int main() {
    try {
        auto spy = std::make_shared<StorageSpy>();
        FaultStorage io(spy);
        std::vector<SizeType> keys{1, 2};
        std::vector<std::string> values{"a", "b"};
        std::vector<int> sizes;
        auto run = [&] { return io.MultiMerge(keys, values, MaxTimeout, nullptr, sizes); };
        auto require = [](bool value, const char* message) {
            if (!value) throw std::runtime_error(message);
        };
        require(run() == ErrorCode::Success && spy->batches == 1 && spy->merges == 0,
                "decorator changed backend batching");
        require(spy->batchKeys == keys && spy->batchValues == values &&
                sizes == std::vector<int>({42, 42}), "decorator changed batch arguments or output");
        Faults().Arm({"storage.multimerge.before", -1, 1, Action::Fail});
        require(run() == ErrorCode::DiskIOFail && spy->batches == 1,
                "before failure executed backend");
        Faults().Reset();
        Faults().Arm({"storage.multimerge.after", -1, 1, Action::Fail});
        require(run() == ErrorCode::DiskIOFail && spy->batches == 2,
                "lost response did not follow a real successful operation");
        Faults().Reset();
        spy->result = ErrorCode::Key_NotFound;
        Faults().Arm({"storage.multimerge.after", -1, 1, Action::Fail});
        require(run() == ErrorCode::Key_NotFound && !Faults().Triggered(),
                "backend error was replaced by a synthetic success boundary");
        Faults().Reset();
        spy->result = ErrorCode::Success;
        Faults().Arm({"storage.multimerge.partial", -1, 1, Action::Fail});
        require(run() == ErrorCode::Fail && spy->merges == 1 && spy->mergedKey == keys.front() &&
                spy->batches == 3 && sizes == std::vector<int>({1, 0}),
                "partial fault must commit only the first key without dispatching the batch");
        Faults().Reset();
        spy->result = ErrorCode::Key_NotFound;
        Faults().Arm({"storage.multimerge.partial", -1, 1, Action::Fail});
        require(run() == ErrorCode::Key_NotFound && spy->merges == 2 && spy->batches == 3,
                "partial fault must preserve an underlying merge error");
        Faults().Reset();
        spy->result = ErrorCode::Success;
        keys.resize(1);
        values.resize(1);
        Faults().Arm({"storage.multimerge.partial", -1, 1, Action::Fail});
        require(run() == ErrorCode::Success && !Faults().Triggered() &&
                spy->merges == 2 && spy->batches == 4,
                "single-key call must retain normal batch behavior");
        Faults().Reset();
        keys = {1, 2};
        values.clear();
        Faults().Arm({"storage.multimerge.partial", -1, 1, Action::Fail});
        require(run() == ErrorCode::Undefined && !Faults().Triggered() &&
                spy->merges == 2 && spy->batches == 5,
                "partial model bypassed backend validation for mismatched inputs");
        Faults().Reset();

        const auto timeout = std::chrono::microseconds(12345);
        Faults().Arm({"storage.put.before", 7, 1, Action::Fail});
        require(io.Put(7, "not-written", timeout, nullptr) == ErrorCode::DiskIOFail &&
                spy->puts == 0 && spy->storedKey == -1, "before fault changed stored state");
        Faults().Reset();
        Faults().Arm({"storage.put.after", 7, 1, Action::Fail});
        require(io.Put(7, "durable-value", timeout, nullptr) == ErrorCode::DiskIOFail &&
                spy->puts == 1 && spy->storedKey == 7 && spy->storedValue == "durable-value" &&
                spy->lastTimeout == timeout && spy->lastRequests == nullptr,
                "after fault lost side effects or changed forwarded arguments");
        Faults().Reset();
        std::cout << "FailureStorageAPI tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
