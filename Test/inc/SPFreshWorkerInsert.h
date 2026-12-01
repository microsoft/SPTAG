// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once
#include "inc/Core/SPANN/Distributed/DistributedProtocol.h"
#include <chrono>

namespace SPFreshTest {
// The benchmark batch executor has no returned status. Keep its actual
// completion policy shared; tests must not translate a failing flush for it.
template <typename Execute>
SPTAG::SPANN::DispatchResult ExecuteWorkerInsert(const SPTAG::SPANN::DispatchCommand& cmd, Execute run) {
    const auto start = std::chrono::high_resolution_clock::now();
    run();
    SPTAG::SPANN::DispatchResult result;
    result.m_dispatchId = cmd.m_dispatchId;
    result.m_round = cmd.m_round;
    result.m_status = SPTAG::SPANN::DispatchResult::Status::Success;
    result.m_wallTime = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start).count() / 1000000.0;
    return result;
}
}
