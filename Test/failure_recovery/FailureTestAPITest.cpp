// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "inc/FailureTestAPI.h"

#include <atomic>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace SPTAG::FailureTest;

static void Require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

int main() {
    try {
        Controller controller;
        controller.Arm({"write", 7, 2, Action::Fail});
        Require(!controller.Hit("other", 7), "wrong point triggered");
        Require(!controller.Hit("write", 8), "wrong subject triggered");
        Require(!controller.Hit("write", 7), "wrong occurrence triggered");
        Require(controller.Hit("write", 7), "selected occurrence did not trigger");
        Require(!controller.Hit("write", 7), "one-shot triggered twice");
        Require(controller.Triggered(), "missing trigger evidence");

        controller.Reset();
        Require(controller.Events().empty() && !controller.Triggered(), "reset retained rule evidence");
        std::vector<Event> recorded;
        controller.SetEventSink([&](const Event& event) { recorded.push_back(event); });
        auto pause = controller.ArmScoped({"boundary", 19, 1, Action::Pause});
        // Same point and subject on an unrelated task must not consume the rule.
        Require(!controller.Hit("boundary", 19), "unbound task matched");
        std::atomic<bool> completed{false};
        bool pauseReturnedFailure = true;
        std::thread worker([&] {
            pauseReturnedFailure = pause.Track([&] { return controller.Hit("boundary", 19); });
            completed = true;
        });
        const bool paused = pause.WaitForPausedOrFinished() == WaitResult::Paused;
        const bool blocked = !completed.load();
        bool rejectedWhilePaused = false;
        try { controller.Reset(); }
        catch (const std::logic_error&) { rejectedWhilePaused = true; }
        if (paused) pause.Resume();
        worker.join();
        Require(paused && blocked && completed, "pause/resume handshake failed");
        Require(rejectedWhilePaused, "reset accepted a paused caller");
        Require(!pauseReturnedFailure, "pause fabricated an operation failure");
        Require(controller.Events().size() == 2, "wrong event count");
        Require(recorded.size() == 2 && !recorded.front().injected && recorded.back().injected &&
                recorded.back().ruleId != 0 && recorded.back().point == "boundary" &&
                recorded.back().subject == 19 &&
                recorded.back().sequence == controller.Events().back().sequence,
                "event sink did not receive recorded trigger evidence");
        controller.SetEventSink({});
        controller.Reset();
        controller.Hit("after-reset");
        Require(recorded.size() == 2, "removed sink still received events");
        Require(controller.Events().size() == 1 &&
                controller.Events().front().sequence > recorded.back().sequence,
                "reset broke event sequence ordering");

        controller.Arm({"cancelled", -1, 1, Action::Fail});
        bool rejectedWhileArmed = false;
        try { controller.Arm({"replacement", -1, 1, Action::Fail}); }
        catch (const std::logic_error&) { rejectedWhileArmed = true; }
        Require(rejectedWhileArmed, "active rule was silently replaced");
        controller.Reset();
        Require(!controller.Hit("cancelled") && !controller.Triggered(), "reset did not cancel rule");

        auto miss = controller.ArmScoped({"missing", -1, 1, Action::Pause});
        try { miss.Track([] { throw std::runtime_error("task failed before boundary"); }); }
        catch (const std::runtime_error&) {}
        Require(miss.WaitForPausedOrFinished() == WaitResult::FinishedWithoutHit,
                "task exit before wait was lost");
        Require(!miss.Bind([&] { return controller.Hit("missing"); }), "late hit survived task exit");

        auto cancelled = controller.ArmScoped({"boundary", -1, 1, Action::Pause});
        std::thread blockedWorker([&] { cancelled.Track([&] { controller.Hit("boundary"); }); });
        auto observed = cancelled.WaitForPausedOrFinished();
        miss.Cancel(); // old handle cannot release the new generation
        cancelled.Cancel();
        blockedWorker.join();
        Require(observed == WaitResult::Paused && cancelled.Triggered() &&
                cancelled.WaitForPausedOrFinished() == WaitResult::Cancelled,
                "cancel failed to release blocked attempt");

        auto pending = controller.ArmScoped({"boundary", -1, 1, Action::Pause});
        pending.Cancel();
        Require(pending.WaitForPausedOrFinished() == WaitResult::Cancelled &&
                !pending.Track([&] { return controller.Hit("boundary"); }),
                "cancelled rule accepted a late worker");

        int reads = 0;
        auto snapshot = InspectState("quiescent", [&] {
            ++reads;
            return std::vector<std::pair<std::string, std::string>>{{"b", "2"}, {"a", "1"}};
        });
        Require(reads == 1 && snapshot.values.front().first == "a", "unstable snapshot");
        Require(Hex(std::string("\0\xff", 2)) == "00ff", "binary evidence encoding failed");
        bool rejected = false;
        try { controller.Arm({"", -1, 0, Action::Fail}); }
        catch (const std::invalid_argument&) { rejected = true; }
        Require(rejected, "invalid rule accepted");
        std::cout << "FailureTestAPI tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
