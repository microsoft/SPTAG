// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace SPTAG::FailureTest {

enum class Action { Fail, Pause };

struct Rule {
    std::string point;
    // -1 matches any subject; occurrence is one-based.
    std::int64_t subject = -1;
    std::uint64_t occurrence = 1;
    Action action = Action::Fail;
};

struct Event {
    std::uint64_t sequence;
    std::string point;
    std::int64_t subject;
    bool injected;
    std::uint64_t ruleId; // zero for calls outside the active operation
};

enum class WaitResult { Paused, FinishedWithoutHit, Cancelled };
struct RuleState;
class Controller;

// Keep the handle and controller alive until all bound work has joined.
class RuleHandle {
public:
    RuleHandle() = default;
    RuleHandle(RuleHandle&& other) noexcept = default;
    RuleHandle& operator=(RuleHandle&& other) noexcept;
    RuleHandle(const RuleHandle&) = delete;
    ~RuleHandle();
    WaitResult WaitForPausedOrFinished() const;
    void Resume() const;
    void Cancel() const;
    bool Triggered() const;
    void Finish() const; // actual task exit, not submission/ACK

    // Bind individual callbacks if the attempt crosses executor threads.
    template <class F> decltype(auto) Bind(F&& work) const {
        Binding scope(*this);
        return std::forward<F>(work)();
    }
    // Bind the task entry and publish its completion, including exceptional exit.
    template <class F> decltype(auto) Track(F&& work) const {
        struct Completion {
            const RuleHandle& rule;
            ~Completion() { rule.Finish(); }
        } completion{*this};
        return Bind(std::forward<F>(work));
    }

private:
    friend class Controller;
    RuleHandle(Controller& owner, std::shared_ptr<RuleState> state);
    struct Binding {
        explicit Binding(const RuleHandle& rule);
        ~Binding();
        const RuleState* previous;
    };
    Controller* m_owner = nullptr;
    std::shared_ptr<RuleState> m_state;
};

class Controller {
public:
    // Process-isolated one-shot failures. Use handles for execution control.
    void Arm(Rule rule);
    RuleHandle ArmScoped(Rule rule);
    // For dedicated processes running exactly one attempt without a propagated task ID.
    RuleHandle ArmIsolated(Rule rule);
    // Fail returns true. Pause returns false after Resume().
    bool Hit(const char* point, std::int64_t subject = -1);
    // Clear evidence after all tasks have been joined. Never releases a paused task.
    void Reset();
    std::vector<Event> Events() const;
    bool Triggered() const;
    // Serialized with event recording; the sink must not re-enter this controller.
    void SetEventSink(std::function<void(const Event&)> sink);

private:
    friend class RuleHandle;
    std::shared_ptr<RuleState> Install(Rule rule, bool scoped);
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::shared_ptr<RuleState> m_active;
    std::uint64_t m_ruleId = 0;
    std::uint64_t m_sequence = 0;
    std::vector<Event> m_events;
    std::function<void(const Event&)> m_sink;
};

Controller& Faults();
bool Hit(const char* point, std::int64_t subject = -1);

// Read-only evidence. The caller must establish a quiescent boundary; this
// function deliberately neither drains work nor calls SaveIndex/Checkpoint.
struct Snapshot {
    std::string boundary;
    std::vector<std::pair<std::string, std::string>> values;
};
Snapshot InspectState(const std::string& boundary,
                      const std::function<std::vector<std::pair<std::string, std::string>>()>& reader);
std::string Hex(const std::string& bytes);

} // namespace SPTAG::FailureTest
