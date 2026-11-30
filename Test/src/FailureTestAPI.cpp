// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "inc/FailureTestAPI.h"

#include <algorithm>
#include <stdexcept>

namespace SPTAG::FailureTest {

enum class Phase { Armed, Paused, Released, Finished, Cancelled };
struct RuleState {
    Rule rule;
    std::uint64_t id;
    bool scoped;
    Phase phase = Phase::Armed;
    bool triggered = false;
    std::uint64_t matches = 0;
};
static thread_local const RuleState* boundRule = nullptr;

std::shared_ptr<RuleState> Controller::Install(Rule rule, bool scoped) {
    if (rule.point.empty() || rule.occurrence == 0)
        throw std::invalid_argument("failpoint needs a name and a positive occurrence");
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_active && (m_active->phase == Phase::Paused || m_active->phase == Phase::Armed))
        throw std::logic_error("failpoint already active");
    m_active = std::make_shared<RuleState>(RuleState{std::move(rule), ++m_ruleId, scoped});
    return m_active;
}

void Controller::Arm(Rule rule) {
    if (rule.action == Action::Pause)
        throw std::invalid_argument("pause needs an owned rule handle");
    Install(std::move(rule), false);
}
RuleHandle Controller::ArmScoped(Rule rule) {
    return {*this, Install(std::move(rule), true)};
}
RuleHandle Controller::ArmIsolated(Rule rule) {
    return {*this, Install(std::move(rule), false)};
}

bool Controller::Hit(const char* point, std::int64_t subject) {
    std::unique_lock<std::mutex> lock(m_mutex);
    auto state = m_active; // pinned even if another attempt starts after Resume
    const bool eligible = state && state->phase == Phase::Armed &&
        (!state->scoped || boundRule == state.get());
    const bool inject = eligible && state->rule.point == point &&
        (state->rule.subject == -1 || state->rule.subject == subject) &&
        ++state->matches == state->rule.occurrence;
    Event event{++m_sequence, point, subject, inject, eligible ? state->id : 0};
    m_events.push_back(event);
    // The sink is serialized with the event sequence. It must not re-enter us.
    if (m_sink) m_sink(event);
    if (!inject) return false;
    state->triggered = true;
    if (state->rule.action == Action::Fail) {
        state->phase = Phase::Released;
        return true;
    }
    state->phase = Phase::Paused;
    m_cv.notify_all();
    m_cv.wait(lock, [&] { return state->phase != Phase::Paused; });
    return false;
}

RuleHandle::RuleHandle(Controller& owner, std::shared_ptr<RuleState> state)
    : m_owner(&owner), m_state(std::move(state)) {}
RuleHandle::~RuleHandle() { Cancel(); }
RuleHandle& RuleHandle::operator=(RuleHandle&& other) noexcept {
    if (this != &other) {
        Cancel();
        m_owner = other.m_owner;
        m_state = std::move(other.m_state);
    }
    return *this;
}
RuleHandle::Binding::Binding(const RuleHandle& rule) : previous(boundRule) {
    if (!rule.m_state) throw std::logic_error("empty rule handle");
    boundRule = rule.m_state.get();
}
RuleHandle::Binding::~Binding() { boundRule = previous; }

WaitResult RuleHandle::WaitForPausedOrFinished() const {
    if (!m_state || m_state->rule.action != Action::Pause)
        throw std::logic_error("waiting requires a pause rule");
    std::unique_lock<std::mutex> lock(m_owner->m_mutex);
    m_owner->m_cv.wait(lock, [&] { return m_state->phase != Phase::Armed; });
    switch (m_state->phase) {
    case Phase::Paused: return WaitResult::Paused;
    case Phase::Finished: return WaitResult::FinishedWithoutHit;
    case Phase::Cancelled: return WaitResult::Cancelled;
    default: throw std::logic_error("pause was already released");
    }
}

void RuleHandle::Resume() const {
    if (!m_state) throw std::logic_error("empty rule handle");
    std::lock_guard<std::mutex> lock(m_owner->m_mutex);
    if (m_state->phase != Phase::Paused) throw std::logic_error("rule is not paused");
    m_state->phase = Phase::Released;
    m_owner->m_cv.notify_all();
}
void RuleHandle::Cancel() const {
    if (!m_state) return;
    std::lock_guard<std::mutex> lock(m_owner->m_mutex);
    if (m_state->phase == Phase::Armed || m_state->phase == Phase::Paused) {
        m_state->phase = Phase::Cancelled;
        m_owner->m_cv.notify_all();
    }
}
void RuleHandle::Finish() const {
    if (!m_state) throw std::logic_error("empty rule handle");
    std::lock_guard<std::mutex> lock(m_owner->m_mutex);
    if (m_state->phase == Phase::Armed) {
        m_state->phase = Phase::Finished;
        m_owner->m_cv.notify_all();
    }
}
bool RuleHandle::Triggered() const {
    if (!m_state) throw std::logic_error("empty rule handle");
    std::lock_guard<std::mutex> lock(m_owner->m_mutex);
    return m_state->triggered;
}

void Controller::Reset() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_active && m_active->phase == Phase::Paused)
        throw std::logic_error("resume paused operation before reset");
    if (m_active && m_active->phase == Phase::Armed) {
        m_active->phase = Phase::Cancelled;
        m_cv.notify_all();
    }
    m_active.reset();
    m_events.clear();
}

std::vector<Event> Controller::Events() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_events;
}

bool Controller::Triggered() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_active && m_active->triggered;
}

void Controller::SetEventSink(std::function<void(const Event&)> sink) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_sink = std::move(sink);
}

Controller& Faults() {
    static Controller controller;
    return controller;
}

bool Hit(const char* point, std::int64_t subject) {
    return Faults().Hit(point, subject);
}

Snapshot InspectState(const std::string& boundary,
                      const std::function<std::vector<std::pair<std::string, std::string>>()>& reader) {
    if (boundary.empty() || !reader) throw std::invalid_argument("inspection needs boundary and reader");
    Snapshot result{boundary, reader()};
    std::sort(result.values.begin(), result.values.end());
    return result;
}

std::string Hex(const std::string& bytes) {
    static const char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(bytes.size() * 2);
    for (unsigned char c : bytes) {
        result.push_back(digits[c >> 4]);
        result.push_back(digits[c & 15]);
    }
    return result;
}

} // namespace SPTAG::FailureTest
