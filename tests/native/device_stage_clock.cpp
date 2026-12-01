#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace xta_scheduler {
using Id = std::int64_t;
}
#include "device_stage.hpp"

using namespace xta_scheduler;

struct ManualClock {
    static inline Id ticks = 100;
    static std::chrono::nanoseconds now_duration() { return std::chrono::nanoseconds(ticks); }
    static auto now() {
        return std::chrono::time_point<ManualClock, std::chrono::nanoseconds>(now_duration());
    }
};

using Stages = DeviceStageState<ManualClock>;

void require_test(bool passed, const char* reason) {
    if (!passed) throw std::runtime_error(reason);
}

void configure(Stages& stages) {
    ManualClock::ticks = 100;
    stages.apply("configure", {0});
    stages.apply("purpose", {1, 1});
    stages.apply("purpose", {2, 1});
    stages.apply("timing", {1000, 10, 10, 100});
}

int main() {
    Stages admission;
    configure(admission);
    admission.apply("backlog", {1});
    admission.apply("request", {1, 0});
    ManualClock::ticks = 109;
    const Id before_choice = admission.refresh_deadlines();
    require_test(admission.can_infer(0), "worker must be eligible before the age threshold");
    ManualClock::ticks = 111;
    admission.begin_infer(0);
    require_test(admission.next_deadline_ns(before_choice) == 110, "age crossed during dispatch must wake");
    const Id after_choice = admission.refresh_deadlines();
    require_test(admission.next_deadline_ns(after_choice) == 1100, "processed age should not spin");
    ManualClock::ticks = 1101;
    require_test(admission.next_deadline_ns(after_choice) == 1100, "expired sole request must wake");
    const Id after_expiry = admission.refresh_deadlines();
    require_test(admission.next_deadline_ns(after_expiry) == 0, "expired request no longer needs a timer");

    Stages handoff;
    configure(handoff);
    const Id epoch = handoff.apply("run_epoch", {})[0];
    const Id lease = handoff.apply("prepare", {0, 1, epoch, 0})[0];
    require_test(handoff.apply("commit", {0, 1, epoch, lease, 0})[0] != 0, "initial lease");
    handoff.apply("backlog", {1});
    handoff.apply("pressure", {1});
    handoff.apply("request", {2, 0});
    handoff.apply("release", {0, 1, lease});
    ManualClock::ticks = 105;
    const Id before_handoff = handoff.refresh_deadlines();
    ManualClock::ticks = 115;
    require_test(handoff.next_deadline_ns(before_handoff) == 110, "elapsed handoff must wake before expiry");
    const Id after_handoff = handoff.refresh_deadlines();
    require_test(handoff.next_deadline_ns(after_handoff) == 1100, "processed handoff should not spin");
}
