// Local include(s).
#include "fiber_pool.hpp"

// Boost.Fiber include(s).
#include <boost/fiber/algo/shared_work.hpp>
#include <boost/fiber/fiber.hpp>
#include <boost/version.hpp>

// System include(s).
#include <latch>
#include <memory>
#include <thread>

namespace traccc {
fiber_pool::fiber_pool(int nFibers) {
    m_threads.reserve(static_cast<std::size_t>(nFibers));
    m_fiber_schedulers.resize(static_cast<std::size_t>(nFibers));
    /// initialize fiber scheduler for sharing fiber queues with workers
    boost::fibers::use_scheduling_algorithm<boost::fibers::algo::shared_work>(
        true);  /// suspend fiber scheduler on the calling thread
    const auto latch = std::make_shared<std::latch>(nFibers);
    for (int i = 0; i < nFibers; ++i) {
        m_threads.emplace_back([this, i, latch]() {
            /// Each worker thread initializes its own fiber scheduler
            /// This code is taken from boost::fibers::use_scheduling_algorithm
            /// but stores a handle to the algorithm for later notification
            auto alg_ptr = new boost::fibers::algo::shared_work(
                true);  /// `new` as in
                        /// boost::fibers::use_scheduling_algorithm
                        /// implementation
            m_fiber_schedulers.at(i) = alg_ptr;
#if BOOST_VERSION < 108400
            boost::fibers::context::active()->get_scheduler()->set_algo(
                alg_ptr);
#else
            boost::fibers::initialize_thread(
                alg_ptr, boost::fibers::make_stack_allocator_wrapper<
                             boost::fibers::default_stack>());
#endif
            latch->count_down();  /// signal that this thread has initialized
                                  /// its fiber scheduler
            std::unique_lock<boost::fibers::mutex> lock(
                m_mutex);  /// suspend main fiber until destruction
            m_cv.wait(lock, [this] { return m_shutdown_flag.test(); });
        });
    }
    latch
        ->wait();  /// wait for all threads to initialize their fiber schedulers
}

fiber_pool::~fiber_pool() {
    m_shutdown_flag.test_and_set();
    m_cv.notify_all();
}

}  // namespace traccc
