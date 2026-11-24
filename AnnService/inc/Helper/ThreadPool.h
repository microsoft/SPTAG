// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_HELPER_THREADPOOL_H_
#define _SPTAG_HELPER_THREADPOOL_H_

#include <atomic>
#include <deque>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>

namespace SPTAG
{
    namespace Helper
    {
        class ThreadPool
        {
        public:
            class Abort : public IAbortOperation
            {
            private:
              std::atomic<bool> m_stopped;

            public:
                Abort(bool p_status = true) { m_stopped = p_status; }
                ~Abort() {}
                virtual bool ShouldAbort() { return m_stopped; }
                void SetAbort(bool p_status) { m_stopped = p_status; }
            };

            class Job
            {
            public:
                virtual ~Job() {}
                virtual void exec(IAbortOperation* p_abort) = 0;

                virtual void exec(void* p_workspace, IAbortOperation* p_abort) = 0;
            };

            ThreadPool() {}

            ~ThreadPool() 
            {
                std::vector<std::thread> threads;
                {
                    std::lock_guard<std::mutex> lock(m_lock);
                    m_abort.SetAbort(true);
                    threads.swap(m_threads);
                }
                m_cond.notify_all();
                for (auto&& t : threads) t.join();
                while (!m_jobs.empty())
                {
                    delete m_jobs.front();
                    m_jobs.pop_front();
                }
            }

            void init(int numberOfThreads = 1, bool lazy = false)
            {
                std::lock_guard<std::mutex> lock(m_lock);
                m_abort.SetAbort(false);
                m_desiredThreads = (numberOfThreads > 0) ? numberOfThreads : 0;
                if (!lazy)
                {
                    ensureThreadsLocked();
                }
            }

            void add(Job* j)
            {
                {
                    std::lock_guard<std::mutex> lock(m_lock);
                    ensureThreadsLocked();
                    m_jobs.push_back(j);
                }
                m_cond.notify_one();
            }

            void addfront(Job* j)
            {
                {
                    std::lock_guard<std::mutex> lock(m_lock);
                    ensureThreadsLocked();
                    m_jobs.push_front(j);
                }
                m_cond.notify_one();
            }

            bool get(Job*& j)
            {
                std::unique_lock<std::mutex> lock(m_lock);
                while (m_jobs.empty() && !m_abort.ShouldAbort()) m_cond.wait(lock);
                if (!m_abort.ShouldAbort()) {
                    j = m_jobs.front();
                    currentJobs++;
                    m_jobs.pop_front();
                    return true;
                }
                return false;
            }

            size_t jobsize()
            {
                std::lock_guard<std::mutex> lock(m_lock);
                return m_jobs.size();
            }

            inline uint32_t runningJobs() { return currentJobs; }
            bool hasFailed() const
            {
                return m_failed.load();
            }

            inline bool allClear() {
                std::lock_guard<std::mutex> lock(m_lock);
                return currentJobs == 0 && m_jobs.empty();
            }

        protected:
            virtual void startThreadsLocked(int count)
            {
                for (int i = 0; i < count; i++)
                {
                    m_threads.emplace_back([this] {
                        Job *j;
                        while (get(j))
                        {
                            try
                            {
                                j->exec(&m_abort);
                            }
                            catch (std::exception &e)
                            {
                                m_failed = true;
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "ThreadPool: exception in %s %s\n",
                                             typeid(*j).name(), e.what());
                            }
                            delete j;
                            currentJobs--;
                        }
                    });
                }
            }

            void ensureThreadsLocked()
            {
                if (!m_abort.ShouldAbort() && static_cast<int>(m_threads.size()) < m_desiredThreads)
                {
                    startThreadsLocked(m_desiredThreads - static_cast<int>(m_threads.size()));
                }
            }

            int m_desiredThreads = 0;
            std::atomic_uint32_t currentJobs{ 0 };
            std::atomic<bool> m_failed{false};
            std::deque<Job*> m_jobs;
            Abort m_abort;
            std::mutex m_lock;
            std::condition_variable m_cond;
            std::vector<std::thread> m_threads;
        };
    }
}

#endif // _SPTAG_HELPER_THREADPOOL_H_