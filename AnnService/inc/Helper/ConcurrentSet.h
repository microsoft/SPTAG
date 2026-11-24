// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_HELPER_CONCURRENTSET_H_
#define _SPTAG_HELPER_CONCURRENTSET_H_

#include "inc/Core/Common/ResidentHashMap.h"
#include <array>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _MSC_VER
#ifdef TBB
#include <tbb/concurrent_unordered_map.h>
#include <tbb/concurrent_queue.h>
#include <tbb/concurrent_unordered_set.h>
#include <tbb/concurrent_priority_queue.h>
#else
#include <unordered_set>
#include <unordered_map>
#include <queue>
#endif // TBB
#else
#include <concurrent_unordered_map.h>
#include <concurrent_queue.h>
#include <concurrent_unordered_set.h>
#include <concurrent_priority_queue.h>
#endif // _MSC_VER

#ifdef FOLLY
#include <folly/concurrency/ConcurrentHashMap.h>
#endif // FOLLY

namespace SPTAG
{
    namespace Helper
    {
        namespace Concurrent
        {
#ifndef _MSC_VER
#ifdef TBB
            template <typename T>
            using ConcurrentSet = tbb::concurrent_unordered_set<T>;

            template <typename K, typename V>
            using ConcurrentMap = tbb::concurrent_unordered_map<K, V>;

            template <typename T>
            using ConcurrentQueue = tbb::concurrent_queue<T>;

            template <typename T>
            using ConcurrentPriorityQueue = tbb::concurrent_priority_queue<T>;
#else
            template <typename T>
            class ConcurrentSet
            {
                typedef typename std::unordered_set<T>::iterator iterator;

            public:
                ConcurrentSet() { m_lock.reset(new std::shared_timed_mutex); }

                ~ConcurrentSet() {}

                size_t size() const
                {
                    std::shared_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.size();
                }

                size_t count(const T& key) const
                {
                    std::shared_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.count(key);
                }

                std::pair<iterator, bool> insert(const T& key)
                {
                    std::unique_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.insert(key);
                }

            private:
                std::unique_ptr<std::shared_timed_mutex> m_lock;
                std::unordered_set<T> m_data;
            };

            template <typename K, typename V>
            class ConcurrentMap
            {
                typedef typename std::unordered_map<K, V>::iterator iterator;

            public:
                ConcurrentMap(int capacity = 8) { m_lock.reset(new std::shared_timed_mutex); m_data.reserve(capacity); }

                ~ConcurrentMap() {}

                void swap(ConcurrentMap& other)
                {
                    std::unique_lock<std::shared_timed_mutex> first(*m_lock, std::defer_lock);
                    std::unique_lock<std::shared_timed_mutex> second(*other.m_lock, std::defer_lock);
                    std::lock(first, second);
                    m_data.swap(other.m_data);
                }

                iterator find(const K& k) const
                {
                    std::shared_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.find(k);
                }

                iterator begin() const noexcept
                {
                    std::shared_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.begin();
                }

                iterator end() const noexcept
                {
                    std::shared_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.end();
                }

                V& operator[] (const K& k)
                {
                    std::unique_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data[k];
                }

                size_t unsafe_erase(const K& k)
                {
                    std::unique_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.erase(k);
                }

                template<class P>
                std::pair<iterator, bool> insert(P&& v)
                {
                    std::unique_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.insert(v);
                }

                void clear()
                {
                    std::unique_lock<std::shared_timed_mutex> lock(*m_lock);
                    m_data.clear();
                }
                
                size_t size() const
                {
                    std::shared_lock<std::shared_timed_mutex> lock(*m_lock);
                    return m_data.size();
                }

            private:
                std::unique_ptr<std::shared_timed_mutex> m_lock;
                std::unordered_map<K, V> m_data;
            };

            template <typename T>
            class ConcurrentQueue
            {
            public:

                ConcurrentQueue() {}

                ~ConcurrentQueue() {}

                void push(const T& j)
                {
                    std::lock_guard<std::mutex> lock(m_lock);
                    m_queue.push(j);
                }

                bool try_pop(T& j)
                {
                    std::lock_guard<std::mutex> lock(m_lock);
                    if (m_queue.empty()) {
                        return false;
                    }
                    j = m_queue.front();
                    m_queue.pop();
                    return true;
                }

            protected:
                std::mutex m_lock;
                std::queue<T> m_queue;
            };

            template <typename T>
            class ConcurrentPriorityQueue 
            {
            public:
                ConcurrentPriorityQueue() {}
                ~ConcurrentPriorityQueue() {}

            size_t size() const {
                std::lock_guard<std::mutex> lock(m_lock);
                return m_queue.size();
            }

            void push(const T& value) {
                std::lock_guard<std::mutex> lock(m_lock);
                m_queue.push(value);
            }

            bool try_pop(T& value) {
                std::lock_guard<std::mutex> lock(m_lock);
                if (m_queue.empty()) {
                    return false;
                }
                value = m_queue.top();
                m_queue.pop();
                return true; 
            }

            private:
                std::mutex m_lock;
                std::priority_queue<T> m_queue;
            };
#endif // TBB
#else
            template <typename T>
            using ConcurrentSet = Concurrency::concurrent_unordered_set<T>;

            template <typename K, typename V>
            using ConcurrentMap = Concurrency::concurrent_unordered_map<K, V>;
            
            template <typename T>
            using ConcurrentQueue = Concurrency::concurrent_queue<T>;

            template <typename T>
            using ConcurrentPriorityQueue = Concurrency::concurrent_priority_queue<T>;
#endif

#ifdef FOLLY
            template <typename K, typename V>
            using ConcurrentHashMap = folly::ConcurrentHashMap<K, V>;
#else
            template <typename K, typename V>
            class ConcurrentHashMap {
                using Map = std::unordered_map<K, V>;
                using StoredEntry = std::pair<K, V>;
                using Snapshot = std::vector<StoredEntry>;
                static constexpr size_t kShardCount = 64;

                struct Shard {
                    mutable std::shared_timed_mutex lock;
                    Map data;
                };

            public:
                // Single-key lookups keep an inline value copy (zero heap allocation);
                // full-table iteration snapshots entries so iterators outlive lock release.
                class iterator {
                public:
                    using iterator_category = std::forward_iterator_tag;
                    using value_type = StoredEntry;
                    using difference_type = std::ptrdiff_t;
                    using pointer = const StoredEntry*;
                    using reference = const StoredEntry&;

                    iterator() = default;
                    explicit iterator(StoredEntry entry) : m_single(std::move(entry)) {}
                    explicit iterator(std::shared_ptr<Snapshot> entries) : m_entries(std::move(entries)) {}

                    reference operator*() const {
                        return m_single.has_value() ? *m_single : (*m_entries)[m_position];
                    }
                    pointer operator->() const { return &(**this); }

                    iterator& operator++() {
                        if (m_single.has_value()) m_single.reset();
                        else if (m_entries && m_position < m_entries->size()) ++m_position;
                        return *this;
                    }
                    iterator operator++(int) {
                        auto previous = *this;
                        ++(*this);
                        return previous;
                    }

                    bool operator==(const iterator& other) const {
                        if (AtEnd() || other.AtEnd()) return AtEnd() && other.AtEnd();
                        if (m_entries || other.m_entries) {
                            return m_entries == other.m_entries && m_position == other.m_position;
                        }
                        return m_single == other.m_single;
                    }
                    bool operator!=(const iterator& other) const { return !(*this == other); }

                private:
                    bool AtEnd() const {
                        return !m_single.has_value() && (!m_entries || m_position >= m_entries->size());
                    }

                    std::optional<StoredEntry> m_single;
                    std::shared_ptr<Snapshot> m_entries;
                    size_t m_position = 0;
                };

                using const_iterator = iterator;

                iterator find(const K& k) const
                {
                    const auto& shard = GetShard(k);
                    std::shared_lock<std::shared_timed_mutex> lock(shard.lock);
                    auto found = shard.data.find(k);
                    return found == shard.data.end() ? end() : iterator(StoredEntry(found->first, found->second));
                }

                iterator begin() const
                {
                    std::array<std::shared_lock<std::shared_timed_mutex>, kShardCount> locks;
                    size_t total = 0;
                    for (size_t i = 0; i < kShardCount; ++i) {
                        locks[i] = std::shared_lock<std::shared_timed_mutex>(m_shards[i].lock);
                        total += m_shards[i].data.size();
                    }
                    if (total == 0) return end();
                    auto snapshot = std::make_shared<Snapshot>();
                    snapshot->reserve(total);
                    for (size_t i = 0; i < kShardCount; ++i) {
                        for (const auto& entry : m_shards[i].data) {
                            snapshot->emplace_back(entry.first, entry.second);
                        }
                    }
                    return iterator(std::move(snapshot));
                }

                iterator end() const noexcept
                {
                    return iterator();
                }

                template <typename Key, typename Value>
                std::pair<iterator, bool> insert_or_assign(Key&& k, Value&& v)
                {
                    auto& shard = GetShard(k);
                    std::unique_lock<std::shared_timed_mutex> lock(shard.lock);
                    auto result = shard.data.insert_or_assign(std::forward<Key>(k), std::forward<Value>(v));
                    return {iterator(StoredEntry(result.first->first, result.first->second)), result.second};
                }

                template <typename Key, typename Value>
                bool assign_if_equal(Key&& k, const V& expected, Value&& desired)
                {
                    auto& shard = GetShard(k);
                    std::unique_lock<std::shared_timed_mutex> lock(shard.lock);
                    auto iter = shard.data.find(k);
                    if (iter != shard.data.end() && iter->second == expected) {
                        iter->second = std::forward<Value>(desired);
                        return true;
                    }
                    return false;
                }

                template <typename Key, typename Value, typename Predicate>
                bool assign_if(Key&& k, Value&& desired, Predicate&& predicate)
                {
                    auto& shard = GetShard(k);
                    std::unique_lock<std::shared_timed_mutex> lock(shard.lock);
                    auto iter = shard.data.find(k);
                    if (iter != shard.data.end() && predicate(iter->second)) {
                        iter->second = std::forward<Value>(desired);
                        return true;
                    }
                    return false;
                }

                size_t erase(const K& k)
                {
                    auto& shard = GetShard(k);
                    std::unique_lock<std::shared_timed_mutex> lock(shard.lock);
                    return shard.data.erase(k);
                }

                template <class P>
                std::pair<iterator, bool> insert(P&& v)
                {
                    auto& shard = GetShard(v.first);
                    std::unique_lock<std::shared_timed_mutex> lock(shard.lock);
                    auto result = shard.data.insert(std::forward<P>(v));
                    return {iterator(StoredEntry(result.first->first, result.first->second)), result.second};
                }

                void clear()
                {
                    std::array<std::unique_lock<std::shared_timed_mutex>, kShardCount> locks;
                    for (size_t i = 0; i < kShardCount; ++i) {
                        locks[i] = std::unique_lock<std::shared_timed_mutex>(m_shards[i].lock);
                    }
                    for (size_t i = 0; i < kShardCount; ++i) {
                        m_shards[i].data.clear();
                    }
                }

                size_t size() const
                {
                    size_t total = 0;
                    for (size_t i = 0; i < kShardCount; ++i) {
                        std::shared_lock<std::shared_timed_mutex> lock(m_shards[i].lock);
                        total += m_shards[i].data.size();
                    }
                    return total;
                }

            private:
                Shard& GetShard(const K& k) noexcept {
                    return m_shards[std::hash<K>{}(k) & (kShardCount - 1)];
                }
                const Shard& GetShard(const K& k) const noexcept {
                    return m_shards[std::hash<K>{}(k) & (kShardCount - 1)];
                }

                std::array<Shard, kShardCount> m_shards;
            };
#endif
        }
    }
}
#endif // _SPTAG_HELPER_CONCURRENTSET_H_
