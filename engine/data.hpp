#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rec {

using std::abs;
using std::max;
using std::min;
using std::string;
using std::unordered_map;
using std::unordered_set;
using std::vector;
using Path = std::filesystem::path;

constexpr int HOUR = 3600, DAY = 24 * HOUR, NEVER = -1000 * DAY, K = 100;
constexpr int VIEW = 0, FAV = 1, MSG = 2;
static_assert(sizeof(int) == 4 && sizeof(float) == 4);

inline auto origin = std::chrono::steady_clock::now();
inline double elapsed() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - origin).count();
}
template <typename T> vector<T> read_file(const Path &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() % sizeof(T))
        throw std::runtime_error("Bad input: " + path.string());
    vector<T> out(file.tellg() / sizeof(T));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(out.data()), out.size() * sizeof(T)))
        throw std::runtime_error("Short read: " + path.string());
    return out;
}

template <typename T, typename C> void top(vector<T> &a, size_t limit, C cmp) {
    if (a.size() > limit) {
        std::nth_element(a.begin(), a.begin() + limit, a.end(), cmp);
        a.resize(limit);
    }
    std::sort(a.begin(), a.end(), cmp);
}
template <typename F> void parallel_for(int n, int threads, int step, F func) {
    std::atomic<int> next{0};
    vector<std::thread> pool;
    for (int worker = 0; worker < threads; ++worker)
        pool.emplace_back([&] {
            while (true) {
                int pos = next.fetch_add(step);
                if (pos >= n)
                    break;
                for (int i = pos; i < min(pos + step, n); ++i)
                    func(i);
            }
        });
    for (auto &thread : pool)
        thread.join();
}

struct Event {
    int user, item, t, kind, group, loc;
};

struct Query {
    int user, item, t, number;
};

struct Active {
    int item, group, loc;
};

struct Range {
    int start, end;
};

struct Label {
    int user_idx, anchor, time, number;
    vector<int> targets;
    int cold = 0;
};

struct Data {
    vector<int> ids;
    vector<Event> events;
    vector<Range> users;
    explicit Data(const Path &work)
        : ids(read_file<int>(work / "ids.bin")), events(read_file<Event>(work / "events.bin")) {
        int n = events.size();
        for (int i = 0, j; i < n; i = j) {
            j = i + 1;
            while (j < n && events[j].user == events[i].user)
                ++j;
            users.push_back({i, j});
        }
        std::cerr << elapsed() << "s loaded " << events.size() << " events for " << users.size()
                  << " users\n";
    }
};

inline bool valid(int g) { return (g & 255) != 0; }

inline int cat(int g) { return g >> 8; }

inline uint64_t local_group(int g, int loc) { return (uint64_t(g) << 32) | uint32_t(loc); }

inline float decay(int seconds, int scale) { return 1.f / (1.f + float(seconds) / scale); }

struct Item {
    int group = 0, loc = 0, first = 0, last = NEVER, last_f = NEVER, last_m = NEVER;
    int n = 0, f = 0, m = 0, h = 0, n6 = 0, f6 = 0, m6 = 0, n24 = 0, f24 = 0, m24 = 0, n7 = 0, f7 = 0,
        m7 = 0;
    int visitors = 0, fresh = 0, day_users = 0, recent_users = 0, week_users = 0;
    int near = 0, half = 0, interested = 0, interested_24 = 0;
    int single = 0, final = 0;
    float attention = 0, dwell = 0;
    float hot = 0;

    void add(const Event &e, int age) {
        if (e.t > last) {
            group = e.group;
            loc = e.loc;
            last = e.t;
        }
        first = min(first, e.t);
        int fav = e.kind == FAV, msg = e.kind == MSG;
        ++n;
        f += fav;
        m += msg;
        if (fav)
            last_f = max(e.t, last_f);
        if (msg)
            last_m = max(e.t, last_m);
        if (age <= 7 * DAY) {
            ++n7;
            f7 += fav;
            m7 += msg;
            if (age <= DAY) {
                ++n24;
                f24 += fav;
                m24 += msg;
                if (age <= 6 * HOUR) {
                    ++n6;
                    f6 += fav;
                    m6 += msg;
                    h += (age <= HOUR);
                    near += age <= 900;
                    half += age <= 2 * HOUR;
                }
            }
        }
    }

    void popularity(int t) {
        if (!n)
            return;
        float contact = (m + 0.6f) / (n + 20.f);
        float trend = h + 0.45f * n6 + 0.19f * n24 + 0.045f * n7 + 0.007f * n;
        float interest =
            m6 * 7 + m24 * 3 + 0.75f * m7 + 0.16f * m + 1.6f * f6 + 0.55f * f24 + 0.15f * f7;
        hot = (trend * (0.6f + 24 * contact) + interest + 0.15f) * std::sqrt(decay(t - last, DAY));
    }
};
// For each seed item retain one record per buyer. Preserve the latest encounter.
struct Visitor {
    int user, t, first, kind;
};

struct Group {
    vector<int> items;
    size_t size = 0, observed = 0;

    void select_hot(const vector<Item> &it, size_t limit) {
        size = items.size();
        top(items, limit,
            [&](int a, int b) { return it[a].hot == it[b].hot ? a < b : it[a].hot > it[b].hot; });
    }
};

struct Snapshot {
    const Data &d;
    const int t;
    vector<Range> users;
    vector<Item> items;
    vector<int> offsets;
    vector<Visitor> visitors;
    vector<Group> groups;
    int category_code[256]{};
    unordered_map<uint64_t, Group> local;
    vector<Label> queries;
    int all_queries = 0;

    Snapshot(const Data &data, int cutoff, int threads, const Path &work)
        : d(data), t(cutoff), users(data.users), items(data.ids.size()), groups(65536) {
        // Only this prefix in time is made visible to retrieval and ranking.
        vector<int> previous(items.size(), -1);
        for (int u = 0; u < int(users.size()); ++u) {
            auto &range = users[u];
            while (range.start < range.end && d.events[range.start].t >= t)
                ++range.start;
            for (int j = range.start; j < range.end; ++j) {
                auto &e = d.events[j];
                Item &s = items[e.item];
                s.add(e, t - e.t);
                if (previous[e.item] != u) {
                    previous[e.item] = u;
                    s.visitors++;
                }
            }
        }
        std::cerr << elapsed() << "s stats cutoff=" << t << "\n";
        // Never consult the final catalog for historical activity or metadata.
        if (t == 0) {
            for (auto &s : items)
                s.group = 0;
            for (auto x : read_file<Active>(work / "active.bin")) {
                items[x.item].group = x.group;
                items[x.item].loc = x.loc;
            }
        }
        offsets.resize(items.size() + 1);
        for (int i = 0; i < int(items.size()); ++i) {
            auto &s = items[i];
            offsets[i + 1] = offsets[i] + s.visitors;
            if (!valid(s.group))
                continue;
            category_code[cat(s.group)] = 1;
            s.popularity(t);
            groups[s.group].items.push_back(i);
            if (s.n) {
                ++groups[s.group].observed;
                local[local_group(s.group, s.loc)].items.push_back(i);
            }
        }
        // Numeric codes depend only on categories observable at this cutoff.
        for (int i = 1; i < 256; ++i)
            category_code[i] += category_code[i - 1];
        previous.assign(items.size(), -1);
        visitors.resize(offsets.back());
        vector<int> cursor = offsets;
        for (int u = 0; u < int(users.size()); ++u) {
            for (int j = users[u].start; j < users[u].end; ++j) {
                auto &e = d.events[j];
                auto &s = items[e.item];
                if (previous[e.item] == u) {
                    auto &v = visitors[cursor[e.item] - 1];
                    v.first = e.t;
                    if (!v.kind && e.kind)
                        ++s.interested;
                    v.kind = max(v.kind, e.kind);
                    continue;
                }
                int age = t - e.t;
                previous[e.item] = u;
                s.fresh += age <= HOUR;
                s.recent_users += age <= 6 * HOUR;
                s.day_users += age <= DAY;
                s.week_users += age <= 7 * DAY;
                s.interested += e.kind > 0;
                s.interested_24 += (e.kind && age <= DAY);
                int depth = users[u].end - users[u].start;
                s.attention += 1.f / std::sqrt(float(depth));
                s.single += depth < 5;
                s.final += j == users[u].start;
                if (j > users[u].start)
                    s.dwell += min(300, d.events[j - 1].t - e.t);
                visitors[cursor[e.item]++] = {u, e.t, e.t, e.kind};
            }
        }
        vector<Group *> parts;
        for (auto &g : groups)
            if (!g.items.empty())
                parts.push_back(&g);
        for (auto &[key, g] : local)
            parts.push_back(&g);
        parallel_for(parts.size(), threads, 4, [&](int j) { parts[j]->select_hot(items, 256); });
        parallel_for(items.size(), threads, 3000, [&](int i) {
            if (items[i].visitors < 2)
                return;
            std::sort(visitors.begin() + offsets[i], visitors.begin() + offsets[i + 1],
                      [](Visitor a, Visitor b) { return a.t != b.t ? a.t > b.t : a.user < b.user; });
        });
        if (t == 0)
            test_queries(work);
        else
            past_queries();
        std::cerr << elapsed() << "s indexed " << visitors.size() << " edges, " << queries.size()
                  << " queries retained out of " << all_queries << "\n";
    }

    void test_queries(const Path &work) {
        int u = 0;
        for (auto q : read_file<Query>(work / "query.bin")) {
            while (u < int(users.size()) && d.events[users[u].start].user < q.user)
                ++u;
            if (u == int(users.size()) || d.events[users[u].start].user != q.user ||
                !valid(items[q.item].group) || q.t >= t)
                throw std::runtime_error("Invalid test anchor");
            queries.push_back({u, q.item, q.t, q.number, {}});
        }
        all_queries = queries.size();
    }

    void past_queries() {
        // One latest eligible view per user/group. Future events ONLY provide labels.
        for (int u = 0; u < int(users.size()); ++u) {
            Range b = users[u];
            if (b.start == b.end || d.events[b.start].t < t - 6 * HOUR)
                continue;
            unordered_map<int, int> anchors;
            for (int j = b.start; j < b.end && d.events[j].t >= t - 6 * HOUR; ++j) {
                auto &e = d.events[j];
                int g = items[e.item].group;
                if (e.kind == VIEW && valid(g))
                    anchors.emplace(g, j);
            }
            all_queries += anchors.size();
            if (anchors.empty())
                continue;
            unordered_set<int> messages;
            for (int j = b.start - 1; j >= d.users[u].start && d.events[j].t < t + DAY; --j) {
                auto &e = d.events[j];
                if (e.kind == MSG)
                    messages.insert(e.item);
            }
            if (messages.empty())
                continue;
            for (int j = b.start; j < b.end; ++j)
                if (d.events[j].kind == MSG)
                    messages.erase(d.events[j].item);
            for (auto [g, j] : anchors) {
                auto &a = d.events[j];
                Label q{u, a.item, a.t, -1, {}};
                for (int i : messages) {
                    if (i == q.anchor)
                        continue;
                    if (items[i].n) {
                        if (items[i].group == g)
                            q.targets.push_back(i);
                    } else {
                        // Only the inclusive sensitivity analysis uses a cold item's
                        // category/region at message time. This never changes the pool.
                        for (int k = b.start - 1; k >= d.users[u].start && d.events[k].t < t + DAY;
                             --k) {
                            auto &e = d.events[k];
                            if (e.kind == MSG && e.item == i) {
                                q.cold += e.group == g;
                                break;
                            }
                        }
                    }
                }
                if (!q.targets.empty() || q.cold)
                    queries.push_back(std::move(q));
            }
        }
    }
};
} // namespace rec
