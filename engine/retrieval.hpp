#pragma once
#include "data.hpp"

#include "affinity.hpp"

namespace rec {

struct Neighbor {
    int user = -1, when = NEVER, shared = 0, anchor_time = NEVER;
    float weight = 0, strongest = 0;

    bool operator<(const Neighbor &other) const {
        return weight == other.weight ? user < other.user : weight > other.weight;
    }
};

struct Candidate {
    int item = 0, hot_rank = 0, local_rank = 0;
    Seen seen;
    Affinity aff;
    int buyers = 0, views = 0, favs = 0, msgs = 0, anchor_users = 0, anchor_msg = 0;
    int near = 0, near_msg = 0, after = 0, before = 0, recent = 0;
    int max_shared = 0, min_gap = 1000 * DAY, last = NEVER;
    float weight = 0, anchor = 0, close = 0, later = 0, fav = 0, msg = 0, best = 0;
    float score = 0, personal = 0, retrieval = 0, pre = 0;
    int last_user = -1;

    void vote(const Event &e, const Neighbor &v, int now) {
        int age = now - e.t, gap = abs(v.when - e.t);
        bool has_anchor = v.anchor_time != NEVER;
        if (last_user != v.user) {
            last_user = v.user;
            ++buyers;
            anchor_users += has_anchor;
            weight += v.weight;
            max_shared = max(max_shared, v.shared);
            best = max(best, v.weight);
            recent += age <= DAY;
            last = max(last, e.t);
        }
        min_gap = min(min_gap, gap);
        float w = v.weight * (0.2f + 0.8f * decay(age, 5 * DAY));
        float close_w = w * decay(gap, 20 * 60);
        if (e.kind == MSG) {
            ++msgs;
            msg += w;
            anchor_msg += has_anchor;
            near_msg += gap <= HOUR;
        }
        if (e.kind == FAV) {
            ++favs;
            fav += w;
        }
        views += e.kind == VIEW;
        after += e.t > v.when;
        before += e.t < v.when;
        near += gap <= 10 * 60;
        close += close_w;
        if (e.t >= v.when)
            later += close_w;
        if (has_anchor)
            anchor += decay(abs(v.anchor_time - e.t), 30 * 60);
    }

    void evaluate(const Item &s, int t, int location) {
        if (seen.last != NEVER) {
            float rec = std::sqrt(decay(t - seen.last, 2 * DAY));
            personal = (0.45f + 2.6f * seen.favs + 0.48f * min(5, seen.views) + 0.6f * (seen.days > 1) +
                        0.01f * min(90, seen.longest)) *
                       rec;
        }
        float ctr = (s.m + 0.35f) / (s.n + 14.f);
        float co = (weight + 1.6f * close + 0.9f * later + 0.28f * anchor + 1.7f * fav + 7.f * msg);
        float cf = co * (0.75f + 16 * ctr) / std::pow(10.f + s.visitors, 0.42f);
        float prior = s.hot / (25.f + s.hot);
        retrieval = cf + 0.35f * prior;
        // Retain personal intent but avoid filling all slots with stale interactions.
        float fresh = std::sqrt(decay(t - s.last, DAY));
        float novelty = 1.f + 0.65f * std::sqrt((s.n24 + 1.f) / (s.n7 + 1.f));
        float co_weighted = (0.6f * retrieval + 0.4f * cf + 0.4f * later / std::sqrt(2.f + s.visitors));
        float intent = std::sqrt(1.f + 0.5f * seen.days + seen.favs);
        float mass = 0.25f + std::sqrt(1.f + weight);
        float strength = co_weighted / mass;
        float contact = (0.5f + msgs) / (buyers + 4.f);
        float rec_hot = 0.15f * prior + 0.04f * std::sqrt(s.hot);
        float recent_score =
            (strength + 0.6f * std::sqrt(later + msg + anchor)) * (0.85f + 1.6f * contact);
        float stale = std::sqrt(decay(t - s.last, DAY * 2));
        if (personal > 0) {
            score = stale * (8.f * personal * intent + 0.15f * rec_hot + 0.3f * min(4.f, recent_score) +
                             1.2f * decay(seen.item_rank, 12));
        } else {
            score = fresh * novelty * (recent_score + rec_hot);
        }
        if (s.loc == location)
            score *= 1.5f;
    }
};

struct Context {
    const Snapshot &db;
    const Label &q;
    int t, group, loc;
    Range user;
    Behavior b;
    unordered_map<int, Seen> profile;
    unordered_map<int, int> loc_counts;
    unordered_map<int, Candidate> candidates;
    vector<int> seeds;
    int views = 0, favs = 0, msgs = 0, same = 0, same_f = 0, same_m = 0, same_day = 0;
    int same_cat = 0, last_msg = NEVER, last_fav = NEVER, distinct = 0;
    int n_neighbors = 0, anchor_pos = 0, anchor_gap = 0;
    float sum_weights = 0;

    Context(const Snapshot &snapshot, const Label &label)
        : db(snapshot), q(label), t(db.t), group(db.items[q.anchor].group), loc(db.items[q.anchor].loc),
          user(db.users[q.user_idx]) {
        profile.reserve(min(500, user.end - user.start));
        candidates.reserve(1024);
        seeds.push_back(q.anchor);
        int rank = 0;
        for (int j = user.start; j < user.end; ++j) {
            auto &e = db.d.events[j];
            int i = e.item;
            int dt = j == user.start ? t - e.t : db.d.events[j - 1].t - e.t;
            if (i == q.anchor && e.t == q.time && e.kind == VIEW) {
                anchor_pos = j - user.start;
                anchor_gap = dt;
            }
            auto &p = profile[i];
            int g = db.items[i].group;
            if (!g)
                g = e.group;
            views += e.kind == VIEW;
            favs += e.kind == FAV;
            msgs += e.kind == MSG;
            if (cat(g) == cat(group)) {
                ++same_cat;
                if (p.last == NEVER && i != q.anchor && seeds.size() < MAX_SEEDS)
                    seeds.push_back(i);
            }
            if (g == group) {
                ++rank;
                ++same;
                if (p.last == NEVER)
                    ++distinct;
                if (e.kind == FAV) {
                    ++same_f;
                    last_fav = max(last_fav, e.t);
                }
                if (e.kind == MSG) {
                    ++same_m;
                    last_msg = max(last_msg, e.t);
                }
                same_day += t - e.t <= DAY;
                ++loc_counts[db.items[i].loc];
                int prev = j + 1 == user.end ? 1000 * DAY : e.t - db.d.events[j + 1].t;
                b.observe(p, e, dt, prev, t, rank, distinct, same_m);
            }
            p.add(e, rank, dt, t);
        }
        for (const auto &[i, p] : profile) {
            if (db.items[i].group == group)
                b.summarize(p, db.items[i]);
            if (eligible(i))
                add(i).seen = p;
        }
    }

    bool eligible(int i) const {
        if (i == q.anchor || db.items[i].group != group)
            return false;
        auto it = profile.find(i);
        return it == profile.end() || !it->second.msgs;
    }
    Candidate &add(int i) {
        auto &c = candidates[i];
        c.item = i;
        return c;
    }

    void collaborative() {
        unordered_map<int, Neighbor> near;
        near.reserve(1000);
        // Item -> buyers -> candidate items. Seed popularity normalization
        // downweights coincidences on extremely high-traffic listings.
        for (int i : seeds) {
            const auto &stat = db.items[i];
            auto &p = profile.at(i);
            float strength = 1 + 0.5f * (i == q.anchor) + 0.4f * min(2, p.favs) +
                             0.7f * min(1, p.msgs) + 0.2f * min(2, p.views - 1);
            if (stat.group != group)
                strength *= 0.42f;
            strength *= std::sqrt(decay(t - p.last, 2 * DAY)) / std::sqrt(1.f + stat.visitors / 50.f);
            int stop = min(db.offsets[i + 1], db.offsets[i] + (i == q.anchor ? 500 : 160));
            for (int j = db.offsets[i]; j < stop; ++j) {
                auto x = db.visitors[j];
                if (x.user == q.user_idx)
                    continue;
                float w = strength * std::sqrt(decay(abs(p.last - x.t), 7 * DAY));
                auto &n = near[x.user];
                n.user = x.user;
                n.weight += w;
                ++n.shared;
                if (n.strongest < w) {
                    n.strongest = w;
                    n.when = x.t;
                }
                if (i == q.anchor)
                    n.anchor_time = x.t;
            }
        }
        vector<Neighbor> nn;
        nn.reserve(near.size());
        for (auto &[u, n] : near) {
            auto r = db.users[u];
            n.weight *= (1.f + 0.3f * min(8, n.shared - 1)) / std::sqrt(1.f + (r.end - r.start) / 90.f);
            nn.push_back(n);
        }
        top(nn, 320, std::less<Neighbor>());
        n_neighbors = nn.size();
        for (auto &n : nn) {
            sum_weights += n.weight;
            auto r = db.users[n.user];
            // Long profiles: take a time window around the matching interaction.
            if (r.end - r.start > 280) {
                auto pos = std::lower_bound(db.d.events.begin() + r.start, db.d.events.begin() + r.end,
                                            n.when, [](const Event &e, int ts) { return e.t > ts; }) -
                           db.d.events.begin();
                r.start = max(r.start, min(int(pos) - 140, r.end - 280));
                r.end = r.start + 280;
            }
            for (int k = r.start; k < r.end; ++k) {
                auto &e = db.d.events[k];
                if (e.group != group || !eligible(e.item))
                    continue;
                add(e.item).vote(e, n, t);
            }
        }
    }

    void popular() {
        int j = 0;
        for (int i : db.groups[group].items) {
            if (eligible(i))
                add(i).hot_rank = ++j;
            if (j == 100)
                break;
        }
        if (j < 10 && db.groups[group].size > db.groups[group].items.size()) {
            // Rare pathological case of >246 previous contacts.
            for (int i = 0; i < int(db.items.size()) && candidates.size() < 10; ++i)
                if (eligible(i))
                    add(i);
        }
        auto it = db.local.find(local_group(group, loc));
        if (it != db.local.end()) {
            int k = 0;
            for (int i : it->second.items) {
                if (eligible(i))
                    add(i).local_rank = ++k;
                if (k == 45)
                    break;
            }
        }
    }
    vector<Candidate *> pool() {
        collaborative();
        popular();
        vector<Candidate *> out;
        out.reserve(candidates.size());
        for (auto &[i, c] : candidates) {
            c.evaluate(db.items[i], t, loc);
            out.push_back(&c);
        }
        return out;
    }
};
} // namespace rec
