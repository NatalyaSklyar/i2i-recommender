#pragma once
#include "traits.hpp"

namespace extended {

struct Edge {
    int index, time, first, kind, prior;
};

struct Audience {
    int root = 0, head = 0;
};

struct PairStat {
    int n = 0, session = 0, contact = 0;
    float weight = 0, short_gap = 0, current = 0, direct = 0;
};

struct UserStats {
    int volume = 0, n = 0, fav = 0, msg = 0, recent = 0;
    int last = NEVER;
    float loyalty = 0, activity = 0;
};

struct ItemGraph {
    const LocalIntent &p;
    const Context &c;
    Matrix &x;
    const Snapshot &db;
    int now;
    unordered_map<int, Audience> users;
    vector<Edge> edges;
    // The local graph uses only other buyers. There are no target markers
    // on nodes or edges. Each listing contributes at most one edge per visitor.
    struct Seed {
        int item, t, kind;
        float idf, help, session, intent, depth;
    };
    vector<Seed> seed;
    vector<PairStat> pairs;
    using Grid = std::array<std::array<float, K>, K>;
    Grid weights{};

    explicit ItemGraph(const LocalIntent &intent) : p(intent), c(p.c), x(p.x), db(c.db), now(c.t) {
        seed.reserve(p.seeds.size());
        for (int i : p.seeds) {
            auto &u = c.profile.at(i);
            const auto &s = db.items[i];
            int k = u.msgs ? MSG : u.favs ? FAV : VIEW;
            float age = std::sqrt(decay(now - u.last, DAY));
            float depth = (1 + .3f * min(4, u.views) + .5f * (u.repeats > 0));
            float idf = 1.f / std::sqrt(s.visitors + 1.f);
            float help = (k == MSG   ? 3.5f
                          : k == FAV ? 2.1f
                                     : 1) *
                         age * depth * (s.group != c.group ? .3f : 1.f);
            seed.push_back({i, u.last, k, idf, help, decay(abs(c.q.time - u.last), 900), age, depth});
        }
        pairs.resize(p.n * seed.size());
        users.reserve(3600);
        edges.reserve(5000);
    }

    void add(int item, int index, bool root) {
        int stop = min(db.offsets[item + 1], db.offsets[item] + (root ? (index ? 280 : 600) : 220));
        for (int j = db.offsets[item]; j < stop; ++j) {
            auto &v = db.visitors[j];
            if (v.user == c.q.user_idx)
                continue;
            auto &bucket = users[v.user];
            int &ptr = root ? bucket.root : bucket.head;
            edges.push_back({index, v.t, v.first, v.kind, ptr});
            ptr = edges.size();
        }
    }
    UserStats describe(int user) const {
        auto r = db.users[user];
        UserStats s;
        s.volume = r.end - r.start;
        s.last = db.d.events[r.start].t;
        int stop = min(r.end, r.start + 112);
        for (int j = r.start; j < stop; ++j) {
            auto &e = db.d.events[j];
            if (e.group != c.group)
                continue;
            ++s.n;
            s.fav += e.kind == FAV;
            s.msg += e.kind == MSG;
            s.recent += e.t >= now - DAY;
        }
        s.loyalty = float(s.n + 1) / (stop - r.start + 2);
        s.activity = 1 / std::sqrt(1.f + s.n + 0.035f * s.volume);
        return s;
    }

    void connect(const Audience &list, const UserStats &u, const Edge &v) {
        const int i = v.index;
        auto &r = x[i];
        int item = p.keys[i];
        auto &s = db.items[item];
        int age = now - v.time;
        int vcount = min(220, s.visitors);
        float frac = 1.f / (vcount + .5f);
        float dt = decay(age, 2 * DAY);
        float weight = u.activity;
        float act = v.kind == MSG ? 3.0f : v.kind == FAV ? 1.7f : 1.0f;
        r[crowd_contact_group] += frac * (u.msg > 0);
        r[crowd_saver_group] += frac * (u.fav > 0);
        r[crowd_active_group] += frac * (u.recent > 0);
        r[crowd_group_depth] += frac * u.n;
        r[crowd_same_group] += frac * u.loyalty;
        r[crowd_focused] += frac * (u.loyalty > .6f);
        r[crowd_short] += frac * (u.n <= 4);
        r[crowd_total_weight] += weight;
        r[crowd_depth_weight] += weight * frac;
        r[crowd_engagement] += weight * frac * act;
        r[crowd_last_active] += frac * decay(now - u.last, DAY);
        r[crowd_active_same] += frac * (u.last == v.time);
        r[crowd_conversion_rate] += frac * float(u.msg) / (u.n + 1);
        r[crowd_repeated_views] += frac * (v.first + 30 < v.time);
        r[crowd_group_retention] += frac * (v.first + 6 * HOUR < v.time);
        r[crowd_diversity] += frac * (u.n + 2.0f) / (u.volume + 8);
        r[crowd_new_since_my_visit] += frac * (v.first > c.q.time);
        int ncommon = 0, near = 0;
        float interest = 0, relevance = 0, reliability = 0, forward = 0, instant = 0, prior = 0;
        int newest = NEVER;
        bool sent = false, liked = false;
        for (int j = list.root; j; j = edges[j - 1].prior) {
            auto &e = edges[j - 1];
            auto &a = seed[e.index];
            if (a.item == item)
                continue;
            int gap = min(min(abs(e.time - v.time), abs(e.time - v.first)),
                          min(abs(e.first - v.time), abs(e.first - v.first)));
            int diff = v.time - e.time;
            ++ncommon;
            newest = max(newest, e.time);
            bool same = gap <= 1800;
            near += same;
            sent |= e.kind == MSG;
            liked |= e.kind == FAV;
            float short_w = decay(gap, 300);
            float sim = decay(abs(e.time - a.t), 2 * DAY);
            float level = a.help * a.idf * (e.kind == MSG ? 2.4f : e.kind == FAV ? 1.6f : 1.f);
            interest += level;
            relevance += level * (.12f + .6f * short_w + .28f * sim);
            reliability += a.idf;
            float context = weight * level * act;
            if (diff >= 0)
                forward += level * short_w;
            else
                prior += level * short_w;
            instant += level * decay(gap, 15);
            r[crowd_nearest_5m] += gap <= 300 ? context : 0;
            r[crowd_recent_forward] += diff > 0 ? context * dt * short_w : 0;
            r[crowd_visit_near] += abs(v.time - a.t) < HOUR ? context : 0;
            r[crowd_matching_days] += gap < DAY ? context : 0;
            r[crowd_overlap_day] += gap < DAY && age < DAY ? context : 0;
            r[crowd_direct_first] += v.first > e.time ? context * short_w : 0;
            r[crowd_near_session] += same ? context * sim : 0;
            r[crowd_intent_session] += same && a.kind ? context : 0;
            r[crowd_near_pair] += same && v.kind ? context : 0;
            r[crowd_compatibility] += sim * context * a.session;
            r[crowd_next_day] += diff > 0 && diff < DAY ? context * (1.f - short_w) : 0;
            r[crowd_intent_and_new] += v.first > a.t && diff > 0 ? context : 0;
            auto &z = pairs[i * seed.size() + e.index];
            ++z.n;
            z.session += same;
            z.contact += v.kind == MSG;
            z.weight += weight;
            z.short_gap += short_w * weight;
            z.current += dt * weight;
            z.direct += short_w * weight * (diff >= 0 ? 1.f : .25f);
        }
        if (ncommon) {
            float adjusted = weight * (.5f + std::sqrt(float(ncommon)));
            float exceed = weight * weight * ncommon;
            r[crowd_weight] += adjusted;
            r[crowd_max_weight] = max(r[crowd_max_weight], adjusted);
            r[crowd_rare] += reliability * weight;
            r[crowd_weighted_rare] += interest * interest * weight;
            r[crowd_shared_recent] += adjusted * dt;
            r[crowd_new_shared] += adjusted * (v.first > c.q.time);
            r[crowd_forward] += weight * forward;
            r[crowd_forward_rare] += weight * forward * reliability;
            r[crowd_reverse] += weight * prior;
            r[crowd_active] += weight * dt * interest * act;
            r[crowd_shared_contacts] += weight * sent * act;
            r[crowd_shared_favourites] += weight * liked * act;
            r[crowd_shared_saved_with_contact] += weight * (liked || sent) * (v.kind > 0);
            r[crowd_demand_excess] += exceed * act;
            r[crowd_demand_share] += frac * adjusted;
            r[crowd_converted_share] += frac * adjusted * (v.kind > 0);
            r[crowd_latest_share] += frac * (v.time >= newest);
            r[crowd_terminal_share] += frac * (v.time == u.last);
            r[crowd_close_group] += weight * weight * near * near;
            r[crowd_strength_sum] += relevance * act * weight;
            r[crowd_strength_minute] += instant * weight * act;
        } else
            r[crowd_unexplained] += frac * weight;
        // A two-step walk on the candidate projection of the bipartite graph.
        for (int j = list.head; j; j = edges[j - 1].prior) {
            auto &u2 = edges[j - 1];
            int h = u2.index;
            if (i == h)
                continue;
            int diff = v.time - u2.time;
            int gap = abs(diff);
            float close = decay(gap, 1200);
            float w = weight * (.3f + .7f * close);
            weights[i][h] += w;
            r[walk_contacts] += w * ((v.kind == MSG) + (u2.kind == MSG));
            r[walk_contact_speed] += w * (v.kind == MSG) * close;
            r[walk_sessions] += w * (gap <= 1800);
            r[walk_forward] += w * (diff >= 0);
            r[walk_recent] += w * dt;
            r[walk_inbound_intent] += w * (u2.kind > 0);
            r[walk_outbound_intent] += w * (v.kind > 0);
            r[walk_contact_concentration] += w * (v.kind && u2.kind);
        }
    }

    void summarize(int i) {
        auto &r = x[i];
        auto &s = db.items[p.keys[i]];
        float norm = 1 / std::sqrt(s.visitors + 1.f);
        for (int j = 0; j < int(seed.size()); ++j) {
            auto &z = pairs[i * seed.size() + j];
            if (!z.n)
                continue;
            auto &a = seed[j];
            auto &t = db.items[a.item];
            float score = a.idf * norm * z.weight;
            float boost = score * a.help;
            r[crowd_pair_count] += 1;
            r[crowd_pair_sum] += boost;
            r[crowd_pair_best] = max(r[crowd_pair_best], boost);
            r[crowd_pair_session] += a.idf * norm * z.short_gap * a.help;
            r[crowd_pair_contacts] += a.idf * norm * z.contact * a.help;
            r[crowd_pair_saves] += a.kind == FAV ? boost : 0;
            if (!j) {
                r[crowd_pair_anchor] = score;
                r[crowd_pair_anchor_recent] = a.idf * norm * z.current;
                r[crowd_pair_anchor_prior] = a.idf * norm * z.direct;
            }
            r[crowd_pair_instant] += a.idf * norm * z.direct * a.intent;
            r[crowd_pair_recency] += a.idf * norm * z.current * a.session;
            r[crowd_pair_coverage] += z.n / (s.visitors + 1.f);
            r[crowd_pair_lift] += score * score;
            r[crowd_pair_tfidf] += z.weight * a.idf * a.idf * a.intent;
            r[crowd_pair_tversky] += float(z.n) / (2 + .25f * t.visitors + .75f * s.visitors);
            r[crowd_pair_nearest] += a.session * score;
        }
        float mass = 0;
        for (int j = 0; j < p.n; ++j)
            mass += weights[i][j];
        r[walk_mass] = mass;
        for (int k = walk_contacts; k <= walk_outbound_intent; ++k)
            r[k] /= (mass + .1f);
        for (int j = 0; j < p.n; ++j) {
            float w = weights[i][j];
            if (w <= 0)
                continue;
            auto &o = db.items[p.keys[j]];
            float blend = w * norm / std::sqrt(o.visitors + 1.f);
            float share = w / (mass + .1f);
            r[walk_top5] += j < 5 ? blend : 0;
            r[walk_top20] += j < 20 ? blend : 0;
            r[walk_proximity] += blend;
            r[walk_peak] = max(r[walk_peak], blend);
            r[walk_squares] += blend * blend;
            r[walk_entropy] -= share * std::log(share);
            r[walk_popularity] += share * std::log1p(float(o.visitors));
            if (c.profile.count(p.keys[j]))
                r[walk_warm] += blend;
            else
                r[walk_novel] += blend;
            r[walk_k3] += j < 3 ? share : 0;
            r[walk_k10] += j < 10 ? share : 0;
            r[walk_above] += j < i ? share : 0;
            r[walk_strongest] = max(r[walk_strongest], share);
            r[walk_relevance] += blend / std::sqrt(float(j + 1));
            r[walk_reach] += share * decay(now - o.last, DAY);
            r[walk_trend] += share * (o.n24 + .5f) / (o.n7 + 1.f);
            r[walk_smoothed_conversion] += share * (o.m + .3f) / (o.visitors + 5.f);
            r[walk_ego] += share * x[j][crowd_strength_sum];
            r[walk_degree] += 1;
            r[walk_coverage] += j < 10;
        }
        r[walk_residual] = (s.m + .3f) / (5 + s.visitors) - r[walk_smoothed_conversion];
    }

    void run() {
        for (int i = 0; i < p.n; ++i)
            add(p.keys[i], i, false);
        for (int i = 0; i < int(seed.size()); ++i)
            add(seed[i].item, i, true);
        for (auto &[u, list] : users) {
            if (!list.head)
                continue;
            auto stats = describe(u);
            for (int j = list.head; j; j = edges[j - 1].prior)
                connect(list, stats, edges[j - 1]);
        }
        for (int i = 0; i < p.n; ++i)
            summarize(i);
        for (int i = 0; i < p.n; ++i) {
            for (int j = 0; j < p.n; ++j)
                x[i][walk_pagerank] += weights[i][j] * x[j][crowd_pair_sum] / (x[j][walk_mass] + .5f);
        }
    }
};
} // namespace extended
