#pragma once
#include "behavior.hpp"
#include <array>

namespace rec {

// Sparse dot products between a candidate and the buyer's intent signals.
// Nodes are items and edges correspond to a distinct common buyer.
struct Pair {
    int buyers = 0, both = 0, sent = 0, within_hour = 0;
    float proximity = 0, short_gap = 0, forward = 0, recent = 0;
};

struct Affinity {
    float cosine = 0, best = 0, anchor = 0, sum = 0, fav = 0, contact = 0, recent = 0, nearest = 0;
    float short_sum = 0, short_max = 0, forward = 0, lifetime = 0, short_anchor = 0;
    float joint = 0, joint_msg = 0, anchor_joint = 0, max_joint = 0, recent_common = 0;
    float momentum = 0, quality = 0, next = 0, from_save = 0, from_msg = 0;
    int pairs = 0, buyers = 0, multi = 0, within = 0, shared = 0, max_pair = 0, fresh = 0, intent = 0;
    int last_match = NEVER, best_pos = 0, last_send = NEVER, newest = NEVER, min_dt = 1000 * DAY;
    // Fresh supply relative to the anchor and the buyer's own visit.
    int after = 0, new_after = 0, new_day = 0, msg_after = 0, msg_since = 0, after_mine = 0;
    int returns = 0, turn = 0, after_match = 0, recent_msg = 0;
    float recent_activity = 0, fresh_contact = 0, close_contact = 0, unseen = 0, recent_intent = 0;
    float matched = 0, intent_score = 0, msg_intent = 0, affinity = 0, direct = 0, best_overlap = 0;
    float best_intent = 0, new_pairs = 0, next_session = 0, match_time = 0, same_interest = 0;
    float session = 0, popular = 0, unlikely = 0, profile_score = 0, seed_mass = 0;
    int sessions = 0, in_order = 0, same_time = 0, contact_sessions = 0, within_hour = 0;
    float cross_anchor = 0, simultaneous = 0, same_sequence = 0, lift = 0, rapid = 0;
    float weighted_mass = 0, precision = 0, visitor_mass = 0;
    float high_lift = 0, short_context = 0;
};

constexpr int MAX_SEEDS = 48;
struct Link {
    int seed, time, kind, prev;
};

struct AffinityGraph {
    const Snapshot &db;
    const Label &q;
    const unordered_map<int, Seen> &profile;
    const vector<int> &seeds;
    vector<Link> links;
    struct Intent {
        int kind, time;
        float idf, recent, focus;
    };
    std::array<Intent, MAX_SEEDS> intent{};
    unordered_map<int, int> start;

    AffinityGraph(const Snapshot &snapshot, const Label &label, const unordered_map<int, Seen> &p,
                  const vector<int> &keys)
        : db(snapshot), q(label), profile(p), seeds(keys) {
        start.reserve(1200);
        links.reserve(1600);
        for (int k = 0; k < int(seeds.size()); ++k) {
            int i = seeds[k];
            const auto &p = profile.at(i);
            float focus = 1.f + 0.5f * min(p.views, 3) + 1.5f * (p.favs > 0) + 3.f * (p.msgs > 0);
            float idf = 1.f / std::sqrt(3.f + db.items[i].visitors);
            float recent = std::sqrt(decay(db.t - p.last, 6 * HOUR));
            intent[k] = {p.msgs ? MSG : p.favs ? FAV : VIEW, p.last, idf, recent, focus};
            int end = min(db.offsets[i + 1], db.offsets[i] + (k == 0 ? 1000 : 350));
            for (int j = db.offsets[i]; j < end; ++j) {
                auto &v = db.visitors[j];
                if (v.user == q.user_idx)
                    continue;
                int &s = start[v.user];
                links.push_back({k, v.t, v.kind, s});
                s = links.size();
            }
        }
    }

    Affinity compute(int item) const {
        Affinity f;
        std::array<Pair, MAX_SEEDS> co{};
        auto mine = profile.find(item);
        int last = mine == profile.end() ? q.time : mine->second.last;
        int end = min(db.offsets[item + 1], db.offsets[item] + 600);
        for (int j = db.offsets[item]; j < end; ++j) {
            auto &v = db.visitors[j];
            if (v.user == q.user_idx)
                continue;
            f.newest = max(f.newest, v.t);
            int age = db.t - v.t;
            float freshness = decay(age, 6 * HOUR);
            f.momentum += freshness * freshness * (v.kind == MSG ? 5.f : v.kind == FAV ? 2.f : 1.f);
            f.after += v.t > q.time;
            f.new_after += v.first > q.time;
            f.after_mine += v.t > last;
            f.new_day += v.first >= db.t - DAY;
            f.msg_after += v.kind == MSG && v.t > q.time;
            f.msg_since += v.kind == MSG && v.t > last;
            f.returns += v.t - v.first > 3600;
            f.turn += v.t - v.first > DAY;
            f.recent_msg += v.kind == MSG && age < DAY;
            f.recent_activity += decay(age, 1800);
            f.unseen += decay(db.t - v.first, HOUR);
            if (v.kind == MSG)
                f.fresh_contact += decay(age, HOUR);
            if (v.kind)
                f.recent_intent += freshness;
            auto it = start.find(v.user);
            if (it == start.end())
                continue;
            auto user = db.users[v.user];
            float reliability = 1 / std::sqrt(1.f + (user.end - user.start) / 40.f);
            int common = 0;
            float tight = 0, interest = 0, sum = 0, recent = 0;
            int local = 0, ordered = 0, saved = 0;
            for (int l = it->second; l; l = links[l - 1].prev) {
                auto &link = links[l - 1];
                int k = link.seed;
                if (seeds[k] == item)
                    continue;
                auto &z = co[k];
                int dt = v.t - link.time;
                int gap = min(abs(dt), abs(v.first - link.time));
                float short_w = decay(gap, 90);
                float close = decay(gap, 30 * 60) * reliability;
                ++z.buyers;
                ++common;
                auto &p = intent[k];
                float temporal = decay(abs(p.time - link.time), 12 * HOUR);
                float affinity = p.focus * p.recent * p.idf;
                float alignment = short_w * affinity;
                float weight = affinity * (link.kind == MSG ? 2.5f : link.kind == FAV ? 1.5f : 1.f);
                interest += weight;
                sum += p.idf;
                recent += temporal * p.idf;
                if (gap <= 900) {
                    ++local;
                    ordered += dt >= 0;
                    saved += p.kind > 0;
                    f.contact_sessions += v.kind == MSG && link.kind == MSG;
                    if (!k)
                        f.direct += reliability * short_w;
                }
                f.same_time += dt == 0;
                f.simultaneous += dt == 0 ? affinity : 0.f;
                f.match_time += temporal * weight;
                f.same_interest += p.kind > 0 && link.kind > 0 ? affinity : 0.f;
                f.next_session += dt > 0 ? alignment * reliability : 0.f;
                f.session += alignment;
                f.rapid += short_w * temporal;
                if (v.kind == MSG)
                    f.msg_intent += weight;
                if (v.t > q.time && link.time < q.time)
                    f.cross_anchor += weight;
                f.short_context += affinity * short_w * temporal;
                if (v.kind == MSG && gap < 120)
                    f.close_contact += weight;
                if (p.kind > 0)
                    f.precision += p.idf * reliability * short_w;
                f.weighted_mass += p.idf * reliability;
                z.both += v.kind && link.kind;
                z.sent += v.kind == MSG;
                z.proximity += close;
                z.short_gap += short_w;
                z.forward += dt >= 0 ? close : 0;
                z.recent += close * freshness;
                z.within_hour += gap <= HOUR;
                f.min_dt = min(f.min_dt, gap);
                tight = max(tight, close);
                if (link.kind == MSG)
                    f.from_msg += close;
                if (link.kind == FAV)
                    f.from_save += close;
                if (v.kind == MSG)
                    f.next += close * (dt >= 0 ? 1.f : 0.25f);
            }
            if (common) {
                ++f.buyers;
                f.after_match += v.t > q.time;
                f.in_order += ordered > 0;
                f.within_hour += abs(v.t - q.time) <= HOUR;
                f.sessions += local > 0;
                f.intent_score += interest * interest * reliability;
                f.affinity += sum * sum * reliability;
                f.best_overlap = max(f.best_overlap, sum * reliability);
                f.best_intent = max(f.best_intent, interest * reliability);
                f.profile_score += interest * sum * reliability * (1.f + (v.kind == MSG));
                f.new_pairs += v.first > q.time ? interest * reliability : 0.f;
                f.same_sequence += ordered && local > 1 ? interest * reliability : 0.f;
                f.matched += recent * interest;
                f.unlikely += saved ? sum * reliability : 0.f;
                f.visitor_mass += reliability;
                f.intent += v.kind > 0;
                f.fresh += age < 6 * HOUR;
                f.multi += common >= 2;
                f.shared = max(f.shared, common);
                f.recent_common += tight * freshness;
                f.quality += tight * reliability * common;
                f.last_match = max(f.last_match, v.t);
                if (v.kind == MSG)
                    f.last_send = max(f.last_send, v.t);
            }
        }
        auto &s = db.items[item];
        for (int k = 0; k < int(seeds.size()); ++k) {
            auto &z = co[k];
            if (!z.buyers)
                continue;
            auto &p = profile.at(seeds[k]);
            auto &a = db.items[seeds[k]];
            float norm = 1 / std::sqrt((a.visitors + 4.f) * (s.visitors + 4.f));
            float sim = z.buyers * norm;
            float rec = decay(db.t - p.last, 2 * DAY);
            float strength = 1 + int(p.favs > 0) + 2 * int(p.msgs > 0);
            ++f.pairs;
            float lift = sim * sim;
            f.lift += lift * strength * rec;
            f.high_lift = max(f.high_lift, sim * strength * rec);
            f.popular += z.proximity / (a.visitors + 1.f);
            f.seed_mass += z.buyers * rec / (s.visitors + 1.f);
            f.max_pair = max(f.max_pair, z.buyers);
            f.within += z.within_hour;
            f.cosine += sim;
            f.nearest = max(f.nearest, sim * rec);
            if (sim > f.best) {
                f.best = sim;
                f.best_pos = k + 1;
            }
            f.sum += rec * strength * sim;
            if (p.favs)
                f.fav += sim;
            if (p.msgs)
                f.contact += sim;
            f.short_sum += norm * z.short_gap;
            f.short_max = max(f.short_max, norm * z.short_gap);
            f.recent += rec * norm * z.recent;
            f.forward += rec * norm * z.forward;
            f.lifetime += rec * norm * z.proximity;
            f.joint += norm * z.both;
            f.joint_msg += norm * z.sent;
            f.max_joint = max(f.max_joint, norm * z.both);
            if (k == 0) {
                f.anchor = sim;
                f.short_anchor = z.short_gap * norm;
                f.anchor_joint = norm * z.both;
            }
        }
        return f;
    }
};
} // namespace rec
