#pragma once
#include "features.hpp"
#include <array>

namespace extended {

using namespace rec;

using Vec = std::array<float, COUNT>;
using Matrix = std::array<Vec, K>;

inline float loggap(float a, float b) { return abs(std::log1p(a) - std::log1p(b)); }

struct Place {
    float mass = 0, recent = 0;
    int hits = 0, saves = 0, contacts = 0, distinct = 0, last = NEVER, last_save = NEVER;
};

struct Visit {
    int contacts = 0, order = 0, group = 0, cnt = 0, visits = 0, previous = NEVER, ending = NEVER;
    int first = NEVER, last = NEVER, save = NEVER, contact = NEVER, view = NEVER;
    int last_stamp = NEVER, prior_stamp = NEVER;
    float dwell = 0;
};

struct LocalIntent {
    const Context &c;
    int n;
    const std::array<int, K> &keys;
    Matrix &x;
    unordered_map<int, int> index;
    vector<int> seeds;
    explicit LocalIntent(const Context &ctx, const std::array<int, K> &items, int count, Matrix &extra)
        : c(ctx), n(count), keys(items), x(extra), seeds(ctx.seeds) {
        for (int i = 0; i < n; ++i)
            index.emplace(items[i], i);
        // Keep older explicit intentions in addition to the recent seeds.
        if (seeds.size() == MAX_SEEDS) {
            unordered_set<int> known(seeds.begin(), seeds.end());
            for (int j = c.user.start; j < c.user.end && seeds.size() < 96; ++j) {
                auto &e = c.db.d.events[j];
                if (e.kind && c.db.items[e.item].group == c.group && known.insert(e.item).second)
                    seeds.push_back(e.item);
            }
        }
    }

    void profile() {
        unordered_map<int, Visit> h;
        unordered_map<int, Place> locations;
        int now = c.t, group_count = 0, last_contact = NEVER, last_save = NEVER, distinct = 0;
        float sum = 0, pop = 0, age = 0, conv = 0, total_dwell = 0, peak = 0;
        int contact_count = 0, contact_repeated = 0, contact_quick = 0, contact_late = 0,
            saved_contacts = 0;
        double contact_delay = 0;
        int prev_visited = -1, prev_time = NEVER, component = 0;
        for (int j = c.user.end - 1; j >= c.user.start; --j) {
            auto &e = c.db.d.events[j];
            auto &s = c.db.items[e.item];
            if ((s.group ? s.group : e.group) != c.group)
                continue;
            int dt = j > c.user.start ? c.db.d.events[j - 1].t - e.t : now - e.t;
            int from = e.t - prev_time;
            bool new_session = from > 1800;
            component += new_session;
            auto &p = h[e.item];
            auto &loc = locations[s.loc];
            if (!p.cnt) {
                p.first = e.t;
                ++distinct;
                ++loc.distinct;
            }
            int gap = e.t - p.last;
            int hold = e.kind == VIEW && dt >= 1 && dt <= 480 ? dt : 0;
            float w = std::sqrt(decay(now - e.t, DAY * 2)) * (e.kind == MSG   ? 4.f
                                                              : e.kind == FAV ? 2.2f
                                                                              : 1.f);
            loc.mass += w;
            loc.recent += w * (now - e.t <= 6 * HOUR);
            loc.hits += now - e.t <= DAY * 7;
            loc.saves += e.kind == FAV;
            loc.contacts += e.kind == MSG;
            loc.last = e.t;
            if (e.kind == FAV)
                loc.last_save = e.t;
            sum += w;
            pop += w * std::log1p(float(s.visitors));
            age += w * std::log1p(float(now - s.first));
            conv += w * 100 * (s.m + .2f) / (s.visitors + 5.f);
            total_dwell += hold;
            peak = max(peak, float(hold));
            auto v = index.find(e.item);
            if (v != index.end()) {
                Vec &r = x[v->second];
                r[personal_view_after_contact] += e.kind == VIEW && e.t - last_contact < 300;
                r[personal_view_after_save] += e.kind == VIEW && p.save != NEVER && gap > 0;
                r[personal_view_repeat_time] += p.cnt > 0 ? std::sqrt(decay(gap, HOUR)) : 0;
                r[personal_old_repeat] += gap > HOUR * 6 && p.cnt > 0;
                r[personal_day_repeat] += gap > DAY && p.cnt > 0;
                r[personal_last_gap] = gap;
                r[personal_second_gap] = p.last_stamp - p.prior_stamp;
                if (e.kind == FAV) {
                    r[personal_saved_first] += p.cnt <= 1;
                    r[personal_saved_later] += e.t - p.first > 600;
                    r[personal_saved_twice] += p.save != NEVER;
                    r[personal_fav_dwell] = e.t - p.view;
                    r[personal_fav_prev] = from;
                    r[personal_fav_next] = dt;
                }
                r[personal_pick] += e.kind == VIEW && dt > 20 && dt <= 240 && prev_visited != e.item;
                r[personal_interrupted] += e.kind == VIEW && dt > 600;
                r[personal_visit_group] += new_session;
                r[personal_gap_after] = dt;
                r[personal_opportunities] += gap > 600 && p.cnt;
                r[personal_dwell_total] += hold;
                r[personal_dwell_prior] += e.kind == VIEW && from <= 360 ? from : 0;
                r[personal_dwell_current] += now - e.t <= 6 * HOUR ? hold : 0;
                r[personal_dwell_max] = max(float(hold), r[personal_dwell_max]);
                r[personal_distinct_between] += p.cnt ? distinct - p.group : 0;
                r[personal_backtracks] += p.cnt > 0 && prev_visited != e.item && gap < 120;
                r[personal_sessions] += component != p.visits;
                r[personal_context_intent] += e.t - last_save < 1800 || e.t - last_contact < 1800;
                r[personal_context_soon] += e.t - last_save < 60 || e.t - last_contact < 60;
                r[personal_multi_tabs] += from == 0 || dt == 0;
                r[personal_hour_since] = float((now - e.t) % DAY) / HOUR;
                r[personal_leave_order] = group_count;
            }
            p.prior_stamp = p.last_stamp;
            p.last_stamp = e.t;
            ++p.cnt;
            p.last = e.t;
            p.visits = component;
            p.order = group_count;
            p.group = distinct;
            p.dwell += hold;
            if (e.kind == MSG) {
                ++contact_count;
                int delay = e.t - p.first;
                contact_repeated += p.cnt > 2;
                contact_quick += delay < 60;
                contact_late += delay > 6 * HOUR;
                contact_delay += std::log1p(delay);
                saved_contacts += p.save != NEVER;
                last_contact = p.contact = e.t;
            }
            if (e.kind == FAV)
                last_save = p.save = e.t;
            if (e.kind == VIEW)
                p.view = e.t;
            ++group_count;
            prev_visited = e.item;
            prev_time = e.t;
        }
        float concentration = 0;
        sum = max(.01f, sum);
        for (auto &[_, loc] : locations)
            concentration += loc.mass * loc.mass / (sum * sum);
        for (int j = 0; j < n; ++j) {
            auto &r = x[j];
            auto &s = c.db.items[keys[j]];
            auto &loc = locations[s.loc];
            r[personal_close] = loc.last > now - DAY;
            r[personal_saves_near] = last_save > now - 6 * HOUR;
            r[personal_contacts_near] = last_contact > now - 6 * HOUR;
            r[personal_recent] = float(c.same_day) / (1 + c.same);
            r[personal_same_category] = float(c.same) / (c.same_cat + 1);
            r[personal_loc] = loc.mass;
            r[personal_loc_6h] = loc.recent;
            r[personal_loc_week] = loc.hits;
            r[personal_loc_saves] = loc.saves;
            r[personal_loc_contacts] = loc.contacts;
            r[personal_loc_members] = loc.distinct;
            r[personal_loc_most_recent] = now - loc.last;
            r[personal_loc_last_saved] = now - loc.last_save;
            r[personal_loc_share] = loc.mass / sum;
            r[personal_loc_concentration] = concentration;
            r[personal_pop_distance] = abs(std::log1p(float(s.visitors)) - pop / sum);
            r[personal_age_distance] = abs(std::log1p(float(now - s.first)) - age / sum);
            r[personal_conversion_distance] = abs(100 * (s.m + .2f) / (s.visitors + 5.f) - conv / sum);
            auto it = c.db.local.find(local_group(c.group, s.loc));
            float count = it == c.db.local.end() ? 0.f : it->second.size;
            float relative = count / (c.db.groups[c.group].observed + 1.f);
            r[personal_loc_prior] = relative;
            r[personal_loc_smoothed] = (loc.mass + .5f) / (sum * relative + .5f);
            r[personal_loc_reach] = count;
            r[personal_loc_active] = loc.recent / (1.f + count);
            r[personal_loc_rel] = (loc.mass + 1) / (count + 1.f);
            r[personal_overlap_new] = loc.hits / (count + 1.f);
            r[personal_save_to_contact] = saved_contacts / (1.f + contact_count);
            r[personal_contact_lag] = contact_delay / (1.f + contact_count);
            r[personal_contact_long] = contact_late / (1.f + contact_count);
            r[personal_contact_early] = contact_quick / (1.f + contact_count);
            r[personal_contact_same] = contact_count;
            r[personal_contact_repeat] = contact_repeated / (1.f + contact_count);
            r[personal_repeats_mean] = float(group_count) / (1.f + distinct);
            r[personal_dwell_share] = r[personal_dwell_total] / (1 + total_dwell);
            r[personal_dwell_peak] = r[personal_dwell_max] / (1 + peak);
            if (auto it = h.find(keys[j]); it != h.end()) {
                int remaining = group_count - it->second.order - 1;
                r[personal_pace_after] = float(remaining) * HOUR / (now - it->second.last + 60);
                r[personal_leave_order] = float(remaining) / (1.f + group_count);
            }
        }
    }
};
} // namespace extended
