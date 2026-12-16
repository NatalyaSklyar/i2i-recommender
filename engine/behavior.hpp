#pragma once
#include "data.hpp"

namespace rec {

struct Seen {
    int views = 0, favs = 0, msgs = 0, first = 0, last = NEVER, tfav = NEVER;
    int pos = 0, last_kind = -1, dwell = 0, longest = 0, days = 0;
    int last_view = NEVER, fav_rank = 0, item_rank = 0, view_rank = 0, msg_rank = 0, first_rank = 0;
    int prev_dt = -1, next_dt = -1, last_dwell = -1, repeats = 0, hours = 0, together = 0;
    int seen_after_fav = 0, session = -1, in_hour = 0;
    int nearest_message = 1000 * DAY, nearest_fav = 1000 * DAY, nearest_view = 1000 * DAY;
    int last_view_rank = 0;
    int views_day = 0, views_week = 0;

    void add(const Event &e, int position, int duration, int t) {
        if (last == NEVER) {
            last = e.t;
            pos = position;
            last_kind = e.kind;
        }
        if (!first || first - e.t > 4 * HOUR)
            ++days;
        if (!first || first - e.t > HOUR)
            ++hours;
        if (first && first - e.t > 5 * 60)
            ++repeats;
        first = e.t;
        if (e.kind == FAV) {
            ++favs;
            tfav = max(tfav, e.t);
            seen_after_fav = views;
        }
        if (e.kind == MSG)
            ++msgs;
        if (e.kind == VIEW) {
            if (!views) {
                last_view = e.t;
                last_dwell = duration;
            }
            ++views;
            views_day += t - e.t <= DAY;
            views_week += t - e.t <= 7 * DAY;
            if (duration <= 600) {
                dwell += duration;
                longest = max(longest, duration);
            }
        }
    }
};

// Compare the candidate with the buyer's other alternatives, including
// near-simultaneous tabs, saves and earlier contacts.
struct Behavior {
    int unique_views = 0, repeat_views = 0, distinct_saves = 0, save_msgs = 0, old_msgs = 0;
    int max_dwell = 0, total_dwell = 0, sessions = 0, tied = 0, view_attempts = 0;
    int prior_view = NEVER, prior_save = NEVER, prior_msg = NEVER;
    int saves_day = 0, msg_day = 0, current = 0;
    int max_views = 0, max_days = 0;
    double hot_sum = 0;
    void observe(Seen &p, const Event &e, int dt, int dt_prev, int t, int rank, int distinct,
                 int n_msg) {
        if (!sessions || prior - e.t > 30 * 60)
            ++sessions;
        if (sessions == 1)
            ++current;
        if (!p.first) {
            p.item_rank = distinct;
            p.msg_rank = n_msg;
            p.session = sessions;
            p.prev_dt = dt_prev;
            p.next_dt = dt;
            p.together = (dt == 0 || dt_prev == 0);
            p.nearest_message = prior_msg - e.t;
            p.nearest_fav = prior_save - e.t;
            p.nearest_view = prior_view - e.t;
            if (prior_msg == NEVER)
                p.nearest_message = 1000 * DAY;
            if (prior_save == NEVER)
                p.nearest_fav = 1000 * DAY;
            if (prior_view == NEVER)
                p.nearest_view = 1000 * DAY;
        }
        p.first_rank = rank;
        p.in_hour += t - e.t <= HOUR;
        if (e.kind == VIEW) {
            if (!p.views) {
                ++unique_views;
                p.view_rank = unique_views;
                p.last_view_rank = view_attempts + 1;
            } else
                ++repeat_views;
            ++view_attempts;
            if (dt <= 600) {
                max_dwell = max(max_dwell, dt);
                total_dwell += dt;
            }
            tied += dt == 0;
            prior_view = e.t;
        }
        if (e.kind == FAV) {
            saves_day += t - e.t <= DAY;
            if (!p.favs)
                p.fav_rank = ++distinct_saves;
            prior_save = e.t;
        }
        if (e.kind == MSG) {
            prior_msg = e.t;
            msg_day += t - e.t <= DAY;
        }
        prior = e.t;
    }

    void summarize(const Seen &p, const Item &s) {
        max_views = max(p.views, max_views);
        max_days = max(p.days, max_days);
        save_msgs += p.msgs && p.favs;
        old_msgs += p.msgs && p.days > 1;
        hot_sum += s.hot;
    }

  private:
    int prior = NEVER;
};
} // namespace rec
