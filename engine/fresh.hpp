#pragma once
#include "traits.hpp"

namespace extended {

inline void freshness(const LocalIntent &intent, int index) {
    auto &context = intent.c;
    auto &db = context.db;
    int item = intent.keys[index];
    auto &listing = db.items[item];
    auto &features = intent.x[index];
    int now = context.t;
    auto it = context.profile.find(item);
    int since = it == context.profile.end() ? context.q.time : it->second.last;

    std::array<int, 28> days{};
    std::array<int, 24> hours{};
    std::array<int, 10> ages;
    ages.fill(29 * DAY);
    int count = 0, returns = 0, previous_age = 0;
    for (int k = db.offsets[item]; k < db.offsets[item + 1] && count < 300; ++k) {
        auto &visitor = db.visitors[k];
        if (visitor.user == context.q.user_idx)
            continue;
        int age = now - visitor.t;
        if (count < 10)
            ages[count] = age;
        if (count) {
            features[fresh_burst] += age - previous_age <= 120;
            features[fresh_recent_interval] += decay(age - previous_age, HOUR);
        }
        previous_age = age;
        int first_age = now - visitor.first;
        days[min(27, age / DAY)]++;
        hours[age / HOUR % 24]++;
        features[fresh_first_hour] += first_age <= HOUR;
        features[fresh_first_day] += first_age <= DAY;
        features[fresh_seen_before] += visitor.first < since;
        features[fresh_same_hour] += abs((age % DAY) - (now - context.q.time) % DAY) <= HOUR;
        features[fresh_last_after_mine] += visitor.t >= since;
        returns += first_age - age > DAY;
        float weight = decay(age, HOUR);
        features[fresh_contact_momentum] += visitor.kind == MSG ? weight * weight : 0;
        features[fresh_saved_momentum] += visitor.kind == FAV ? weight * weight : 0;
        features[fresh_momentum] += decay(first_age, HOUR * 4);
        ++count;
    }

    for (int m : days) {
        features[fresh_days] += m > 0;
        features[fresh_active_periods] += m >= 2;
    }
    features[fresh_days_with_returns] = returns / (1.f + count);
    for (int m : hours)
        if (m) {
            float weight = float(m) / count;
            features[fresh_hour_entropy] -= weight * std::log(weight);
        }

    features[fresh_day] = days[0];
    features[fresh_week] = std::accumulate(days.begin(), days.begin() + 7, 0);
    features[fresh_hour] = hours[0];
    features[fresh_active] = count / (1.f + features[fresh_days]);
    features[fresh_new] = features[fresh_first_day] / (.5f + days[0]);
    features[fresh_recent_share] = (features[fresh_momentum] + .1f) / (count + 1);
    features[fresh_recent_interval] /= 1 + count;
    features[fresh_last] = ages[0];
    features[fresh_second] = ages[1];
    features[fresh_third] = ages[2];
    features[fresh_fifth] = ages[4];
    features[fresh_tenth] = ages[9];
    features[fresh_interval_ratio] = (ages[0] + 300.f) / (ages[1] - ages[0] + 300.f);
    features[fresh_reach] =
        (features[fresh_last_after_mine] + .5f) / (features[fresh_seen_before] + 1.f);
    features[fresh_unseen_rate] = features[fresh_first_day] / (count + 1);
    features[fresh_age] = float(now - listing.first) / (count + 1.f);
    features[fresh_expected] = (ages[0] + 600.f) / (features[fresh_age] + HOUR);
    features[fresh_demand] = count / (1.f + float(now - listing.first) / DAY);
    features[fresh_closed_risk] = float(ages[0]) / (1 + float(now - listing.first)) * (count + 1);
}
} // namespace extended
