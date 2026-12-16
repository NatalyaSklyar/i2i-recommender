#pragma once
#include "retrieval.hpp"
#include "selection.hpp"
#include "schema.hpp"

namespace rec {

inline void request_features(float *x, const Context &ctx, const Candidate &c) {
    auto &item = ctx.db.items[c.item];
    auto &anchor = ctx.db.items[ctx.q.anchor];
    auto &anchor_seen = ctx.profile.at(ctx.q.anchor);
    auto it = ctx.loc_counts.find(item.loc);
    int numloc = it == ctx.loc_counts.end() ? 0 : it->second;
    int t = ctx.t;
    x[Feature::pool_size] = ctx.db.groups[ctx.group].observed;
    x[Feature::anchor_age] = t - ctx.q.time;
    x[Feature::anchor_pos] = ctx.anchor_pos;
    x[Feature::anchor_dwell] = ctx.anchor_gap;
    x[Feature::anchor_n] = anchor.n;
    x[Feature::anchor_24] = anchor.n24;
    x[Feature::anchor_rate] = (anchor.m + 0.5f) / (anchor.n + 20.f);
    x[Feature::anchor_first] = t - anchor.first;
    x[Feature::anchor_views] = anchor_seen.views;
    x[Feature::anchor_favs] = anchor_seen.favs;
    x[Feature::anchor_msgs] = anchor_seen.msgs;
    x[Feature::u_views] = ctx.views;
    x[Feature::u_favs] = ctx.favs;
    x[Feature::u_msgs] = ctx.msgs;
    x[Feature::u_msg_rate] = ctx.msgs / (1.f + ctx.views);
    x[Feature::u_any] = ctx.profile.size();
    x[Feature::u_group] = ctx.same;
    x[Feature::u_group_favs] = ctx.same_f;
    x[Feature::u_group_msgs] = ctx.same_m;
    x[Feature::u_group_day] = ctx.same_day;
    x[Feature::u_group_distinct] = ctx.distinct;
    x[Feature::u_cat] = ctx.same_cat;
    x[Feature::u_last_msg] = t - ctx.last_msg;
    x[Feature::u_last_fav] = t - ctx.last_fav;
    x[Feature::neighbors] = ctx.n_neighbors;
    x[Feature::neighbor_mass] = ctx.sum_weights;
    x[Feature::n_candidate] = ctx.candidates.size();
    x[Feature::same_location] = item.loc == ctx.loc;
    x[Feature::loc_visits] = numloc;
    x[Feature::loc_share] = numloc / (1.f + ctx.same);
}

inline void item_features(float *x, const Context &ctx, const Candidate &c) {
    auto &item = ctx.db.items[c.item];
    int t = ctx.t;
    x[Feature::i_visitors] = item.visitors;
    x[Feature::i_events] = item.n;
    x[Feature::i_favs] = item.f;
    x[Feature::i_msgs] = item.m;
    x[Feature::i_hour] = item.h;
    x[Feature::i_6h] = item.n6;
    x[Feature::i_favs_6h] = item.f6;
    x[Feature::i_msgs_6h] = item.m6;
    x[Feature::i_day] = item.n24;
    x[Feature::i_favs_day] = item.f24;
    x[Feature::i_msgs_day] = item.m24;
    x[Feature::i_week] = item.n7;
    x[Feature::i_favs_week] = item.f7;
    x[Feature::i_msgs_week] = item.m7;
    x[Feature::i_first] = t - item.first;
    x[Feature::i_last] = t - item.last;
    x[Feature::i_last_fav] = t - item.last_f;
    x[Feature::i_last_msg] = t - item.last_m;
    x[Feature::i_hot] = item.hot;
    x[Feature::i_growth] = (item.n24 + 1.f) / (item.n7 + 4.f);
    x[Feature::i_speed] = item.n24 / (1.f + min(DAY, t - item.first) / 3600.f);
    x[Feature::i_conversion] = (item.m + 0.4f) / (item.n + 16.f);
    x[Feature::i_conversion_day] = (item.m24 + 0.3f) / (item.n24 + 10.f);
    x[Feature::i_fav_rate] = (item.f + 1.f) / (item.n + 12.f);
    x[Feature::i_return] = item.n / (item.visitors + 1.f);
    x[Feature::i_hot_rank] = c.hot_rank;
    x[Feature::i_local_rank] = c.local_rank;
}

inline void personal_features(float *x, const Context &ctx, const Candidate &c) {
    auto &seen = c.seen;
    int t = ctx.t;
    x[Feature::ui_views] = seen.views;
    x[Feature::ui_favs] = seen.favs;
    x[Feature::ui_pos] = seen.pos;
    x[Feature::ui_age] = t - seen.last;
    x[Feature::ui_fav_age] = t - seen.tfav;
    x[Feature::ui_span] = seen.last == NEVER ? -1 : seen.last - seen.first;
    x[Feature::ui_days] = seen.days;
    x[Feature::ui_dwell] = seen.dwell;
    x[Feature::ui_longest] = seen.longest;
    x[Feature::ui_kind] = seen.last_kind;
    x[Feature::ui_since_anchor] = ctx.q.time - seen.last;
    x[Feature::ui_strength] = c.personal;
}

inline void neighbors_features(float *x, int rank, const Context &ctx, const Candidate &c) {
    auto &item = ctx.db.items[c.item];
    auto &anchor = ctx.db.items[ctx.q.anchor];
    int t = ctx.t;
    x[Feature::co_buyers] = c.buyers;
    x[Feature::co_views] = c.views;
    x[Feature::co_favs] = c.favs;
    x[Feature::co_msgs] = c.msgs;
    x[Feature::co_anchor] = c.anchor_users;
    x[Feature::co_anchor_msgs] = c.anchor_msg;
    x[Feature::co_near] = c.near;
    x[Feature::co_near_msg] = c.near_msg;
    x[Feature::co_later] = c.after;
    x[Feature::co_earlier] = c.before;
    x[Feature::co_recent] = c.recent;
    x[Feature::co_shared] = c.max_shared;
    x[Feature::co_gap] = c.min_gap;
    x[Feature::co_last] = t - c.last;
    x[Feature::co_mass] = c.weight;
    x[Feature::co_anchor_mass] = c.anchor;
    x[Feature::co_close] = c.close;
    x[Feature::co_next] = c.later;
    x[Feature::co_fav_weight] = c.fav;
    x[Feature::co_msg_weight] = c.msg;
    x[Feature::co_best] = c.best;
    x[Feature::co_rate] = c.msgs / (1.f + c.buyers);
    x[Feature::co_share] = c.buyers / (item.visitors + 1.f);
    x[Feature::co_cosine] = c.anchor_users / std::sqrt((item.visitors + 1.f) * (anchor.visitors + 1.f));
    x[Feature::co_weight_share] = c.weight / (1.f + ctx.sum_weights);
    x[Feature::co_score] = c.retrieval;
    x[Feature::heuristic] = c.score;
    x[Feature::position] = rank;
    x[Feature::pre] = c.pre;
}

inline void behavior_features(float *x, const Context &ctx) {
    auto &behavior = ctx.b;
    int t = ctx.t;
    x[Feature::u_unique_views] = behavior.unique_views;
    x[Feature::u_views_again] = behavior.repeat_views;
    x[Feature::u_saves] = behavior.distinct_saves;
    x[Feature::u_save_msgs] = behavior.save_msgs;
    x[Feature::u_save_rate] = behavior.save_msgs / (behavior.distinct_saves + 1.f);
    x[Feature::u_old_msgs] = behavior.old_msgs;
    x[Feature::u_max_dwell] = behavior.max_dwell;
    x[Feature::u_average] = behavior.total_dwell / (behavior.view_attempts + 1.f);
    x[Feature::u_sess] = behavior.sessions;
    x[Feature::u_latest_session] = behavior.current;
    x[Feature::u_batch] = behavior.tied / (1.f + behavior.view_attempts);
    x[Feature::u_max_views] = behavior.max_views;
    x[Feature::u_max_days] = behavior.max_days;
    x[Feature::u_saves_day] = behavior.saves_day;
    x[Feature::u_msg_day] = behavior.msg_day;
    x[Feature::u_hot_mean] = behavior.hot_sum / (ctx.distinct + 0.001f);
    x[Feature::u_recent] = t - ctx.db.d.events[ctx.user.start].t;
}

inline void visits_features(float *x, const Context &ctx, const Candidate &c) {
    auto &seen = c.seen;
    auto &behavior = ctx.b;
    auto &item = ctx.db.items[c.item];
    int t = ctx.t;
    x[Feature::p_item_rank] = seen.item_rank;
    x[Feature::p_msg_rank] = seen.msg_rank;
    x[Feature::p_view_rank] = seen.view_rank;
    x[Feature::p_first_rank] = seen.first_rank;
    x[Feature::p_fav_rank] = seen.fav_rank;
    x[Feature::p_fav_perc] = seen.fav_rank / (1.f + behavior.distinct_saves);
    x[Feature::p_session] = seen.session;
    x[Feature::p_prev] = seen.prev_dt;
    x[Feature::p_next] = seen.next_dt;
    x[Feature::p_tied] = seen.together;
    x[Feature::p_dwell] = seen.last_dwell;
    x[Feature::p_repeats] = seen.repeats;
    x[Feature::p_hours] = seen.hours;
    x[Feature::p_after_save] = seen.seen_after_fav;
    x[Feature::p_hour] = seen.in_hour;
    x[Feature::p_day] = seen.views_day;
    x[Feature::p_week] = seen.views_week;
    x[Feature::p_last_view] = t - seen.last_view;
    x[Feature::p_first] = seen.first == 0 ? -1 : t - seen.first;
    x[Feature::p_first_view_rank] = seen.last_view_rank;
    x[Feature::p_latest_msg] = seen.nearest_message;
    x[Feature::p_latest_fav] = seen.nearest_fav;
    x[Feature::p_latest_view] = seen.nearest_view;
    x[Feature::p_before_fav] = seen.last - ctx.last_fav;
    x[Feature::p_before_msg] = seen.last - ctx.last_msg;
    x[Feature::p_rel_dwell] = seen.dwell / (behavior.total_dwell + 1.f);
    x[Feature::p_norm_views] = seen.views / (behavior.max_views + 0.01f);
    x[Feature::p_return] = seen.days / (behavior.max_days + 0.01f);
    x[Feature::p_depth] = seen.views / (1.f + behavior.view_attempts);
    x[Feature::p_relative_rank] = seen.item_rank / (ctx.distinct + 0.1f);
    x[Feature::p_hot_ratio] = item.hot * (ctx.distinct + 1) / (behavior.hot_sum + 1.f);
}

inline void audience_features(float *x, const Context &ctx, const Candidate &c) {
    auto &seen = c.seen;
    auto &item = ctx.db.items[c.item];
    int t = ctx.t;
    x[Feature::microcat] = ctx.db.category_code[cat(ctx.group)];
    x[Feature::i_15m] = item.near;
    x[Feature::i_2h] = item.half;
    x[Feature::i_new_users] = item.fresh;
    x[Feature::i_uv6] = item.recent_users;
    x[Feature::i_uv24] = item.day_users;
    x[Feature::i_uv7] = item.week_users;
    x[Feature::i_engaged] = item.interested;
    x[Feature::i_engaged24] = item.interested_24;
    x[Feature::i_user_conv] = (item.m + 0.3f) / (item.visitors + 10.f);
    x[Feature::i_focused] = item.attention / (item.visitors + 1.f);
    x[Feature::i_single] = item.single / (item.visitors + 1.f);
    x[Feature::i_final] = item.final / (item.visitors + 1.f);
    x[Feature::i_dwell] = item.dwell / (item.visitors + 1.f);
    x[Feature::i_recent_ratio] = (item.h + 0.5f) / (item.n24 + 4.f);
    x[Feature::i_lapse] = float(item.n7) * (t - item.last) / float(HOUR + min(7 * DAY, t - item.first));
    x[Feature::i_since_view] = seen.last - item.last;
}

inline void affinity_features(float *x, const Context &ctx, const Candidate &c) {
    auto &affinity = c.aff;
    auto &item = ctx.db.items[c.item];
    auto &anchor = ctx.db.items[ctx.q.anchor];
    int t = ctx.t;
    x[Feature::aff_cos] = affinity.cosine;
    x[Feature::aff_best] = affinity.best;
    x[Feature::aff_anchor] = affinity.anchor;
    x[Feature::aff_sum] = affinity.sum;
    x[Feature::aff_fav] = affinity.fav;
    x[Feature::aff_msg] = affinity.contact;
    x[Feature::aff_fresh] = affinity.recent;
    x[Feature::aff_nearest] = affinity.nearest;
    x[Feature::aff_fast] = affinity.short_sum;
    x[Feature::aff_shortmax] = affinity.short_max;
    x[Feature::aff_forward] = affinity.forward;
    x[Feature::aff_decay] = affinity.lifetime;
    x[Feature::aff_anchor_short] = affinity.short_anchor;
    x[Feature::aff_joint] = affinity.joint;
    x[Feature::aff_joint_msg] = affinity.joint_msg;
    x[Feature::aff_both] = affinity.anchor_joint;
    x[Feature::aff_maxboth] = affinity.max_joint;
    x[Feature::aff_overlap] = affinity.recent_common;
    x[Feature::aff_trend] = affinity.momentum;
    x[Feature::aff_quality] = affinity.quality;
    x[Feature::aff_next] = affinity.next;
    x[Feature::aff_from_fav] = affinity.from_save;
    x[Feature::aff_from_msg] = affinity.from_msg;
    x[Feature::aff_pair] = affinity.pairs;
    x[Feature::aff_buyers] = affinity.buyers;
    x[Feature::aff_multi] = affinity.multi;
    x[Feature::aff_session] = affinity.within;
    x[Feature::aff_shared] = affinity.shared;
    x[Feature::aff_max] = affinity.max_pair;
    x[Feature::aff_fresh_uv] = affinity.fresh;
    x[Feature::aff_intent] = affinity.intent;
    x[Feature::aff_last_match] = t - affinity.last_match;
    x[Feature::aff_pos] = affinity.best_pos;
    x[Feature::aff_send_age] = t - affinity.last_send;
    x[Feature::aff_other_age] = t - affinity.newest;
    x[Feature::aff_near_gap] = affinity.min_dt;
    x[Feature::aff_frac] = affinity.buyers / (item.visitors + 1.f);
    x[Feature::aff_multi_frac] = affinity.multi / (item.visitors + 1.f);
    x[Feature::aff_depth] = affinity.pairs / (ctx.distinct + 1.f);
}

inline void recent_features(float *x, const Context &ctx, const Candidate &c) {
    auto &affinity = c.aff;
    auto &item = ctx.db.items[c.item];
    int t = ctx.t;
    x[Feature::recent_after] = affinity.after;
    x[Feature::recent_new_after] = affinity.new_after;
    x[Feature::recent_new_day] = affinity.new_day;
    x[Feature::recent_msg_after] = affinity.msg_after;
    x[Feature::recent_msg_since] = affinity.msg_since;
    x[Feature::recent_after_mine] = affinity.after_mine;
    x[Feature::recent_returns] = affinity.returns;
    x[Feature::recent_turn] = affinity.turn;
    x[Feature::recent_after_match] = affinity.after_match;
    x[Feature::recent_recent_msg] = affinity.recent_msg;
    x[Feature::recent_recent_activity] = affinity.recent_activity;
    x[Feature::recent_fresh_contact] = affinity.fresh_contact;
    x[Feature::recent_close_contact] = affinity.close_contact;
    x[Feature::recent_unseen] = affinity.unseen;
    x[Feature::recent_recent_intent] = affinity.recent_intent;
    x[Feature::recent_matched] = affinity.matched;
    x[Feature::recent_intent_score] = affinity.intent_score;
    x[Feature::recent_msg_intent] = affinity.msg_intent;
    x[Feature::recent_affinity] = affinity.affinity;
    x[Feature::recent_direct] = affinity.direct;
    x[Feature::recent_best_overlap] = affinity.best_overlap;
    x[Feature::recent_best_intent] = affinity.best_intent;
    x[Feature::recent_new_pairs] = affinity.new_pairs;
    x[Feature::recent_next_session] = affinity.next_session;
    x[Feature::recent_match_time] = affinity.match_time;
    x[Feature::recent_same_interest] = affinity.same_interest;
    x[Feature::recent_session] = affinity.session;
    x[Feature::recent_popular] = affinity.popular;
    x[Feature::recent_unlikely] = affinity.unlikely;
    x[Feature::recent_profile_score] = affinity.profile_score;
    x[Feature::recent_seed_mass] = affinity.seed_mass;
    x[Feature::recent_sessions] = affinity.sessions;
    x[Feature::recent_in_order] = affinity.in_order;
    x[Feature::recent_same_time] = affinity.same_time;
    x[Feature::recent_contact_sessions] = affinity.contact_sessions;
    x[Feature::recent_within_hour] = affinity.within_hour;
    x[Feature::recent_cross_anchor] = affinity.cross_anchor;
    x[Feature::recent_simultaneous] = affinity.simultaneous;
    x[Feature::recent_same_sequence] = affinity.same_sequence;
    x[Feature::recent_lift] = affinity.lift;
    x[Feature::recent_rapid] = affinity.rapid;
    x[Feature::recent_weighted_mass] = affinity.weighted_mass;
    x[Feature::recent_precision] = affinity.precision;
    x[Feature::recent_visitor_mass] = affinity.visitor_mass;
    x[Feature::recent_high_lift] = affinity.high_lift;
    x[Feature::recent_short_context] = affinity.short_context;
    x[Feature::uv_after_rate] = affinity.after / (1.f + item.visitors);
    x[Feature::mine_new] = item.first - ctx.q.time;
    x[Feature::after_mine_ratio] = affinity.after_mine / (1.f + item.visitors);
    x[Feature::return_ratio] = affinity.returns / (1.f + item.visitors);
    x[Feature::session_ratio] = affinity.sessions / (1.f + affinity.buyers);
    x[Feature::multi_ratio] = affinity.multi / (1.f + affinity.buyers);
    x[Feature::focus_ratio] = affinity.affinity / (1.f + item.visitors);
    x[Feature::score_ratio] = affinity.intent_score / (1.f + item.visitors);
    x[Feature::trend_ratio] = affinity.unseen / (1.f + item.day_users);
    x[Feature::after_velocity] = affinity.new_after * 3600.f / (t - ctx.q.time + 300.f);
    x[Feature::trend_conversion] = affinity.fresh_contact / (1.f + affinity.recent_activity);
    x[Feature::buyer_ratio] = affinity.visitor_mass / (5.f + item.visitors);
}

inline void features(float *x, const Context &ctx, const Candidate &c, int rank) {
    request_features(x, ctx, c);
    item_features(x, ctx, c);
    personal_features(x, ctx, c);
    neighbors_features(x, rank, ctx, c);
    behavior_features(x, ctx);
    visits_features(x, ctx, c);
    audience_features(x, ctx, c);
    affinity_features(x, ctx, c);
    recent_features(x, ctx, c);
}

struct Example {
    float hit, weight, x[NF];
};

inline vector<Example> examples(const Snapshot &snap, const Label &q) {
    Context ctx(snap, q);
    auto pool = ctx.pool();
    vector<Example> out;
    if (q.targets.empty())
        return out;
    std::sort(pool.begin(), pool.end(), [](auto a, auto b) {
        return a->score == b->score ? a->item < b->item : a->score > b->score;
    });
    float rate = min(1.f, 35.f / max(1, int(pool.size()) - 18));
    std::mt19937 rng(uint32_t(q.time) ^ uint32_t(snap.d.ids[q.anchor]));

    for (int j = 0; j < int(pool.size()); ++j) {
        auto &c = *pool[j];
        bool hit = std::find(q.targets.begin(), q.targets.end(), c.item) != q.targets.end();
        bool keep = hit || j < 18;
        if (!keep && rng() / 4294967296.0 >= rate)
            continue;
        auto &row = out.emplace_back();
        row.hit = hit;
        row.weight = keep ? 1.f : 1.f / rate;
        features(row.x, ctx, c, 0);
    }
    return out;
}

} // namespace rec
