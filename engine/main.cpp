#include "fresh.hpp"
#include "graph.hpp"
using namespace rec;
constexpr int WIDTH = 320;
struct WideRow {
    int user, number, anchor, n, rel, cold, seen, raw_hits, raw_size;
    int ids[WIDTH], hits[WIDTH];
    float x[WIDTH][NF];
};

inline void compute(WideRow &r, Context &ctx, const Selector &selector, std::array<int, K> &keys) {
    auto &db = ctx.db;
    auto &q = ctx.q;
    auto candidates = ctx.pool();
    for (auto c : candidates) {
        float x[NF];
        features(x, ctx, *c, 0);
        c->pre = db.items[c->item].n ? selector.score(x) : -100.f;
    }
    top(candidates, WIDTH,
        [](auto a, auto b) { return a->pre == b->pre ? a->item < b->item : a->pre > b->pre; });
    AffinityGraph graph(db, q, ctx.profile, ctx.seeds);
    r.user = db.d.events[ctx.user.start].user;
    r.number = q.number;
    r.anchor = db.d.ids[q.anchor];
    r.n = candidates.size();
    r.raw_size = ctx.candidates.size();
    for (int j = 0; j < r.n; ++j) {
        auto &c = *candidates[j];
        c.aff = graph.compute(c.item);
        r.ids[j] = db.d.ids[c.item];
        if (j < K)
            keys[j] = c.item;
        features(r.x[j], ctx, c, j + 1);
    }
    // Only evaluation reads the following fields.
    r.rel = q.targets.size();
    r.cold = q.cold;
    for (int i : q.targets) {
        r.seen += ctx.profile.count(i);
        r.raw_hits += ctx.candidates.count(i);
    }
    for (int j = 0; j < r.n; ++j)
        r.hits[j] =
            std::find(q.targets.begin(), q.targets.end(), candidates[j]->item) != q.targets.end();
}

struct Packet {
    WideRow row;
    extended::Matrix extra;
    int next_views[K], next_save[K];
};

inline void generate(Packet &packet, const Snapshot &db, const Label &q, const Selector &selector) {
    std::array<int, K> keys{};
    Context context(db, q);
    compute(packet.row, context, selector, keys);
    const int n = min(K, packet.row.n);
    extended::LocalIntent intent(context, keys, n, packet.extra);
    intent.profile();
    for (int i = 0; i < n; ++i)
        extended::freshness(intent, i);
    extended::ItemGraph graph(intent);
    graph.run();
    if (db.t == 0)
        return;
    // The range for one buyer is ordered by descending time. The index at
    // context.user.start is the first event strictly before the cutoff.
    const int first = db.d.users[q.user_idx].start;
    for (int j = context.user.start; j > first;) {
        const auto &e = db.d.events[--j];
        if (e.user != packet.row.user || e.t < db.t)
            throw std::runtime_error("Auxiliary target outside buyer or horizon");
        if (e.t >= db.t + DAY)
            break;
        auto it = intent.index.find(e.item);
        if (it == intent.index.end())
            continue;
        if (e.kind == VIEW)
            ++packet.next_views[it->second];
        if (e.kind == FAV)
            ++packet.next_save[it->second];
    }
}

void write_samples(const Snapshot &snap, const Path &work, int threads, int cutoff) {
    std::ofstream file(work / ("sample" + std::to_string(cutoff) + ".bin"), std::ios::binary);
    int n = snap.queries.size();
    for (int j = 0; j < n; j += 1024) {
        vector<vector<Example>> data_block(min(1024, n - j));
        parallel_for(data_block.size(), threads, 4,
                     [&](int i) { data_block[i] = examples(snap, snap.queries[i + j]); });
        for (auto &v : data_block)
            file.write(reinterpret_cast<char *>(v.data()), v.size() * sizeof(Example));
        if (!file)
            throw std::runtime_error("write error");
    }
    std::cerr << elapsed() << "s finished sampling " << cutoff << "\n";
}

void write_predictions(const Snapshot &snap, const Selector &selector, int threads) {
    constexpr int stride = 128;
    for (int k = 0; k < int(snap.queries.size()); k += stride) {
        const int n = min(stride, int(snap.queries.size()) - k);
        vector<Packet> block(n);
        parallel_for(n, threads, 2,
                     [&](int i) { generate(block[i], snap, snap.queries[k + i], selector); });
        std::cout.write(reinterpret_cast<char *>(block.data()), sizeof(Packet) * n);
        if (!std::cout)
            throw std::runtime_error("Broken output pipe");
        if (k % 20480 == 0)
            std::cerr << elapsed() << "s " << k + n << "/" << snap.queries.size() << "\n";
    }
    std::cerr << elapsed() << "s finished " << snap.queries.size() << " queries\n";
}

int main(int argc, char **argv) try {
    if (argc == 2 && string(argv[1]) == "--features") {
        for (auto name : names)
            std::cout << name << "\n";
        return 0;
    }

    if (argc == 2 && string(argv[1]) == "--extra") {
        for (auto name : extended::extra_names)
            std::cout << name << "\n";
        return 0;
    }
    if (argc == 2 && string(argv[1]) == "--shape") {
        std::cout << WIDTH << ' ' << sizeof(Packet) << "\n";
        return 0;
    }
    if (argc < 4)
        throw std::invalid_argument("engine WORKDIR THREADS CUTOFF_SECONDS ...");
    Path work = argv[1];
    int threads = std::stoi(argv[2]);
    if (threads <= 0)
        throw std::invalid_argument("threads");
    Selector selector;
    string mode = argv[3];
    if (mode != "--sample")
        selector.load(work / "select.txt", NF);
    if (mode == "--score") {
        float x[NF];
        while (std::cin.read(reinterpret_cast<char *>(x), sizeof(x))) {
            float prediction = selector.score(x);
            std::cout.write(reinterpret_cast<char *>(&prediction), sizeof(prediction));
        }
        return 0;
    }
    Data data(work);
    for (int a = (mode.rfind("--", 0) == 0 ? 4 : 3); a < argc; ++a) {
        int cutoff = std::stoi(argv[a]);
        if (cutoff > 0 || (cutoff < 0 && cutoff > -DAY))
            throw std::invalid_argument("cutoff");
        Snapshot snap(data, cutoff, threads, work);
        if (mode == "--sample") {
            if (!cutoff)
                throw std::invalid_argument("No training on test");
            write_samples(snap, work, threads, cutoff);
        } else {
            write_predictions(snap, selector, threads);
        }
    }
    return 0;
} catch (std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
