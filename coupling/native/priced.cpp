// Exact balanced transport on a growing arc set, with pricing on the full cost matrix.
#include <lemon/smart_graph.h>
#include <lemon/network_simplex.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" double price(int n, int m, const double *cost, const double *f,
                        const double *g, int k, int *columns, bool initial) {
    double worst = 0.;
    for (int i = 0; i < n; ++i) {
        int count = 0;
        double threshold = initial ? INFINITY : -1.e-9;
        int *best = columns + i*k;
        std::fill(best, best+k, -1);
        const double *row = cost + static_cast<int64_t>(i)*m;
        for (int j = 0; j < m; ++j) {
            const double slack = row[j] - f[i] - g[j];
            worst = std::min(worst, slack);
            if (slack >= threshold) continue;
            int pos = std::min(count, k-1);
            while (pos && row[best[pos-1]]-g[best[pos-1]] > row[j]-g[j]) {
                best[pos] = best[pos-1];
                --pos;
            }
            best[pos] = j;
            count = std::min(k, count+1);
            if (count == k) threshold = row[best[k-1]] - f[i] - g[best[k-1]];
        }
    }
    return worst;
}

extern "C" int restricted_ot(int n, int m, int edges, const int64_t *keys,
                             const double *cost, double *mass, double *f, double *g) {
    using Graph = lemon::SmartDigraph;
    using Solver = lemon::NetworkSimplex<Graph, int64_t, int64_t>;
    Graph graph;
    graph.reserveNode(n+m);
    graph.reserveArc(edges);
    std::vector<Graph::Node> nodes(n+m);
    for (auto &v : nodes) v = graph.addNode();
    std::vector<Graph::Arc> arcs(edges);
    for (int e = 0; e < edges; ++e)
        arcs[e] = graph.addArc(nodes[keys[e]/m], nodes[n+keys[e]%m]);
    Graph::ArcMap<int64_t> weights(graph);
    Graph::NodeMap<int64_t> supply(graph);
    constexpr double scale = 1.e11;
    for (int e = 0; e < edges; ++e) weights[arcs[e]] = std::llround(cost[keys[e]]*scale);
    for (int i = 0; i < n+m; ++i) supply[nodes[i]] = i < n ? m : -n;
    Solver solver(graph);
    if (solver.supplyMap(supply).costMap(weights).run() != Solver::OPTIMAL) return 1;
    const double total = static_cast<double>(n)*m;
    for (int e = 0; e < edges; ++e) mass[e] = solver.flow(arcs[e])/total;
    const int64_t anchor = solver.potential(nodes.front());
    for (int i = 0; i < n; ++i) f[i] = (anchor-solver.potential(nodes[i]))/scale;
    for (int j = 0; j < m; ++j) g[j] = (solver.potential(nodes[n+j])-anchor)/scale;
    return 0;
}
