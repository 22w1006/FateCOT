// Price the full clone-anchored min-cost flow. Fixed supplies and the pooled
// free supply are represented in integer units, with double-valued costs.
#include <lemon/smart_graph.h>
#include <lemon/network_simplex.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using I64 = int64_t;

extern "C" int restricted(int n,int m,int edges,const I64 *keys,const double *cost,
                          const I64 *supply,const int *free_row,I64 scale,
                          double *flow,double *f,double *g) {
    using Graph=lemon::SmartDigraph;
    using NS=lemon::NetworkSimplex<Graph,I64,I64>;
    Graph graph;
    const int pool=n+m;
    graph.reserveNode(pool+1); graph.reserveArc(edges+n);
    std::vector<Graph::Node> nodes(pool+1);
    for(auto &node:nodes) node=graph.addNode();
    std::vector<Graph::Arc> arcs(edges);
    for(int e=0;e<edges;++e) arcs[e]=graph.addArc(nodes[keys[e]/m],nodes[n+keys[e]%m]);
    for(int i=0;i<n;++i) if(free_row[i]) graph.addArc(nodes[pool],nodes[i]);
    Graph::ArcMap<I64> weights(graph,0);
    Graph::NodeMap<I64> supplies(graph);
    const double precision=1.e8;
    for(int e=0;e<edges;++e) weights[arcs[e]]=std::llround(precision*cost[e]);
    for(int i=0;i<=pool;++i) supplies[nodes[i]]=supply[i];
    NS solver(graph);
    if(solver.supplyMap(supplies).costMap(weights).run()!=NS::OPTIMAL) return 1;
    const auto anchor=solver.potential(nodes[pool]);
    for(int e=0;e<edges;++e) flow[e]=static_cast<double>(solver.flow(arcs[e]))/scale;
    for(int i=0;i<n;++i) f[i]=(anchor-solver.potential(nodes[i]))/precision;
    for(int j=0;j<m;++j) g[j]=(solver.potential(nodes[n+j])-anchor)/precision;
    return 0;
}

extern "C" void pooled(int n,int m,const double *base,const double *offset,const int *free_row,
                       double *lowest,int *winner) {
    std::fill(lowest,lowest+m,INFINITY);
    for(int i=0;i<n;++i) if(free_row[i]) {
        const double *row=base+static_cast<I64>(i)*m;
        for(int j=0;j<m;++j) if(row[j]+offset[i]<lowest[j]) {
            lowest[j]=row[j]+offset[i]; winner[j]=i;
        }
    }
}
// Top k complete-graph violations, or top k candidates for the first solve.
extern "C" void candidates(int n,int m,const double *cost,const double *correction,
                           const int *group,const double *f,const double *g,
                           int k,int init,int *out) {
    for(int i=0;i<n;++i) {
        int *cols=out+i*k;
        std::fill(cols,cols+k,-1);
        const auto *row=cost+static_cast<I64>(i)*m;
        const auto *extra=correction+static_cast<I64>(group[i])*m;
        double best[16];
        std::fill(best,best+k,init?INFINITY:-2.e-7);
        for(int j=0;j<m;++j) {
            const double value=row[j]+extra[j]-g[j]-f[i];
            if(value>=best[k-1]) continue;
            int l=k-1;
            while(l && value<best[l-1]) {best[l]=best[l-1];cols[l]=cols[l-1];--l;}
            best[l]=value;cols[l]=j;
        }
    }
}
