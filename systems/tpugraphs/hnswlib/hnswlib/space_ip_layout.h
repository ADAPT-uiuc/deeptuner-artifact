#pragma once
// Layout's own hardcoded-scorer HNSW space — purely additive alongside space_ip.h's
// InnerProductSpace (tile's, untouched). Independent scorer, independent weight
// directory (TPUGRAPHS_COSTMODEL_LAYOUT/, no collision with tile's TPUGRAPHS_COSTMODEL/),
// independent hardcoded dim (flat_embed_dim=64, layout's own constant — not tile's
// _HNSW_DIM, just happens to share the same default value).
//
// Mirrors LayoutFlatPredictor exactly: Linear(64,64,bias) -> LeakyReLU(0.01) ->
// Linear(64,1,bias=False) — a 2-layer, no-final-bias shape, unlike tile's 3-layer
// TPUGraphsRuntimePredictor (which InnerProductSpace/MLPInnerProduct in space_ip.h mirrors).
#include "hnswlib.h"
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <string>

float layout_weight0[64 * 64];
float layout_bias0[64];
float layout_weight1[64];

namespace hnswlib {

static float
LayoutMLPInnerProduct(const void *pVect1, const void *pVect2, const void *qty_ptr) {
    // Element-wise add graph_emb (64) and sched_emb (64) — matches _LayoutFlatCombiner
    float combined[64];
    for (int i = 0; i < 64; i++)
        combined[i] = ((float *)pVect1)[i] + ((float *)pVect2)[i];

    // Layer 0: Linear(64 -> 64, bias) + LeakyReLU(0.01)
    float out0[64];
    for (int o = 0; o < 64; o++) {
        out0[o] = layout_bias0[o];
        for (int i = 0; i < 64; i++)
            out0[o] += combined[i] * layout_weight0[o * 64 + i];
        out0[o] = out0[o] > 0.0f ? out0[o] : 0.01f * out0[o];
    }

    // Layer 1: Linear(64 -> 1, bias=False)
    float res = 0.0f;
    for (int i = 0; i < 64; i++)
        res += out0[i] * layout_weight1[i];

    return res;
}

class LayoutInnerProductSpace : public SpaceInterface<float> {
    DISTFUNC<float> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

public:
    LayoutInnerProductSpace(size_t dim) {
        fstdistfunc_ = LayoutMLPInnerProduct;
        dim_ = dim;
        data_size_ = dim * sizeof(float);

        char *env_val = getenv("TPUGRAPHS_HOME");
        if (env_val == NULL) {
            std::cout << "ERR: environment variable TPUGRAPHS_HOME not set" << std::endl;
            exit(1);
        }
        std::string prefix = std::string(env_val) + "/hnswlib/TPUGRAPHS_COSTMODEL_LAYOUT/";

        std::ifstream f0, f1, b0_;
        f0.open(prefix + "weight0.txt");
        f1.open(prefix + "weight1.txt");
        if (!f0.is_open() || !f1.is_open()) {
            std::cout << "ERR: could not open weight files in " << prefix << std::endl;
            exit(1);
        }
        for (int i = 0; i < 64 * 64; i++) f0 >> layout_weight0[i];
        for (int i = 0; i < 64;      i++) f1 >> layout_weight1[i];
        f0.close(); f1.close();

        b0_.open(prefix + "bias0.txt");
        if (!b0_.is_open()) {
            std::cout << "ERR: could not open bias file in " << prefix << std::endl;
            exit(1);
        }
        for (int i = 0; i < 64; i++) b0_ >> layout_bias0[i];
        b0_.close();
    }

    size_t get_data_size() { return data_size_; }
    DISTFUNC<float> get_dist_func() { return fstdistfunc_; }
    void *get_dist_func_param() { return &dim_; }
    ~LayoutInnerProductSpace() {}
};

}
