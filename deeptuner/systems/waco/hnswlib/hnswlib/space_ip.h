#pragma once
#include "hnswlib.h"
#include <algorithm>
#include <fstream>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

float weight0[256*128];
float weight1[128*64];
float weight2[64*1];
float bias0[128];
float bias1[64];
float bias2[1];

const int embedsz = 256; //SpMV

namespace hnswlib {

    static float
    InnerProduct(const void *pVect1, const void *pVect2, const void *qty_ptr) {
        size_t dim = *((size_t *) qty_ptr);

        //Concatenate
        float in[embedsz];
        for (int i = 0; i<embedsz/2; i++) {
          in[i] = ((float*) pVect1)[i]; //Query
          in[i+embedsz/2] = ((float*) pVect2)[i]; //Item
        }

        // 1. Linear(256,128)+BN+ReLU
        float out0[128];
        for (int o = 0; o<128; o++) {
          out0[o] = bias0[o];
          for (int i = 0; i<embedsz; i++) {
            out0[o] += in[i] * weight0[o*embedsz+i]; 
          }
          // ReLU
          out0[o] = std::max(out0[o], (float)0.0); 
        }

        // 2. Linear(128,64)+ReLU
        float out1[64];
        for (int o = 0; o<64; o++) {
          out1[o] = bias1[o];
          for (int i = 0; i<128; i++) {
            out1[o] += out0[i] * weight1[o*128+i]; 
          }
          out1[o] = std::max(out1[o], (float)0.0); //ReLU
        }
        
        // 3. Linear(64,1)
        float res = bias2[0];
        for (int i = 0; i<64; i++) {
          res += out1[i]*weight2[i]; 
        }
        
        return res;
    }

    // Reads exactly n values or throws.
    static std::vector<float> read_weights(const std::string &path, size_t n) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open cost-model weights " + path);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; i++) {
            if (!(f >> v[i]))
                throw std::runtime_error("cost-model weights " + path + " hold fewer than " +
                                         std::to_string(n) + " values");
        }
        float extra;
        if (f >> extra)
            throw std::runtime_error("cost-model weights " + path + " hold more than " +
                                     std::to_string(n) + " values");
        return v;
    }

    class InnerProductSpace : public SpaceInterface<float> {

        DISTFUNC<float> fstdistfunc_;
        size_t data_size_;
        size_t dim_;
    public:
        InnerProductSpace(size_t dim) {
            fstdistfunc_ = InnerProduct;
            dim_ = dim;
            data_size_ = dim * sizeof(float);

            // The weights come from the directory the caller exported them to, never from a
            // fixed path under WACO_HOME: runs on one host would read each other's model.
            char* dir_val = getenv("WACO_COSTMODEL_DIR");
            if (dir_val == NULL || dir_val[0] == '\0') {
              throw std::runtime_error("WACO_COSTMODEL_DIR is not set: export the cost model's "
                                       "weights and point it at them before building an ip index");
            }
            std::string costmodel_dir = std::string(dir_val) + "/";
            // All six files are read before any is copied: the arrays are shared by every ip
            // index in the process, so a bad file must not leave them half replaced.
            std::vector<float> w0 = read_weights(costmodel_dir + "weight0.txt", 256*128);
            std::vector<float> w1 = read_weights(costmodel_dir + "weight1.txt", 128*64);
            std::vector<float> w2 = read_weights(costmodel_dir + "weight2.txt", 64*1);
            std::vector<float> b0 = read_weights(costmodel_dir + "bias0.txt", 128);
            std::vector<float> b1 = read_weights(costmodel_dir + "bias1.txt", 64);
            std::vector<float> b2 = read_weights(costmodel_dir + "bias2.txt", 1);
            std::copy(w0.begin(), w0.end(), weight0);
            std::copy(w1.begin(), w1.end(), weight1);
            std::copy(w2.begin(), w2.end(), weight2);
            std::copy(b0.begin(), b0.end(), bias0);
            std::copy(b1.begin(), b1.end(), bias1);
            std::copy(b2.begin(), b2.end(), bias2);
        }

        size_t get_data_size() {
            return data_size_;
        }

        DISTFUNC<float> get_dist_func() {
            return fstdistfunc_;
        }

        void *get_dist_func_param() {
            return &dim_;
        }

    ~InnerProductSpace() {}
    };


}
