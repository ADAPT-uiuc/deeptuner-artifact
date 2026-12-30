#include <iostream>
#include <string>
#include <random>
#include <set>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <map>
#include <immintrin.h>
#include <vector>
#include <fstream>
#include <limits>
#include <cmath>
#include <iomanip>
#include "format_schedule.hpp"
#include "execution_manager.hpp"
#include "check.hpp"
#include "time.hpp"
using namespace std;

default_random_engine generator(chrono::system_clock::now().time_since_epoch().count());
uniform_real_distribution<float> uniform(-1.0, 1.0);

int roundup(int num, int multiple) {
  return ((num+multiple-1)/multiple) * multiple;
}

int main(int argc, char* argv[]) {
  if (argc != 3) { cout << "Wrong arguments" << endl; exit(-1); }
  string mtx_name(argv[1]);
  const Protocol protocol = read_protocol();
  const Perturb perturb = read_perturb();
  const bool checked = protocol == Protocol::checked;
  const double budget_ms = read_budget_ms(protocol);
  announce(protocol, perturb, budget_ms);

  //////////////////////////
  // Reading CSR A from file
  //////////////////////////
  int num_row, num_col, num_nonzero;
  // Open read-only. fstream's default mode is in|out, which fails on a read-only file and
  // left the dimensions uninitialized, so the run went on with garbage sizes.
  ifstream csr(argv[1], ios::in | ios::binary);
  if (!csr) { cerr << "WACO input error: cannot open matrix " << argv[1] << endl; return 3; }
  csr.read((char*)&num_row, sizeof(int));
  csr.read((char*)&num_col, sizeof(int));
  csr.read((char*)&num_nonzero, sizeof(int));
  if (!csr || num_row <= 0 || num_col <= 0 || num_nonzero < 0) {
    cerr << "WACO input error: bad header in " << argv[1] << endl;
    return 3;
  }
  vector<int> A_crd(num_nonzero);
  vector<int> A_pos(num_row+1);
  vector<float> A_val(num_nonzero);
  for (int i=0; i<num_row+1; i++) {
    int data;
    csr.read((char*)&data, sizeof(data));
    A_pos[i] = data;
  }
  for (int i=0; i<num_nonzero; i++) {
    int data;
    csr.read((char*)&data, sizeof(data));
    A_crd[i] = data;
    A_val[i] = checked ? tag_of(i) : 1.0f;  // checked: the tag, replaced by 1 before timing 
  }
  if (!csr) { cerr << "WACO input error: " << argv[1] << " is shorter than its header says" << endl; return 3; }
  csr.close();
  cout << "NUMROW : " << num_row << " / NUMCOL : " << num_col << " / NNZ : " << num_nonzero << " "  ;
  cout << endl;

  vector<pair<uint64_t, float>> coo(num_nonzero);
  int col_digit2 = (int)(ceil(log2(num_col)));
  #pragma omp parallel for schedule(dynamic, 8)
  for (int i = 0; i<num_row; i++) {
    for(int j = A_pos[i]; j<A_pos[i+1]; j++) {
      uint64_t i_ = (((uint64_t)i) << col_digit2);
      uint64_t t = i_ | A_crd[j];
      coo[j] = {t, A_val[j]};
    }
  }

  ////////////////////////////
  // Generating Random Dense B
  ////////////////////////////
  int N = 1;
  vector<float> B = vector<float>(roundup(num_col,1<<16)*N,1);
 
  ////////////////////////////
  // Generating Dense Output C
  ////////////////////////////
  vector<float> C1 = vector<float>(roundup(num_row,1<<16)*N,0);

  ////////////////////////////
  // Output check (checked protocol): operands and a reference computed once per matrix
  ////////////////////////////
  vector<char> alive;
  vector<float> a_check, B_check, ref, scale;
  const int64_t n_out = (int64_t)num_row;
  if (checked) {
    auto t_ref = Clock::now();
    alive = survivors(A_pos, A_crd);
    a_check.resize(num_nonzero);
    B_check.resize(B.size());
    fill_check_values(a_check, 1);
    fill_check_values(B_check, 2);
    ref.resize(n_out);
    scale.resize(n_out);
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < num_row; i++) {
      double acc = 0.0, ab = 0.0;
      for (int p = A_pos[i]; p < A_pos[i+1]; p++) {
        if (!alive[p]) continue;
        double t = (double)a_check[p] * B_check[A_crd[p]];
        acc += t;
        ab += fabs(t);
      }
      ref[i] = (float)acc;
      scale[i] = (float)ab;
    }
    cerr << "REFERENCE " << compute_clock(Clock::now(), t_ref) << " ms" << endl;
  }
  /////////////////////
  // Kernel Computation
  /////////////////////
  ExecutionManager M;
  M.set_legacy_timing(!checked);
  vector<FormatInfo> TensorA, TensorB, TensorC;
  TensorC.push_back({"i", num_row, UNCOMPRESSED});
  TensorA.push_back({"i", num_row, UNCOMPRESSED});
  TensorA.push_back({"k", num_col, COMPRESSED});
  TensorB.push_back({"k", num_col, UNCOMPRESSED});
  M.add_tensor("C", TensorC, C1, true);
  M.add_tensor("A", TensorA, coo, false); 
  M.add_tensor("B", TensorB, B, false);

  cout << "Use " << NUMCORE << " Threads" << endl; 

  // One call with the check operands on a zeroed output, then WACO's operands back for timing.
  double call_ms = 0;   // the last check call's kernel time, which the budget reads
  auto check = [&](bool perturb_output) {
    vector<int64_t> slot_of;
    long tag_bad = tags_to_values(M.get_tensor("A").get_vals(), a_check, alive, slot_of);
    M.get_tensor("B").swap_vals(B_check);
    vector<float>& c = M.get_tensor("C").get_vals();
    fill(c.begin(), c.end(), 0.0f);
    auto t_call = Clock::now();
    M.call_once();
    call_ms = compute_clock(Clock::now(), t_call);
    if (perturb_output) c[n_out / 2] += 1.0f;
    Verdict v = compare_dense(c, ref, scale, n_out);
    v.bad += tag_bad;
    values_to_ones(M.get_tensor("A").get_vals());
    M.get_tensor("B").swap_vals(B_check);
    return v;
  };

  M.init_all();
  M.parallelize("i", 48, 128);
  M.pack_all();
  auto t_fixed_compile = Clock::now();
  try {
    M.compile();
  } catch (const CompileFailed& e) {
    cerr << "WACO harness error: FixedCSR did not compile: " << e.what() << endl;
    return 4;
  }
  double fixed_compile_ms = compute_clock(Clock::now(), t_fixed_compile);
  double fixed_check_ms = 0;
  if (checked) {
    auto t_check = Clock::now();
    Verdict v = check(perturb == Perturb::all);
    double check_ms = compute_clock(Clock::now(), t_check);
    fixed_check_ms = check_ms;
    if (v.bad) {
      cerr << "WACO harness error: FixedCSR output wrong in " << v.bad << " elements (worst " << v.worst << ")" << endl;
      return 4;
    }
    cerr << "CHECK fixedcsr ok " << v.worst << " " << check_ms << endl;
  }
  stringstream fixedCSR;
  auto t_fixed_run = Clock::now();
  fixedCSR << "FixedCSR : " << M.run(10, 50, false) << " ms" << endl;
  double fixed_run_ms = compute_clock(Clock::now(), t_fixed_run);
  // Printed now, not at exit, so that a process killed mid-batch still reports its baseline.
  cout << fixedCSR.str() << flush;
  cerr << "COST fixedcsr " << fixed_compile_ms << " " << fixed_check_ms << " " << fixed_run_ms << " "
       << M.last_rounds << " " << M.last_p25 << " " << M.last_p75 << endl;

  string arg(argv[2]);
  ifstream arg_file(arg);
  if (!arg_file) { cerr << "WACO input error: cannot open schedules " << arg << endl; return 3; }
  string schedule;

  string bestSuperSchedule;
  float bestTime=1000000000;
  // On stderr, BEGIN tells a watchdog which schedule is running; INVALID, COMPILE_FAILED and
  // WRONG say why one failed, COMPILED that its compile is done, CHECK that its output passed
  // before it was timed, OVER_BUDGET that its check call took longer than the budget (it is not
  // timed), and COST what its compile, check and timing took.
  int schedule_index = -1;
  for (; getline(arg_file, schedule) ;) {
    schedule_index++;
    cerr << "BEGIN " << schedule_index << endl;
    stringstream ss(schedule);
    int isplit, ksplit, jsplit;
    vector<string> r(4);
    vector<int> f(4);
    string pidx;
    int pnum, pchunk;
    ss >> isplit >> ksplit;    
    ss >> r[0] >> r[1] >> r[2] >> r[3]; 
    ss >> f[0] >> f[1] >> f[2] >> f[3];  
    ss >> pidx >> pnum >> pchunk;
    
    if (isplit == 1) {
      r.erase(find(r.begin(), r.end(), "i0"));
      auto itr = find(r.begin(), r.end(), "i1");
      *itr = "i";
    } if (ksplit == 1) {
      r.erase(find(r.begin(), r.end(), "k0"));
      auto itr = find(r.begin(), r.end(), "k1");
      *itr = "k";
    } 

    // Extract format order of A
    vector<string> rA;
    for (string idx : r) {
      if (idx[0] == 'i' || idx[0] == 'k') {
        rA.push_back(idx);
      }
    }
    
    try {
      M.init_all();
      if (isplit != 1) { M.fsplit("A", "i", "i1", "i0", isplit);}
      if (ksplit != 1) { M.fsplit("A", "k", "k1", "k0", ksplit);}
      M.lreorder(r);
      M.freorder("A", rA);
      if (isplit != 1) { 
        M.fmode("A", "i1", f[0]==0 ? COMPRESSED : UNCOMPRESSED)
         .fmode("A", "i0", f[1]==0 ? COMPRESSED : UNCOMPRESSED)
         .parallelize(pidx, pnum, pchunk);
      } else { 
        M.fmode("A", "i", f[0]==0 ? COMPRESSED : UNCOMPRESSED)
         .parallelize("i", pnum, pchunk);
      } 
      if (ksplit != 1) { 
        M.fmode("A", "k1", f[2]==0 ? COMPRESSED : UNCOMPRESSED)
         .fmode("A", "k0", f[3]==0 ? COMPRESSED : UNCOMPRESSED);
      } else { 
        M.fmode("A", "k", f[2]==0 ? COMPRESSED : UNCOMPRESSED); 
      }
      M.pack_all();
      auto t_compile = Clock::now();
      M.compile();
      double compile_ms = compute_clock(Clock::now(), t_compile);
      cerr << "COMPILED " << schedule_index << " " << compile_ms << endl;
      double check_ms = 0;
      if (checked) {
        auto t_check = Clock::now();
        Verdict v = check(perturb != Perturb::none);
        check_ms = compute_clock(Clock::now(), t_check);
        if (v.bad) {
          cerr << "WRONG " << schedule_index << " " << v.bad << " " << v.worst << " " << check_ms << endl;
          continue;
        }
        cerr << "CHECK " << schedule_index << " ok " << v.worst << " " << check_ms << endl;
        if (budget_ms > 0 && call_ms > budget_ms) {
          cerr << "OVER_BUDGET " << schedule_index << " " << call_ms << endl;
          continue;
        }
      }
      auto t_run = Clock::now();
      float avgtime = checked ? M.run_scaled(10, 50) : M.run(10,50,false);
      double run_ms = compute_clock(Clock::now(), t_run);
      
      cout << "Testing Candidate SuperSchedules... " << schedule << " = " << avgtime << " ms" << endl;
      cerr << "COST " << schedule_index << " " << compile_ms << " " << check_ms << " " << run_ms << " "
           << M.last_rounds << " " << M.last_p25 << " " << M.last_p75 << endl;
      if (bestTime > avgtime) {
        bestTime = avgtime;
        bestSuperSchedule = schedule;
      }
    } catch (const CompileFailed& e) {
      cerr << "COMPILE_FAILED " << schedule_index << " " << e.what() << endl;
    } catch(...) {
      cerr << "INVALID " << schedule_index << endl;
    }
  }
  cout << endl;
  cout << "SuperSchedule found by WACO : " << bestSuperSchedule << endl; 
  cout << "WACO : " << bestTime << " ms" << endl;
  return 0;
} 
