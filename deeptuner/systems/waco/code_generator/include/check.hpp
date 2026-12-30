// The measurement protocol and the output check shared by the WACO drivers.
//
// WACO_PROTOCOL selects how a schedule is measured:
//   checked  (the default) every kernel is run once with check operands on a zeroed output and
//            compared with a double-precision reference that does not use TACO, before it is
//            timed. Timing then uses WACO's operands (all ones), and one rule for every kernel:
//            the warm-up runs, then the median of the timed runs, their counts set by the first
//            warm-up's time (run_scaled in execution_manager.hpp: timed runs near 1 s in total,
//            5 to 30 of them for SpMM and SDDMM, 5 to 50 for SpMV). FixedCSR keeps fixed counts.
//   legacy   upstream WACO's measurement: no output check, and a kernel whose warm-up run takes
//            over 100 ms (a timed run over 1000 ms for a 3-operand kernel) returns that one run's
//            time. Kept only to re-measure the way earlier labels were measured.
// Compile failures are caught under both (execution_manager.hpp).
//
// How the check keeps timing unchanged: A is packed once per schedule, with each nonzero's value
// carrying its CSR position (a tag). pack() moves values and never computes with them, so after
// packing every slot names the nonzero stored in it. The check replaces each tag with that
// nonzero's check value, and afterwards every nonzero slot with 1, which is the packing WACO's
// all-ones A gives. Dense operands are swapped with check copies and back.
//
// WACO_BUDGET_MS, under checked only, bounds a kernel's own time: a kernel whose check call takes
// longer is not timed, and the driver prints OVER_BUDGET i <ms> instead, so a kernel over the
// budget costs one call rather than the warm-up and timed rounds. Unset or empty means no budget.
// The driver announces the budget it applies (BUDGET <ms>) after the protocol.
//
// WACO_CHECK_PERTURB is a negative control for tests and audits: "schedules" adds 1 to one output
// element in every schedule's check, "all" also in FixedCSR's. The driver announces it, so an
// executor can refuse to record the output.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

enum class Protocol { checked, legacy };
enum class Perturb { none, schedules, all };

inline Protocol read_protocol() {
  const char* v = getenv("WACO_PROTOCOL");
  std::string s = v ? v : "checked";
  if (s == "checked") return Protocol::checked;
  if (s == "legacy") return Protocol::legacy;
  std::cerr << "WACO input error: WACO_PROTOCOL=" << s << "; expected checked or legacy" << std::endl;
  exit(3);
}

inline Perturb read_perturb() {
  const char* v = getenv("WACO_CHECK_PERTURB");
  std::string s = v ? v : "";
  if (s.empty()) return Perturb::none;
  if (s == "schedules") return Perturb::schedules;
  if (s == "all") return Perturb::all;
  std::cerr << "WACO input error: WACO_CHECK_PERTURB=" << s << "; expected schedules or all" << std::endl;
  exit(3);
}

// The harness's version: the executor refuses a driver that announces another (rebuild).
// 2: output check, compile failures, one timing rule. 3: COST lines. 4: the kernel-time budget
// (BUDGET, OVER_BUDGET) and a COMPILED marker between a schedule's compile and its check.
// 5: under checked, a schedule's warm-up and timed counts are set by its first warm-up's time.
constexpr int HARNESS_VERSION = 5;

inline double read_budget_ms(Protocol p) {
  const char* v = getenv("WACO_BUDGET_MS");
  if (!v || !*v) return 0;
  char* end = nullptr;
  double ms = strtod(v, &end);
  if (*end != '\0' || !(ms > 0) || !std::isfinite(ms)) {
    std::cerr << "WACO input error: WACO_BUDGET_MS=" << v << "; expected a positive number of ms" << std::endl;
    exit(3);
  }
  if (p != Protocol::checked) {
    std::cerr << "WACO input error: WACO_BUDGET_MS needs WACO_PROTOCOL=checked: the budget reads the check call" << std::endl;
    exit(3);
  }
  return ms;
}

// Announced on stdout before anything else, so an executor can tell which protocol ran.
inline void announce(Protocol p, Perturb q, double budget_ms) {
  std::cout << "PROTOCOL " << (p == Protocol::checked ? "checked" : "legacy") << " " << HARNESS_VERSION << std::endl;
  if (budget_ms > 0) std::cout << "BUDGET " << budget_ms << std::endl;
  if (q != Perturb::none) std::cout << "CHECK_PERTURB " << (q == Perturb::all ? "all" : "schedules") << std::endl;
}

// Tags are offset into the normal floats: a kernel library built with -ffast-math can switch on
// flush-to-zero for the whole process, and a denormal tag would then compare equal to 0.
inline float tag_of(int64_t e) {
  uint32_t b = (uint32_t)(e + 1) + 0x00800000u;
  float f;
  memcpy(&f, &b, sizeof f);
  return f;
}

inline int64_t untag(float f) {
  uint32_t b;
  memcpy(&b, &f, sizeof b);
  return b == 0 ? -1 : (int64_t)b - 0x00800000 - 1;
}

// Check operand values: |x| in [0.5, 1) with a random sign, never 0, so a slot holding a nonzero
// is never taken for padding. Counter-based (splitmix64 of stream and index), so the operands are
// filled in parallel and every process of a matrix computes the same reference.
inline float check_value(uint64_t stream, uint64_t i) {
  uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull ^ (stream * 0xD1B54A32D192ED03ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  float m = 0.5f + 0.5f * (float)((z >> 40) & 0xFFFFFF) / 16777216.0f;
  return (z & 1) ? -m : m;
}

inline void fill_check_values(std::vector<float>& v, uint64_t stream) {
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < (int64_t)v.size(); i++) v[i] = check_value(stream, (uint64_t)i);
}

// Which CSR entries survive packing. Of entries repeated at one (row, column), pack() writes the
// last in its sorted order, the largest tag, i.e. the last in CSR order; the others are lost, as
// they are with WACO's all-ones values.
inline std::vector<char> survivors(const std::vector<int>& pos, const std::vector<int>& crd) {
  std::vector<char> alive(crd.size(), 1);
  const int rows = (int)pos.size() - 1;
  #pragma omp parallel
  {
    std::vector<std::pair<int, int>> cols;
    #pragma omp for schedule(dynamic, 256)
    for (int i = 0; i < rows; i++) {
      if (pos[i + 1] - pos[i] < 2) continue;
      cols.clear();
      for (int p = pos[i]; p < pos[i + 1]; p++) cols.push_back({crd[p], p});
      std::sort(cols.begin(), cols.end());
      for (size_t q = 0; q + 1 < cols.size(); q++)
        if (cols[q].first == cols[q + 1].first) alive[cols[q].second] = 0;
    }
  }
  return alive;
}

// Replaces each tag in A's packed values with that nonzero's check value. Returns the number of
// slots and nonzeros that disagree with `alive`: an unknown, dead or repeated tag, or a surviving
// nonzero with no slot. slot_of[e] is A's slot for nonzero e (-1 if it has none).
inline long tags_to_values(std::vector<float>& packed, const std::vector<float>& a,
                           const std::vector<char>& alive, std::vector<int64_t>& slot_of) {
  const int64_t nnz = (int64_t)a.size();
  slot_of.assign(nnz, -1);
  long bad = 0, occupied = 0;
  #pragma omp parallel for reduction(+:bad, occupied)
  for (int64_t s = 0; s < (int64_t)packed.size(); s++) {
    int64_t e = untag(packed[s]);
    if (e < 0) continue;
    if (e >= nnz || !alive[e]) { bad++; packed[s] = 0.0f; continue; }
    occupied++;
    slot_of[e] = s;  // a repeated tag races here; it is counted below either way
    packed[s] = a[e];
  }
  long found = 0, live = 0;
  #pragma omp parallel for reduction(+:found, live)
  for (int64_t e = 0; e < nnz; e++) {
    if (!alive[e]) continue;
    live++;
    if (slot_of[e] >= 0) found++;
  }
  return bad + (occupied - found) + (live - found);
}

// After the check: every nonzero slot back to 1, WACO's value for A.
inline void values_to_ones(std::vector<float>& packed) {
  #pragma omp parallel for schedule(static)
  for (int64_t s = 0; s < (int64_t)packed.size(); s++)
    if (packed[s] != 0.0f) packed[s] = 1.0f;
}

// bad: elements outside |got - ref| <= 1e-3 * scale + 1e-7 (scale is the sum of the absolute
// terms); worst: the largest |got - ref| / scale seen.
struct Verdict {
  long bad = 0;
  double worst = 0.0;
};

inline bool within(double got, double ref, double scale, double& ratio) {
  double err = fabs(got - ref);
  bool ok = err <= 1e-3 * scale + 1e-7;  // false for NaN
  ratio = (err == err) ? err / (scale + 1e-30) : INFINITY;
  return ok;
}

// A dense output: its first n elements against the reference.
inline Verdict compare_dense(const std::vector<float>& got, const std::vector<float>& ref,
                             const std::vector<float>& scale, int64_t n) {
  Verdict v;
  if ((int64_t)got.size() < n) { v.bad = n; v.worst = INFINITY; return v; }
  long bad = 0;
  double worst = 0.0;
  #pragma omp parallel for reduction(+:bad) reduction(max:worst)
  for (int64_t x = 0; x < n; x++) {
    double r;
    if (!within(got[x], ref[x], scale[x], r)) bad++;
    if (r > worst) worst = r;
  }
  v.bad = bad;
  v.worst = worst;
  return v;
}

// An output stored at A's slots (SDDMM): nonzero e's value is at slot_of[e], and every other slot
// must stay 0. The output is left all zero, as packing leaves it.
inline Verdict compare_at_slots(std::vector<float>& got, const std::vector<int64_t>& slot_of,
                                const std::vector<char>& alive, const std::vector<float>& ref,
                                const std::vector<float>& scale) {
  long bad = 0;
  double worst = 0.0;
  const int64_t size = (int64_t)got.size();
  #pragma omp parallel for reduction(+:bad) reduction(max:worst)
  for (int64_t e = 0; e < (int64_t)slot_of.size(); e++) {
    if (!alive[e]) continue;
    int64_t s = slot_of[e];
    if (s < 0 || s >= size) { bad++; worst = INFINITY; continue; }
    double r;
    if (!within(got[s], ref[e], scale[e], r)) bad++;
    if (r > worst) worst = r;
    got[s] = 0.0f;
  }
  long stray = 0;
  #pragma omp parallel for reduction(+:stray)
  for (int64_t s = 0; s < size; s++)
    if (got[s] != 0.0f) { stray++; got[s] = 0.0f; }
  Verdict v;
  v.bad = bad + stray;
  v.worst = stray ? INFINITY : worst;
  return v;
}
