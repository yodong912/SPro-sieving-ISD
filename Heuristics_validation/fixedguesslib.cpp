/* Fixed-guess occupancy experiment following the quadratic-sieve
 * implementation used for the experiments of DEEK24, Section 6.2. */
#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>

using namespace std;

#define max_n maxn

typedef bitset<max_n> binvec;
typedef vector<binvec> binmat;
typedef unordered_set<binvec> binset;

size_t n, l;
binmat H;
binvec syndrome;
mt19937_64 generator;

inline int64_t popcnt(const binvec &x)
{
    int64_t result = 0;
    const uint64_t *words = reinterpret_cast<const uint64_t *>(&x);
    for (int j = 0; j < max_n / 64; ++j) {
        result += __builtin_popcountll(words[j]);
    }
    return result;
}

inline bool parity(const binvec &x, const binvec &h)
{
    return popcnt(x & h) & 1;
}

inline bool has_required_syndrome(const binvec &x)
{
    for (uint64_t i = 0; i < l; ++i) {
        if (parity(x, H[i]) != syndrome[i]) return false;
    }
    return true;
}

inline binvec read_vector(const char *values)
{
    binvec result;
    result.reset();
    for (uint64_t i = 0; i < n; ++i) result[i] = values[i];
    return result;
}

extern "C" {
void _setup(uint64_t n_, uint64_t l_, char *H_, char *syndrome_,
            uint64_t seed)
{
    n = n_;
    l = l_;
    assert(n <= max_n);
    generator.seed(seed);
    H.clear();
    size_t offset = 0;
    for (uint64_t i = 0; i < l; ++i) {
        binvec row;
        row.reset();
        for (uint64_t j = 0; j < n; ++j) row[j] = H_[offset++];
        H.push_back(row);
    }
    syndrome.reset();
    for (uint64_t i = 0; i < l; ++i) syndrome[i] = syndrome_[i];
}

void _run(char *input0_, char *input1_, uint64_t input_size,
          uint64_t output_weight, uint64_t output_size, long int *stats,
          uint64_t *output_values)
{
    vector<binvec> input0, input1;
    input0.reserve(input_size);
    input1.reserve(input_size);
    for (uint64_t i = 0; i < input_size; ++i) {
        input0.push_back(read_vector(input0_ + i * n));
        input1.push_back(read_vector(input1_ + i * n));
    }

    int64_t tried = 0;
    int64_t found = 0;
    binset distinct;
    for (const binvec &x : input0) {
        for (const binvec &y : input1) {
            ++tried;
            binvec z = x ^ y;
            if (popcnt(z) != static_cast<int64_t>(output_weight)) continue;
            if (!has_required_syndrome(z)) continue;
            ++found;
            distinct.insert(z);
        }
    }

    bool success = distinct.size() >= output_size;
    uint64_t stored = 0;
    if (success) {
        vector<binvec> shuffled(distinct.begin(), distinct.end());
        shuffle(shuffled.begin(), shuffled.end(), generator);
        for (uint64_t i = 0; i < output_size; ++i) {
            output_values[stored++] = shuffled[i].to_ullong();
        }
    }

    stats[0] = success ? 1 : 0;
    stats[1] = tried;
    stats[2] = found;
    stats[3] = distinct.size();
    stats[4] = found - distinct.size();
    stats[5] = max<int64_t>(0, distinct.size() - output_size);
    stats[6] = stored;
}
}
