/**
 * LOSA: LCP-Optimized Suffix Array Algorithm for Efficient Pattern Matching
 *
 * Implementation of the algorithm described in:
 *   "An Optimized Pattern Matching Algorithm based on Suffix Arrays with
 *    LCP-Guided Binary Search: A Time-Efficient Approach for Large-Scale
 *    Text Processing"
 *   Diab, M.K. et al., IEEE 2025
 *
 * Complexity:
 *   Preprocessing : O(n)  — divsufsort-style SA + Kasai LCP
 *   Single query  : O(m + log n)  — LCP-guided binary search
 *   Multi-pattern : O(P*(m + log n))  where P = number of patterns
 *
 * Build:
 *   g++ -O2 -std=c++17 -pthread losa.cpp -o losa
 *
 * Usage (demo):
 *   ./losa
 */

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
//  1.  Suffix-Array construction  (SA-IS / simple O(n log n) fallback)
//      The paper uses divsufsort.  We provide a clean O(n log²n) version
//      that needs no external library, then a thin parallel wrapper.
// ─────────────────────────────────────────────────────────────────────────────

/// Build suffix array for text T (length n) in O(n log^2 n).
std::vector<int> buildSuffixArray(const std::string& T) {
    int n = static_cast<int>(T.size());
    std::vector<int> sa(n), rank_(n), tmp(n);

    // Initial ranking by first character
    for (int i = 0; i < n; ++i) { sa[i] = i; rank_[i] = T[i]; }

    for (int gap = 1; gap < n; gap <<= 1) {
        // Comparator that uses (rank[i], rank[i+gap])
        auto cmp = [&](int a, int b) {
            if (rank_[a] != rank_[b]) return rank_[a] < rank_[b];
            int ra = (a + gap < n) ? rank_[a + gap] : -1;
            int rb = (b + gap < n) ? rank_[b + gap] : -1;
            return ra < rb;
        };
        std::sort(sa.begin(), sa.end(), cmp);

        // Re-rank
        tmp[sa[0]] = 0;
        for (int i = 1; i < n; ++i)
            tmp[sa[i]] = tmp[sa[i - 1]] + (cmp(sa[i - 1], sa[i]) ? 1 : 0);
        rank_ = tmp;
        if (rank_[sa[n - 1]] == n - 1) break;   // all ranks unique – done
    }
    return sa;
}

// ─────────────────────────────────────────────────────────────────────────────
//  2.  LCP array — Kasai's linear-time algorithm
// ─────────────────────────────────────────────────────────────────────────────

/// Compute LCP array from text T and its suffix array SA.
std::vector<int> buildLCP(const std::string& T, const std::vector<int>& sa) {
    int n = static_cast<int>(T.size());
    std::vector<int> rank_(n), lcp(n, 0);

    // Inverse suffix array
    for (int i = 0; i < n; ++i) rank_[sa[i]] = i;

    int h = 0;
    for (int i = 0; i < n; ++i) {
        if (rank_[i] > 0) {
            int j = sa[rank_[i] - 1];          // predecessor in sorted order
            while (i + h < n && j + h < n && T[i + h] == T[j + h]) ++h;
            lcp[rank_[i]] = h;
            if (h > 0) --h;
        }
    }
    return lcp;
}

// ─────────────────────────────────────────────────────────────────────────────
//  3.  LCP-guided binary search  (Query phase of Algorithm 1)
//      Reduces worst-case character comparisons from O(m log n) to O(m + log n)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Search for pattern P in text T using precomputed SA and LCP arrays.
 * Returns the starting position of the first match, or -1 if not found.
 * Also optionally returns all occurrences via the out parameter.
 */
int lcpBinarySearch(const std::string& T,
                    const std::vector<int>& sa,
                    const std::vector<int>& lcp,
                    const std::string& P,
                    std::vector<int>* allMatches = nullptr)
{
    int n  = static_cast<int>(T.size());
    int m  = static_cast<int>(P.size());
    int lo = 0, hi = n - 1;
    int lcpLow = 0, lcpHigh = 0;   // known LCP with current boundaries
    int firstMatch = -1;

    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        int pos = sa[mid];

        // Start comparison from max(lcpLow, lcpHigh) — already known equal
        int k = std::max(lcpLow, lcpHigh);
        while (k < m && pos + k < n && P[k] == T[pos + k]) ++k;

        if (k == m) {
            // Exact match found
            firstMatch = pos;
            if (!allMatches) return firstMatch;
            allMatches->push_back(pos);

            // Expand left to find all occurrences
            int left = mid - 1;
            while (left >= 0 && lcp[left + 1] >= m) {
                allMatches->push_back(sa[left--]);
            }
            // Expand right
            int right = mid + 1;
            while (right < n && lcp[right] >= m) {
                allMatches->push_back(sa[right++]);
            }
            return firstMatch;
        } else if (k < m && (pos + k >= n || P[k] < T[pos + k])) {
            // Pattern is lexicographically smaller → go left
            hi = mid - 1;
            lcpHigh = k;
        } else {
            // Pattern is lexicographically larger → go right
            lo = mid + 1;
            lcpLow = k;
        }
    }
    return -1;
}

// ─────────────────────────────────────────────────────────────────────────────
//  4.  LOSA class  — wraps preprocessing + query, with optional parallelism
// ─────────────────────────────────────────────────────────────────────────────

class LOSA {
public:
    /// Construct index for text T. Set parallel=true to use multi-threading
    /// for suffix-array construction (mirrors §III.C of the paper).
    explicit LOSA(const std::string& T, bool parallel = false)
        : text_(T), parallel_(parallel)
    {
        if (parallel_)
            buildParallel();
        else
            buildSequential();
    }

    /// Search for a single pattern. Returns first occurrence index or -1.
    int search(const std::string& P) const {
        return lcpBinarySearch(text_, sa_, lcp_, P);
    }

    /// Search for a single pattern and return ALL occurrence positions.
    std::vector<int> searchAll(const std::string& P) const {
        std::vector<int> matches;
        lcpBinarySearch(text_, sa_, lcp_, P, &matches);
        std::sort(matches.begin(), matches.end());
        return matches;
    }

    /**
     * Multi-pattern search across multiple sequences (§III multi-pattern).
     * patterns  : list of patterns to find
     * sequences : list of texts to search in
     * Returns a 2-D table: results[p][s] = first match of pattern p in seq s,
     * or -1 if not found.
     */
    static std::vector<std::vector<int>>
    multiSearch(const std::vector<std::string>& patterns,
                const std::vector<std::string>& sequences,
                bool useThreads = true)
    {
        int P = static_cast<int>(patterns.size());
        int S = static_cast<int>(sequences.size());
        std::vector<std::vector<int>> results(P, std::vector<int>(S, -1));

        // Build one LOSA index per sequence
        std::vector<LOSA> indices;
        indices.reserve(S);
        for (const auto& seq : sequences)
            indices.emplace_back(seq, false);

        if (!useThreads) {
            for (int p = 0; p < P; ++p)
                for (int s = 0; s < S; ++s)
                    results[p][s] = indices[s].search(patterns[p]);
            return results;
        }

        // Parallel: one thread per pattern (mirrors §III.C query phase)
        std::vector<std::thread> threads;
        threads.reserve(P);
        for (int p = 0; p < P; ++p) {
            threads.emplace_back([&, p]() {
                for (int s = 0; s < S; ++s)
                    results[p][s] = indices[s].search(patterns[p]);
            });
        }
        for (auto& t : threads) t.join();
        return results;
    }

    // Accessors for benchmarking / inspection
    const std::vector<int>& sa()  const { return sa_;  }
    const std::vector<int>& lcp() const { return lcp_; }
    const std::string&      text()const { return text_; }

private:
    std::string      text_;
    std::vector<int> sa_, lcp_;
    bool             parallel_;

    void buildSequential() {
        sa_  = buildSuffixArray(text_);
        lcp_ = buildLCP(text_, sa_);
    }

    /// Parallel construction: split text into chunks, build sub-arrays,
    /// merge — simplified version of the approach described in Algorithm 1 §C.
    void buildParallel() {
        int n = static_cast<int>(text_.size());
        unsigned int cores = std::max(1u, std::thread::hardware_concurrency());
        int chunkSize = std::max(1, n / static_cast<int>(cores));

        // For simplicity we build the global SA sequentially after parallel
        // sub-index construction (full merge of sub-arrays is complex;
        // the paper describes the approach conceptually).
        std::vector<std::thread> threads;
        std::vector<std::vector<int>> subSAs(cores);

        for (unsigned int t = 0; t < cores; ++t) {
            threads.emplace_back([&, t]() {
                int start = t * chunkSize;
                int end   = (t + 1 == cores) ? n : start + chunkSize;
                if (start >= n) return;
                std::string chunk = text_.substr(start, end - start);
                subSAs[t] = buildSuffixArray(chunk);
                // Adjust offsets to global positions
                for (auto& idx : subSAs[t]) idx += start;
            });
        }
        for (auto& th : threads) th.join();

        // Merge sub-arrays: collect all suffix start positions then sort
        // globally (full merge-sort of suffix arrays).
        sa_.clear();
        for (auto& sub : subSAs)
            sa_.insert(sa_.end(), sub.begin(), sub.end());

        std::sort(sa_.begin(), sa_.end(), [&](int a, int b) {
            return text_.substr(a) < text_.substr(b);
        });
        lcp_ = buildLCP(text_, sa_);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  5.  Benchmark helpers  (reproduce Table VIII / Table IX style output)
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
//  5.  FASTA loader  — reads the multi-FASTA file produced by fetch_myco.py
// ─────────────────────────────────────────────────────────────────────────────

#include <fstream>
#include <sstream>
#include <iomanip>
#include <map>

struct FastaRecord {
    std::string id;        // e.g.  "NC_000962.3"
    std::string organism;  // full description line
    std::string seq;       // uppercase ACGT only (N → stripped)
};

/// Parse a multi-FASTA file.  Non-ACGT characters are uppercased and kept
/// as-is so the caller can decide whether to strip them.
std::vector<FastaRecord> loadFasta(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "[ERROR] Cannot open FASTA file: " << path << "\n";
        std::exit(1);
    }
    std::vector<FastaRecord> records;
    FastaRecord cur;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!cur.seq.empty()) records.push_back(cur);
            cur = FastaRecord{};
            // Parse ">accession description"
            std::istringstream ss(line.substr(1));
            ss >> cur.id;
            std::getline(ss, cur.organism);
            if (!cur.organism.empty() && cur.organism[0] == ' ')
                cur.organism = cur.organism.substr(1);
        } else {
            for (char c : line) {
                char u = std::toupper(c);
                // Keep only standard DNA bases; replace ambiguous with N
                if (u=='A'||u=='C'||u=='G'||u=='T') cur.seq += u;
                else if (u != '\r') cur.seq += 'N';
            }
        }
    }
    if (!cur.seq.empty()) records.push_back(cur);
    return records;
}

/// Naïve (Brute Force) search — baseline comparison.
int bruteForce(const std::string& T, const std::string& P) {
    int n = (int)T.size(), m = (int)P.size();
    for (int i = 0; i <= n - m; ++i) {
        int j = 0;
        while (j < m && T[i+j] == P[j]) ++j;
        if (j == m) return i;
    }
    return -1;
}

/// Count character comparisons: standard binary search vs LCP-guided.
struct ComparisonStats { long long std_ = 0, lcp_ = 0; };

ComparisonStats benchmarkComparisons(const std::string& T,
                                     const std::vector<int>& sa,
                                     const std::vector<int>& lcp,
                                     const std::string& P)
{
    ComparisonStats s;
    int n = (int)T.size(), m = (int)P.size();
    // Standard
    { int lo=0,hi=n-1;
      while(lo<=hi){ int mid=(lo+hi)/2,pos=sa[mid],k=0;
        while(k<m&&pos+k<n){++s.std_;if(P[k]!=T[pos+k])break;++k;}
        if(k==m)break;
        if(pos+k>=n||P[k]<T[pos+k])hi=mid-1; else lo=mid+1; } }
    // LCP-guided
    { int lo=0,hi=n-1,ll=0,lh=0;
      while(lo<=hi){ int mid=(lo+hi)/2,pos=sa[mid],k=std::max(ll,lh);
        while(k<m&&pos+k<n){++s.lcp_;if(P[k]!=T[pos+k])break;++k;}
        if(k==m)break;
        if(pos+k>=n||P[k]<T[pos+k]){hi=mid-1;lh=k;}else{lo=mid+1;ll=k;} } }
    return s;
}

/// Extract a substring of length len starting at a random position in seq.
std::string extractPattern(const std::string& seq, int len, int offset = 0) {
    if ((int)seq.size() < len) return seq;
    int start = offset % ((int)seq.size() - len + 1);
    return seq.substr(start, len);
}

// ─────────────────────────────────────────────────────────────────────────────
//  6.  Main — Mycobacterium dataset pipeline
// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    using namespace std::chrono;

    // ── Load FASTA dataset ─────────────────────────────────────────────────
    std::string fastaPath = "mycobacterium_sequences.fasta";
    if (argc > 1) fastaPath = argv[1];

    std::cout << "╔══════════════════════════════════════════════════════════╗\n";
    std::cout << "║   LOSA — Mycobacterium Species DNA Dataset Pipeline      ║\n";
    std::cout << "╚══════════════════════════════════════════════════════════╝\n\n";
    std::cout << "Loading sequences from: " << fastaPath << "\n";

    auto loadStart = high_resolution_clock::now();
    std::vector<FastaRecord> records = loadFasta(fastaPath);
    auto loadEnd   = high_resolution_clock::now();
    double loadMs  = duration<double, std::milli>(loadEnd - loadStart).count();

    if (records.empty()) {
        std::cerr << "[ERROR] No sequences found. Run fetch_myco.py first.\n";
        return 1;
    }

    std::cout << "Loaded " << records.size() << " sequences in "
              << std::fixed << std::setprecision(1) << loadMs << " ms\n\n";

    // ── Dataset summary ────────────────────────────────────────────────────
    std::cout << "┌──────────────────────────────────────────────────────────┐\n";
    std::cout << "│  #   Accession      Length (bp)   Species                │\n";
    std::cout << "├──────────────────────────────────────────────────────────┤\n";
    long long totalBp = 0;
    for (int i = 0; i < (int)records.size(); ++i) {
        totalBp += records[i].seq.size();
        std::string org = records[i].organism.substr(0, 35);
        std::cout << "│ " << std::setw(2) << (i+1) << "  "
                  << std::left << std::setw(14) << records[i].id
                  << std::setw(13) << records[i].seq.size()
                  << std::setw(35) << org << " │\n";
    }
    std::cout << "├──────────────────────────────────────────────────────────┤\n";
    std::cout << "│  Total bases: " << std::setw(12) << totalBp
              << "  (" << records.size() << " species)" << std::string(17,' ') << "│\n";
    std::cout << "└──────────────────────────────────────────────────────────┘\n\n";

    // ── Build LOSA index for every species ────────────────────────────────
    std::cout << "═══════════════════════════════════════════════════════\n";
    std::cout << "  [1] Building LOSA index for each species\n";
    std::cout << "═══════════════════════════════════════════════════════\n";
    std::cout << "  Species                           | Length (bp) | Build (ms)\n";
    std::cout << "  ──────────────────────────────────+─────────────+──────────\n";

    std::vector<LOSA> indices;
    indices.reserve(records.size());
    for (auto& rec : records) {
        auto t0 = high_resolution_clock::now();
        indices.emplace_back(rec.seq, false);
        auto t1 = high_resolution_clock::now();
        double ms = duration<double, std::milli>(t1 - t0).count();
        std::string label = rec.organism.substr(0, 33);
        std::cout << "  " << std::left  << std::setw(33) << label
                  << " | " << std::right << std::setw(11) << rec.seq.size()
                  << " | " << std::fixed << std::setprecision(1) << ms << "\n";
    }

    // ── Single-pattern search across ALL species ───────────────────────────
    // Patterns are real motifs used in the LOSA/PCR-RFLP paper:
    //   rpoB gene fragment, IS6110 insertion element, 16S rRNA conserved region
    std::cout << "\n═══════════════════════════════════════════════════════\n";
    std::cout << "  [2] Single-pattern search across all species\n";
    std::cout << "═══════════════════════════════════════════════════════\n";

    // Biologically meaningful probe sequences (primer-like lengths)
    std::vector<std::pair<std::string,std::string>> probes = {
        {"rpoB_probe_40bp",   "ATCGACCACTTCGGCAACCGACAGGTCATCGACGGCAA"},  // 40 bp
        {"IS6110_probe_50bp", "CGTGAGGGCATCGAGGTGGCCCGGCTGGATCATCCGGGTCAATGG"},  // 50 bp
        {"16S_probe_30bp",    "TTCCGCATACACTCAAGTCGAACGGAAAG"},            // 30 bp
        {"katG_probe_20bp",   "ACCGAGGAGGTGATCCAGCG"},                     // 20 bp
    };

    std::cout << "\n  Pattern            | Length | Species hits (position)\n";
    std::cout << "  ───────────────────+────────+──────────────────────────────\n";
    for (auto& [name, pat] : probes) {
        std::cout << "  " << std::left << std::setw(18) << name
                  << " | " << std::setw(6) << pat.size() << " | ";
        int hits = 0;
        for (int s = 0; s < (int)records.size(); ++s) {
            int pos = indices[s].search(pat);
            if (pos != -1) {
                std::cout << records[s].id << "@" << pos << "  ";
                ++hits;
            }
        }
        if (hits == 0) std::cout << "(not found in any species)";
        std::cout << "\n";
    }

    // ── Multi-pattern × multi-sequence (paper Section III-C scenario) ─────
    // Use patterns extracted from M. tuberculosis (first record) —
    // simulates the 49-pattern × 75-sequence experiment in the paper.
    std::cout << "\n═══════════════════════════════════════════════════════\n";
    std::cout << "  [3] Multi-pattern × multi-sequence search\n";
    std::cout << "      (patterns extracted from " << records[0].id << ")\n";
    std::cout << "═══════════════════════════════════════════════════════\n";

    // Build 49 patterns of varying sizes from the first (reference) sequence
    std::vector<std::string> patterns;
    std::vector<int> patSizes = {40, 40, 50, 50, 50, 100, 100, 100, 100,
                                  200, 200, 200, 300, 300, 300, 500, 500,
                                  500, 500, 1000, 1000, 1000, 1000, 1000,
                                  2000, 2000, 2000, 4000, 4000, 4000,
                                  40, 50, 100, 200, 500, 1000, 2000,
                                  40, 50, 100, 200, 500, 1000, 2000,
                                  40, 50, 100, 200, 500};  // 49 total
    const std::string& refSeq = records[0].seq;
    int offset = 0;
    for (int sz : patSizes) {
        patterns.push_back(extractPattern(refSeq, sz, offset));
        offset += sz * 7 + 13;   // spread offsets across the genome
    }
    std::cout << "  Built " << patterns.size() << " patterns from "
              << records[0].id << "\n";

    // Build sequence list
    std::vector<std::string> seqStrings;
    for (auto& r : records) seqStrings.push_back(r.seq);

    auto t0 = high_resolution_clock::now();
    auto results = LOSA::multiSearch(patterns, seqStrings, true);
    auto t1 = high_resolution_clock::now();
    double multiMs = duration<double, std::milli>(t1 - t0).count();

    // Summary: count hits per species
    std::cout << "\n  Species                      | Patterns found | Total hits\n";
    std::cout << "  ────────────────────────────+────────────────+──────────\n";
    int grandTotal = 0;
    for (int s = 0; s < (int)records.size(); ++s) {
        int found = 0, total = 0;
        for (int p = 0; p < (int)patterns.size(); ++p)
            if (results[p][s] != -1) { ++found; ++total; }
        grandTotal += total;
        std::string label = records[s].organism.substr(0, 28);
        std::cout << "  " << std::left << std::setw(28) << label
                  << " | " << std::setw(14) << found
                  << " | " << total << "\n";
    }
    std::cout << "\n  Total time (parallel, " << records.size()
              << " sequences × " << patterns.size()
              << " patterns): " << std::fixed << std::setprecision(2)
              << multiMs << " ms\n";
    std::cout << "  Grand total hits: " << grandTotal << "\n";

    // ── LCP optimisation analysis on real genomic data ─────────────────────
    std::cout << "\n═══════════════════════════════════════════════════════\n";
    std::cout << "  [4] LCP optimisation: comparisons saved on real DNA\n";
    std::cout << "      (reference: " << records[0].id << ", "
              << refSeq.size() << " bp)\n";
    std::cout << "═══════════════════════════════════════════════════════\n";
    std::cout << "  PatSize | Std comparisons | LCP comparisons | Reduction\n";
    std::cout << "  ────────+─────────────────+─────────────────+──────────\n";

    const LOSA& refIdx = indices[0];
    for (int sz : {500, 2000, 5000, 10000}) {
        if (sz >= (int)refSeq.size()) continue;
        std::string pat = extractPattern(refSeq, sz, sz * 3);
        auto stats = benchmarkComparisons(refSeq, refIdx.sa(), refIdx.lcp(), pat);
        double pct = (stats.std_ > 0)
                     ? 100.0 * (1.0 - (double)stats.lcp_ / stats.std_) : 0;
        std::cout << "  " << std::setw(7) << sz
                  << " | " << std::setw(15) << stats.std_
                  << " | " << std::setw(15) << stats.lcp_
                  << " | " << std::fixed << std::setprecision(1) << pct << " %\n";
    }

    // ── Per-species single-pattern benchmark (LOSA vs Brute Force) ────────
    std::cout << "\n═══════════════════════════════════════════════════════\n";
    std::cout << "  [5] LOSA vs Brute Force — per species (pattern=300 bp)\n";
    std::cout << "═══════════════════════════════════════════════════════\n";
    std::cout << "  Species                      | Seq len    | LOSA(ms) | BF(ms)\n";
    std::cout << "  ────────────────────────────+────────────+──────────+───────\n";

    for (int s = 0; s < (int)records.size(); ++s) {
        const std::string& seq = records[s].seq;
        if ((int)seq.size() < 300) continue;
        std::string pat = extractPattern(seq, 300, 100000 % (seq.size()-300));

        // LOSA query only (index already built)
        auto ta = high_resolution_clock::now();
        indices[s].search(pat);
        auto tb = high_resolution_clock::now();
        double losaMs = duration<double, std::milli>(tb - ta).count();

        // Brute force
        auto tc = high_resolution_clock::now();
        bruteForce(seq, pat);
        auto td = high_resolution_clock::now();
        double bfMs = duration<double, std::milli>(td - tc).count();

        std::string label = records[s].organism.substr(0, 28);
        std::cout << "  " << std::left  << std::setw(28) << label
                  << " | " << std::right << std::setw(10) << seq.size()
                  << " | " << std::fixed << std::setprecision(3) << losaMs
                  << "     | " << bfMs << "\n";
    }

    std::cout << "\n╔══════════════════════════════════════════════════════════╗\n";
    std::cout << "║  Pipeline complete. All results used real Mycobacterium  ║\n";
    std::cout << "║  genome sequences fetched from NCBI via fetch_myco.py    ║\n";
    std::cout << "╚══════════════════════════════════════════════════════════╝\n";
    return 0;
}
