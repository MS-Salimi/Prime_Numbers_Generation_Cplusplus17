#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <cctype>
#include <string>
#include <sstream>
#include <string_view>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

using u64 = uint64_t;
using i64 = int64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8  = uint8_t;
__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

// =============================================================================
// 1. دستورالعمل‌های بیتی سخت‌افزاری (POPCNT / CTZ / Bit-Length) و شمارش بازه بیتی
// =============================================================================

inline u32 popcount64(u64 x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<u32>(__builtin_popcountll(x));
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<u32>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

inline u32 ctz64(u64 x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<u32>(__builtin_ctzll(x));
#else
    u32 n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

inline u32 bit_length(u64 x) noexcept {
    if (x == 0) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return 64U - static_cast<u32>(__builtin_clzll(x));
#else
    u32 bits = 0;
    while (x > 0) {
        x >>= 1;
        ++bits;
    }
    return bits;
#endif
}

// شمارش دقیق بیت‌های فعال در بازه نیم‌باز [from, to) با popcount سخت‌افزاری
inline u64 count_bits_range(const std::vector<u64>& bits, size_t from, size_t to) noexcept {
    if (from >= to) return 0;
    const size_t w_from = from >> 6;
    const size_t b_from = from & 63U;
    const size_t w_to   = to >> 6;
    const size_t b_to   = to & 63U;

    if (w_from == w_to) {
        const u64 mask = ((1ULL << (b_to - b_from)) - 1ULL) << b_from;
        return popcount64(bits[w_from] & mask);
    }

    u64 total = popcount64(bits[w_from] & (~0ULL << b_from));
    for (size_t w = w_from + 1; w < w_to; ++w) {
        total += popcount64(bits[w]);
    }
    if (b_to != 0) {
        total += popcount64(bits[w_to] & ((1ULL << b_to) - 1ULL));
    }
    return total;
}

// =============================================================================
// 2. جداول زمان‌کامپایل چرخ 210، Wheel Step Table و جدول تخت FlatPhiTable
// =============================================================================

constexpr std::array<u32, 48> build_wheel210_res() {
    std::array<u32, 48> res{};
    size_t idx = 0;
    for (u32 r = 0; r < 210; ++r) {
        if ((r % 2) && (r % 3) && (r % 5) && (r % 7)) {
            res[idx++] = r;
        }
    }
    return res;
}

constexpr auto WHEEL_210_RES = build_wheel210_res();

constexpr std::array<u32, 112> build_wheel210_offset() {
    std::array<u32, 112> off{};
    for (size_t r = 0; r < 112; ++r) {
        off[r] = static_cast<u32>((r / 48) * 210) + WHEEL_210_RES[r % 48];
    }
    return off;
}

constexpr std::array<u32, 210> build_phi4_tab() {
    std::array<u32, 210> tab{};
    u32 cnt = 0;
    for (u32 r = 1; r < 210; ++r) {
        if ((r % 2) && (r % 3) && (r % 5) && (r % 7)) {
            ++cnt;
        }
        tab[r] = cnt;
    }
    return tab;
}

constexpr auto WHEEL_210_OFFSET = build_wheel210_offset();
constexpr auto PHI4_TAB         = build_phi4_tab();

// شکاف میان باقیمانده‌های متوالی چرخ 210 (48 بایت)
constexpr std::array<u8, 48> build_wheel210_gap() {
    std::array<u8, 48> gap{};
    for (size_t t = 0; t < 47; ++t) {
        gap[t] = static_cast<u8>(WHEEL_210_RES[t + 1] - WHEEL_210_RES[t]);
    }
    gap[47] = static_cast<u8>(210U + WHEEL_210_RES[0] - WHEEL_210_RES[47]);
    return gap;
}

// شاخص پایه phi4(r_a * r_t) - 1 (4.5 KB)
constexpr std::array<std::array<u16, 48>, 48> build_wheel210_base_idx() {
    std::array<std::array<u16, 48>, 48> base{};
    for (size_t a = 0; a < 48; ++a) {
        const u32 ra = WHEEL_210_RES[a];
        for (size_t t = 0; t < 48; ++t) {
            const u32 prod = ra * WHEEL_210_RES[t];
            base[a][t] = static_cast<u16>(48U * (prod / 210U) + PHI4_TAB[prod % 210U] - 1U);
        }
    }
    return base;
}

constexpr auto WHEEL_210_GAP  = build_wheel210_gap();
constexpr auto WHEEL_BASE_IDX = build_wheel210_base_idx();

// بخش ثابت گام حرکت در فضای شاخص چرخ 210 (4.5 KB)
constexpr std::array<std::array<u16, 48>, 48> build_wheel210_step_add() {
    std::array<std::array<u16, 48>, 48> step{};
    for (size_t a = 0; a < 48; ++a) {
        for (size_t t = 0; t < 47; ++t) {
            step[a][t] = static_cast<u16>(WHEEL_BASE_IDX[a][t + 1] - WHEEL_BASE_IDX[a][t]);
        }
        step[a][47] = static_cast<u16>(48U * WHEEL_210_RES[a] + a - WHEEL_BASE_IDX[a][47]);
    }
    return step;
}

constexpr auto WHEEL_STEP_ADD = build_wheel210_step_add();

// وضعیت پیوسته هر عدد اول میان بلوک‌های متوالی چرخ 210
struct WheelPrimeState {
    u64 q48;      // 48 * (p / 210)
    u64 next_off; // افست مضرب بعدی نسبت به k_start بلوک جاری
    u8  a;        // اندیس باقیمانده p در چرخ 210 (0..47)
    u8  t;        // اندیس باقیمانده q بعدی در چرخ 210 (0..47)
};

inline u64 phi4(u64 x) noexcept {
    if (x == 0) return 0;
    return 48ULL * (x / 210ULL) + PHI4_TAB[x % 210ULL];
}

// جدول تخت درون کش برای a = 0..6 (پریموریال تا 30,030 در ~65 KB پیوسته)
struct FlatPhiTable {
    static constexpr u32 MAX_A = 6;
    static constexpr std::array<u32, 7> PRIMORIAL = {1, 2, 6, 30, 210, 2310, 30030};
    static constexpr std::array<u32, 7> TOTIENT   = {1, 1, 2, 8,  48,  480,  5760};
    static constexpr std::array<u32, 7> OFFSET    = {0, 0, 0, 6,  36,  246,  2556};
    static constexpr size_t TOTAL_SIZE            = 2556 + 30030;

    std::array<u16, TOTAL_SIZE> data{};

    FlatPhiTable() {
        constexpr std::array<u32, 6> primes = {2, 3, 5, 7, 11, 13};
        for (u32 a = 2; a <= MAX_A; ++a) {
            const u32 M   = PRIMORIAL[a];
            const u32 off = OFFSET[a];
            u16 cnt = 0;
            data[off] = 0;
            for (u32 r = 1; r < M; ++r) {
                bool coprime = true;
                for (u32 j = 0; j < a; ++j) {
                    if (r % primes[j] == 0) {
                        coprime = false;
                        break;
                    }
                }
                if (coprime) ++cnt;
                data[off + r] = cnt;
            }
        }
    }

    inline u64 phi(u64 x, u32 a) const noexcept {
        if (x == 0) return 0;
        if (a == 0) return x;
        if (a == 1) return (x + 1ULL) >> 1;
        const u64 M = PRIMORIAL[a];
        return static_cast<u64>(TOTIENT[a]) * (x / M) + data[OFFSET[a] + (x % M)];
    }
};

inline const FlatPhiTable& get_flat_phi() {
    static const FlatPhiTable table;
    return table;
}

// =============================================================================
// 3. غربال بیتی + درخت فنویک کلمه‌ای 16 بیتی درون کش L1 (مجموع ~7.5 KB)
// =============================================================================

struct BitFenwickSieve {
    size_t num_bits_  = 0;
    size_t num_words_ = 0;
    u32 alive_        = 0;
    std::vector<u64> bits_;
    std::vector<u16> fenwick_;

    void reset_all_ones(size_t num_bits) {
        num_bits_  = num_bits;
        num_words_ = (num_bits + 63U) >> 6;
        alive_     = static_cast<u32>(num_bits);

        bits_.assign(num_words_, ~0ULL);
        const size_t rem = num_bits & 63U;
        if (rem != 0 && num_words_ > 0) {
            bits_[num_words_ - 1] = (1ULL << rem) - 1ULL;
        }

        fenwick_.assign(num_words_ + 1, 0);
        for (size_t i = 1; i <= num_words_; ++i) {
            const u16 w_cnt = (i < num_words_ || rem == 0)
                              ? static_cast<u16>(64U)
                              : static_cast<u16>(rem);
            fenwick_[i] = static_cast<u16>(fenwick_[i] + w_cnt);
            const size_t parent = i + (i & (~i + 1U));
            if (parent <= num_words_) {
                fenwick_[parent] = static_cast<u16>(fenwick_[parent] + fenwick_[i]);
            }
        }
    }

    inline void clear_bit(size_t idx) noexcept {
        const size_t w = idx >> 6;
        const u64 mask = 1ULL << (idx & 63U);
        if (bits_[w] & mask) {
            bits_[w] &= ~mask;
            --alive_;
            for (size_t i = w + 1; i <= num_words_; i += (i & (~i + 1U))) {
                --fenwick_[i];
            }
        }
    }

    inline u32 prefix_sum(size_t pos) const noexcept {
        const size_t w = pos >> 6;
        const size_t b = pos & 63U;
        u32 s = 0;
        for (size_t i = w; i > 0; i &= (i - 1)) {
            s += fenwick_[i];
        }
        if (b != 0) {
            s += popcount64(bits_[w] & ((1ULL << b) - 1ULL));
        }
        return s;
    }

    inline u32 alive() const noexcept { return alive_; }
};

// =============================================================================
// 4. عملگرهای تمام‌صحیح (صفر ممیز شناور؛ نقطه ثابت دقیق با i128)
// =============================================================================

inline u64 isqrt(u64 x) noexcept {
    if (x < 2) return x;
    u64 r = 1ULL << ((bit_length(x) + 1U) >> 1);
    while (true) {
        u64 nr = (r + x / r) >> 1;
        if (nr >= r) return r;
        r = nr;
    }
}

inline u64 icbrt(u64 x) noexcept {
    if (x < 2) return x;
    u64 r = 1ULL << ((bit_length(x) + 2U) / 3U);
    while (true) {
        u64 nr = (2ULL * r + x / (r * r)) / 3ULL;
        if (nr >= r) return r;
        r = nr;
    }
}

inline u64 iroot4(u64 x) noexcept {
    return isqrt(isqrt(x));
}

constexpr i128 FP_SCALE = 1000000000LL; // مقیاس نقطه ثابت 10^9

inline i128 ln_fixed(u64 x) noexcept {
    if (x <= 1) return 0;
    u32 k = bit_length(x) - 1U;
    u128 r_s = (static_cast<u128>(x) * static_cast<u128>(FP_SCALE)) >> k;
    if (r_s > 1414213562ULL) {
        r_s >>= 1;
        ++k;
    }
    const i128 rs = static_cast<i128>(r_s);
    const i128 t  = ((rs - FP_SCALE) * FP_SCALE) / (rs + FP_SCALE);
    const i128 t2 = (t * t) / FP_SCALE;
    i128 term = t;
    i128 sum  = term;
    for (int denom : {3, 5, 7, 9, 11}) {
        term = (term * t2) / FP_SCALE;
        sum += term / denom;
    }
    return static_cast<i128>(693147181LL) * k + 2 * sum;
}

inline i128 li_approx_int(u64 x) noexcept {
    const i128 lx = ln_fixed(x);
    if (lx <= FP_SCALE) return static_cast<i128>(x);
    int max_k = static_cast<int>(lx / FP_SCALE) - 2;
    if (max_k > 12) max_k = 12;
    if (max_k < 1)  max_k = 1;
    i128 term   = FP_SCALE;
    i128 series = FP_SCALE;
    for (int k = 1; k <= max_k; ++k) {
        term = (term * k * FP_SCALE) / lx;
        series += term;
    }
    return (static_cast<i128>(x) * series) / lx;
}

u64 li_inv_estimate(u64 n, u64 L, u64 U) noexcept {
    const i128 lnn   = ln_fixed(n);
    const i128 lnlnn = ln_fixed(static_cast<u64>(lnn)) - 20723265837LL;
    i128 x_init = (static_cast<i128>(n) * (lnn + lnlnn - FP_SCALE)) / FP_SCALE;

    u64 x0;
    if (x_init < static_cast<i128>(L))      x0 = L;
    else if (x_init > static_cast<i128>(U)) x0 = U;
    else                                    x0 = static_cast<u64>(x_init);

    for (int iter = 0; iter < 3; ++iter) {
        const i128 diff = static_cast<i128>(n) - li_approx_int(x0);
        const i128 lx   = ln_fixed(x0);
        const i128 nxt  = static_cast<i128>(x0) + (diff * lx) / FP_SCALE;
        u64 clamped;
        if (nxt < static_cast<i128>(L))      clamped = L;
        else if (nxt > static_cast<i128>(U)) clamped = U;
        else                                 clamped = static_cast<u64>(nxt);
        if (clamped == x0) break;
        x0 = clamped;
    }
    return x0;
}

// =============================================================================
// 5. غربال بیتی فشرده چرخ 210 با ادغام کامل Wheel Step Table
// =============================================================================

void wheel210_fill_segment(
    u64 start_val,
    u64 high,
    u64 k_start,
    size_t size,
    const std::vector<u64>& base_primes,
    std::vector<u64>& bits
) {
    if (size == 0) {
        bits.clear();
        return;
    }

    const size_t num_words = (size + 63U) >> 6;
    bits.assign(num_words, ~0ULL);
    const size_t rem = size & 63U;
    if (rem != 0) {
        bits[num_words - 1] = (1ULL << rem) - 1ULL;
    }

    const u64 limit_p = isqrt(high);

    for (u64 p : base_primes) {
        if (p < 11ULL) continue;
        if (p > limit_p) break;

        u64 q_min = static_cast<u64>((static_cast<u128>(start_val) + p - 1ULL) / p);
        if (q_min < p) q_min = p;
        if (static_cast<u128>(q_min) * p > high) continue;

        const u64 j_lo = phi4(q_min - 1ULL);
        const u64 Q_q  = j_lo / 48ULL;
        size_t t       = static_cast<size_t>(j_lo % 48ULL);

        const u64 Q_p  = p / 210ULL;
        const u8  a    = static_cast<u8>(PHI4_TAB[p % 210ULL] - 1U);

        // افست نخستین مضرب بدون فراخوانی phi4(p * q) و کاملاً ایمن با u128
        u64 idx = static_cast<u64>(
            static_cast<u128>(48ULL) * (static_cast<u128>(p) * Q_q + static_cast<u128>(Q_p) * WHEEL_210_RES[t])
            + WHEEL_BASE_IDX[a][t] - k_start
        );

        const u16* step_add = WHEEL_STEP_ADD[a].data();
        if (Q_p == 0ULL) {
            while (idx < size) {
                bits[idx >> 6] &= ~(1ULL << (idx & 63U));
                idx += step_add[t];
                if (++t == 48U) t = 0U;
            }
        } else {
            const u64 q48 = 48ULL * Q_p;
            while (idx < size) {
                bits[idx >> 6] &= ~(1ULL << (idx & 63U));
                idx += q48 * WHEEL_210_GAP[t] + step_add[t];
                if (++t == 48U) t = 0U;
            }
        }
    }
}

std::vector<u64> wheel210_sieve_segment(
    u64 low,
    u64 high,
    const std::vector<u64>& base_primes
) {
    std::vector<u64> primes;
    if (high < 2 || low > high) return primes;

    for (u64 sp : {2ULL, 3ULL, 5ULL, 7ULL}) {
        if (low <= sp && sp <= high) primes.push_back(sp);
    }

    const u64 start_val = (low < 11ULL) ? 11ULL : low;
    if (start_val > high) return primes;

    const u64 k_start    = phi4(start_val - 1ULL);
    const u64 k_end_excl = phi4(high);
    if (k_start >= k_end_excl) return primes;

    const size_t size = static_cast<size_t>(k_end_excl - k_start);
    std::vector<u64> seg_bits;
    wheel210_fill_segment(start_val, high, k_start, size, base_primes, seg_bits);

    u64 q_word    = k_start / 48ULL;
    size_t r_word = static_cast<size_t>(k_start % 48ULL);
    u64 base_word = q_word * 210ULL;

    for (u64 word : seg_bits) {
        while (word != 0) {
            const u32 bit_pos = ctz64(word);
            primes.push_back(base_word + WHEEL_210_OFFSET[r_word + bit_pos]);
            word &= (word - 1ULL);
        }
        r_word += 16U;
        base_word += 210ULL;
        if (r_word >= 48U) {
            r_word -= 48U;
            base_word += 210ULL;
        }
    }
    return primes;
}

std::vector<u64> wheel210_sieve_up_to(u64 limit) {
    if (limit < 2) return {};
    if (limit <= 10) {
        std::vector<u64> res;
        for (u64 p : {2ULL, 3ULL, 5ULL, 7ULL}) {
            if (p <= limit) res.push_back(p);
        }
        return res;
    }
    auto small_primes = wheel210_sieve_up_to(isqrt(limit));
    return wheel210_sieve_segment(2, limit, small_primes);
}

std::vector<u32> build_pi_table(u64 limit, const std::vector<u64>& base_primes) {
    std::vector<u32> pi_small(static_cast<size_t>(limit) + 1, 0);
    for (u64 p : base_primes) {
        if (p > limit) break;
        pi_small[static_cast<size_t>(p)] = 1;
    }
    u32 acc = 0;
    for (size_t i = 0; i < pi_small.size(); ++i) {
        acc += pi_small[i];
        pi_small[i] = acc;
    }
    return pi_small;
}

u64 wheel210_segmented_nth_prime(u64 n) {
    constexpr std::array<u64, 5> small = {2, 3, 5, 7, 11};
    if (n <= 5) return small[static_cast<size_t>(n - 1)];

    const u32 bn   = bit_length(n) - 1U;
    const u32 bbn1 = bit_length(static_cast<u64>(bn) + 1ULL) - 1U;
    const u64 upper = static_cast<u64>(
        (static_cast<u128>(694ULL) * n * (bn + bbn1 + 2U)) / 1000ULL
    );

    auto base_primes   = wheel210_sieve_up_to(isqrt(upper));
    const u64 blk_size = std::max<u64>(65536ULL, isqrt(upper));

    u64 cnt = 4ULL;
    u64 low = 11ULL;
    std::vector<u64> seg_bits;

    while (low <= upper) {
        const u64 high       = (upper - low < blk_size) ? upper : (low + blk_size - 1ULL);
        const u64 k_start    = phi4(low - 1ULL);
        const u64 k_end_excl = phi4(high);
        const size_t size    = static_cast<size_t>(k_end_excl - k_start);

        if (size > 0) {
            wheel210_fill_segment(low, high, k_start, size, base_primes, seg_bits);
            const u64 seg_cnt = count_bits_range(seg_bits, 0, size);
            if (cnt + seg_cnt >= n) {
                u64 rem_target = n - cnt;
                u64 q_word     = k_start / 48ULL;
                size_t r_word  = static_cast<size_t>(k_start % 48ULL);
                u64 base_word  = q_word * 210ULL;

                for (u64 word : seg_bits) {
                    const u32 pc = popcount64(word);
                    if (rem_target > pc) {
                        rem_target -= pc;
                    } else {
                        while (rem_target > 1ULL) {
                            word &= (word - 1ULL);
                            --rem_target;
                        }
                        return base_word + WHEEL_210_OFFSET[r_word + ctz64(word)];
                    }
                    r_word += 16U;
                    base_word += 210ULL;
                    if (r_word >= 48U) {
                        r_word -= 48U;
                        base_word += 210ULL;
                    }
                }
            }
            cnt += seg_cnt;
        }
        if (high == upper) break;
        low = high + 1ULL;
    }
    throw std::logic_error("Upper bound exceeded in wheel210_segmented_nth_prime");
}

// =============================================================================
// 6. شمارشگر کامل LMO با ادغام Wheel Step Table پیوسته در S2_hard و P2
// =============================================================================

struct LMOContext {
    std::vector<u64> base_primes;
    std::vector<u32> pi_small;
    u64 pi_limit = 0;

    explicit LMOContext(u64 max_x) {
        pi_limit    = std::max<u64>(64ULL, isqrt(max_x));
        base_primes = wheel210_sieve_up_to(pi_limit);
        pi_small    = build_pi_table(pi_limit, base_primes);
    }

    u64 pi_lmo(u64 x) const {
        if (x <= pi_limit) {
            return static_cast<u64>(pi_small[static_cast<size_t>(x)]);
        }

        const auto& flat_phi = get_flat_phi();
        const u64 c3 = icbrt(x);
        const u64 s2 = isqrt(x);
        const u64 r4 = iroot4(x);

        const u32 bx    = bit_length(x);
        const u64 alpha = std::max<u64>(1ULL, (static_cast<u64>(bx) * bx) / 140ULL);
        const u64 y     = std::clamp<u64>(c3 * alpha, c3, s2);
        const u64 z     = x / y;

        const u64 a     = pi_small[static_cast<size_t>(y)];
        const u64 b_max = pi_small[static_cast<size_t>(s2)];
        const u64 c     = pi_small[static_cast<size_t>(c3)];
        const u64 d     = pi_small[static_cast<size_t>(r4)];

        // 1) غربال خطی موبیوس mu[1..y] و کوچک‌ترین عامل اول lpf[1..y]
        std::vector<int8_t> mu(static_cast<size_t>(y) + 1, 0);
        std::vector<u32> lpf(static_cast<size_t>(y) + 1, 0);
        std::vector<u32> lin_primes;
        lin_primes.reserve(static_cast<size_t>(a) + 8);
        mu[1]  = 1;
        lpf[1] = UINT32_MAX;

        for (u32 i = 2; i <= y; ++i) {
            if (lpf[i] == 0) {
                lpf[i] = i;
                mu[i]  = -1;
                lin_primes.push_back(i);
            }
            for (u32 p : lin_primes) {
                const u64 m = static_cast<u64>(i) * p;
                if (m > y) break;
                lpf[static_cast<size_t>(m)] = p;
                if (i % p == 0) {
                    mu[static_cast<size_t>(m)] = 0;
                    break;
                }
                mu[static_cast<size_t>(m)] = static_cast<int8_t>(-mu[i]);
            }
        }

        // 2) برگ‌های معمولی (S0)
        i128 S0 = 0;
        for (u64 n = 1; n <= y; ++n) {
            if (mu[static_cast<size_t>(n)] != 0) {
                S0 += static_cast<i128>(mu[static_cast<size_t>(n)]) * static_cast<i128>(x / n);
            }
        }

        // 3) برگ‌های ویژه بدیهی (S1)
        const i128 S1 = (static_cast<i128>(a - c) * static_cast<i128>(a - c - 1ULL)) / 2;

        // 4) برگ‌های ویژه آسان (S2_easy)
        i128 S2_easy = 0;
        for (u64 b = d + 1ULL; b <= c; ++b) {
            const u64 pb = base_primes[static_cast<size_t>(b - 1)];
            const u64 xp = x / pb;
            const u64 w  = xp / pb;
            const u64 l  = std::min<u64>(a, static_cast<u64>(pi_small[static_cast<size_t>(w)]));
            for (u64 j = b + 1ULL; j <= l; ++j) {
                const u64 u = xp / base_primes[static_cast<size_t>(j - 1)];
                S2_easy += static_cast<i128>(2ULL + pi_small[static_cast<size_t>(u)] - b);
            }
            S2_easy += static_cast<i128>(a - l);
        }

        // 5) برگ‌های ویژه کوچک (S2_tiny: b = 1..min(d, 7)) با FlatPhiTable
        const u64 d_tiny = std::min<u64>(d, 7ULL);
        i128 S2_tiny = 0;
        for (u64 b = 1; b <= d_tiny; ++b) {
            const u64 pb      = base_primes[static_cast<size_t>(b - 1)];
            const u64 xp      = x / pb;
            const u64 n_start = y / pb + 1ULL;
            for (u64 n = n_start; n <= y; ++n) {
                const int8_t mn = mu[static_cast<size_t>(n)];
                if (mn != 0 && lpf[static_cast<size_t>(n)] > pb) {
                    const u64 u = xp / n;
                    S2_tiny -= static_cast<i128>(mn) *
                               static_cast<i128>(flat_phi.phi(u, static_cast<u32>(b - 1)));
                }
            }
        }

        // 6) برگ‌های ویژه سخت (S2_hard: b = 8..d) با Wheel Step Table پیوسته + فنویک L1
        i128 S2_hard = 0;
        if (d >= 8ULL) {
            struct SfEntry {
                u32 n;
                u32 lpf;
                int8_t mu;
            };
            std::vector<SfEntry> sf_list;
            sf_list.reserve(static_cast<size_t>(y / 8) + 16);
            for (u32 n = 2; n <= y; ++n) {
                if (mu[n] != 0 && lpf[n] > 19U) {
                    sf_list.push_back({n, lpf[n], mu[n]});
                }
            }

            if (!sf_list.empty()) {
                // مقداردهی یک‌باره وضعیت اعداد اول پایه p_5=11 تا p_{d-1} در low = 1 (k_start = 0)
                std::vector<WheelPrimeState> p_states(static_cast<size_t>(d));
                for (u64 b = 5ULL; b < d; ++b) {
                    const u64 pb  = base_primes[static_cast<size_t>(b - 1)];
                    const u64 q_p = pb / 210ULL;
                    const u8  a_p = static_cast<u8>(PHI4_TAB[pb % 210ULL] - 1U);
                    p_states[static_cast<size_t>(b)] = {48ULL * q_p, 48ULL * q_p + a_p, a_p, 0U};
                }

                std::vector<i64> ptr(static_cast<size_t>(d) + 1, static_cast<i64>(sf_list.size()) - 1);
                std::vector<u64> phi_prev(static_cast<size_t>(d) + 1, 0);

                constexpr u64 SEG_WHEELS = 1024ULL;
                static_assert(SEG_WHEELS * 48ULL <= UINT16_MAX, "Segment wheel bits must fit in u16");
                constexpr u64 SEG_LEN = 210ULL * SEG_WHEELS;

                BitFenwickSieve bit_sieve;

                for (u64 low = 1ULL; low <= z; low += SEG_LEN) {
                    const u64 high       = (z - low < SEG_LEN) ? z : (low + SEG_LEN - 1ULL);
                    const u64 k_start    = phi4(low - 1ULL);
                    const u64 k_end_excl = phi4(high);
                    const size_t seg_w   = static_cast<size_t>(k_end_excl - k_start);

                    bit_sieve.reset_all_ones(seg_w);

                    auto cross_out = [&](WheelPrimeState& st) {
                        u64 idx = st.next_off;
                        if (idx >= seg_w) {
                            st.next_off = idx - seg_w;
                            return;
                        }
                        size_t t = st.t;
                        const u16* step_add = WHEEL_STEP_ADD[st.a].data();
                        if (st.q48 == 0ULL) {
                            while (idx < seg_w) {
                                bit_sieve.clear_bit(static_cast<size_t>(idx));
                                idx += step_add[t];
                                if (++t == 48U) t = 0U;
                            }
                        } else {
                            const u64 q48 = st.q48;
                            while (idx < seg_w) {
                                bit_sieve.clear_bit(static_cast<size_t>(idx));
                                idx += q48 * WHEEL_210_GAP[t] + step_add[t];
                                if (++t == 48U) t = 0U;
                            }
                        }
                        st.next_off = idx - seg_w;
                        st.t = static_cast<u8>(t);
                    };

                    cross_out(p_states[5]);
                    cross_out(p_states[6]);
                    cross_out(p_states[7]);

                    for (u64 b = 8ULL; b <= d; ++b) {
                        const u64 pb    = base_primes[static_cast<size_t>(b - 1)];
                        const u64 xp    = x / pb;
                        const u64 n_min = std::max<u64>(y / pb + 1ULL, xp / (high + 1ULL) + 1ULL);

                        i64& p_idx = ptr[static_cast<size_t>(b)];
                        while (p_idx >= 0 && sf_list[static_cast<size_t>(p_idx)].n >= n_min) {
                            const auto& e = sf_list[static_cast<size_t>(p_idx)];
                            if (e.lpf > pb) {
                                const u64 u       = xp / e.n;
                                const size_t pos  = static_cast<size_t>(phi4(u) - k_start);
                                const u64 phi_val = phi_prev[static_cast<size_t>(b)] + bit_sieve.prefix_sum(pos);
                                S2_hard -= static_cast<i128>(e.mu) * static_cast<i128>(phi_val);
                            }
                            --p_idx;
                        }

                        phi_prev[static_cast<size_t>(b)] += bit_sieve.alive();
                        if (b < d) {
                            cross_out(p_states[static_cast<size_t>(b)]);
                        }
                    }
                }
            }
        }

        // 7) محاسبه P2(x, a) با Wheel Step Table پیوسته (صفر تقسیم در بلوک‌های 2 به بعد) + POPCNT
        i128 P2 = 0;
        if (b_max > a) {
            P2 -= (static_cast<i128>(b_max - a) * static_cast<i128>(b_max + a - 1ULL)) / 2;

            u64 i = b_max;
            while (i > a) {
                const u64 w = x / base_primes[static_cast<size_t>(i - 1)];
                if (w > pi_limit) break;
                P2 += static_cast<i128>(pi_small[static_cast<size_t>(w)]);
                --i;
            }

            if (i > a) {
                const u64 start_p2  = pi_limit + 1ULL;
                const u64 w_max     = x / base_primes[static_cast<size_t>(a)];
                const u64 k_start_0 = phi4(pi_limit);
                const u64 limit_p2  = isqrt(w_max);

                // مقداردهی یک‌باره وضعیت تمام اعداد اول پایه برای کل پیمایش P2
                std::vector<WheelPrimeState> p2_states;
                p2_states.reserve(static_cast<size_t>(pi_small[static_cast<size_t>(limit_p2)]));
                for (u64 p : base_primes) {
                    if (p < 11ULL) continue;
                    if (p > limit_p2) break;

                    u64 q_min = static_cast<u64>((static_cast<u128>(start_p2) + p - 1ULL) / p);
                    if (q_min < p) q_min = p;
                    if (static_cast<u128>(q_min) * p > w_max) continue;

                    const u64 j_lo = phi4(q_min - 1ULL);
                    const u64 Q_q  = j_lo / 48ULL;
                    const u8  t    = static_cast<u8>(j_lo % 48ULL);
                    const u64 Q_p  = p / 210ULL;
                    const u8  a_p  = static_cast<u8>(PHI4_TAB[p % 210ULL] - 1U);
                    const u64 off  = static_cast<u64>(
                        static_cast<u128>(48ULL) * (static_cast<u128>(p) * Q_q + static_cast<u128>(Q_p) * WHEEL_210_RES[t])
                        + WHEEL_BASE_IDX[a_p][t] - k_start_0
                    );
                    p2_states.push_back({48ULL * Q_p, off, a_p, t});
                }

                u64 pi_cnt = pi_small[static_cast<size_t>(pi_limit)];
                constexpr u64 P2_SEG = 210ULL * 8192ULL; // 1,720,320 عدد = 48 KB بیتی درون کش L2
                std::vector<u64> seg_bits;

                for (u64 low = start_p2; low <= w_max && i > a; low += P2_SEG) {
                    const u64 high       = (w_max - low < P2_SEG) ? w_max : (low + P2_SEG - 1ULL);
                    const u64 k_start    = phi4(low - 1ULL);
                    const u64 k_end_excl = phi4(high);
                    const size_t size    = static_cast<size_t>(k_end_excl - k_start);

                    if (size > 0) {
                        const size_t num_words = (size + 63U) >> 6;
                        seg_bits.assign(num_words, ~0ULL);
                        const size_t rem = size & 63U;
                        if (rem != 0) {
                            seg_bits[num_words - 1] = (1ULL << rem) - 1ULL;
                        }

                        for (auto& st : p2_states) {
                            u64 idx = st.next_off;
                            if (idx >= size) {
                                st.next_off = idx - size;
                                continue;
                            }
                            size_t t = st.t;
                            const u16* step_add = WHEEL_STEP_ADD[st.a].data();
                            if (st.q48 == 0ULL) {
                                while (idx < size) {
                                    seg_bits[idx >> 6] &= ~(1ULL << (idx & 63U));
                                    idx += step_add[t];
                                    if (++t == 48U) t = 0U;
                                }
                            } else {
                                const u64 q48 = st.q48;
                                while (idx < size) {
                                    seg_bits[idx >> 6] &= ~(1ULL << (idx & 63U));
                                    idx += q48 * WHEEL_210_GAP[t] + step_add[t];
                                    if (++t == 48U) t = 0U;
                                }
                            }
                            st.next_off = idx - size;
                            st.t = static_cast<u8>(t);
                        }
                    }

                    size_t scanned = 0;
                    while (i > a) {
                        const u64 w = x / base_primes[static_cast<size_t>(i - 1)];
                        if (w > high) break;
                        const size_t target = static_cast<size_t>(phi4(w) - k_start);
                        pi_cnt += count_bits_range(seg_bits, scanned, target);
                        scanned = target;
                        P2 += static_cast<i128>(pi_cnt);
                        --i;
                    }
                    pi_cnt += count_bits_range(seg_bits, scanned, size);
                }
            }
        }

        const i128 phi_xa = S0 + S1 + S2_tiny + S2_hard + S2_easy;
        return static_cast<u64>(phi_xa + static_cast<i128>(a) - 1 - P2);
    }
};

u64 pi_lehmer_lmo(u64 x) {
    if (x < 2) return 0;
    LMOContext ctx(x);
    return ctx.pi_lmo(x);
}

// =============================================================================
// 7. فرمول ترکیبی فوق‌سریع و بدون خطا: H_Fast(n) (نسخه نهایی یکپارچه)
// =============================================================================

u64 H_Fast(u64 n) {
    if (n < 1) {
        throw std::invalid_argument("Input n must be a positive integer (n >= 1).");
    }

    constexpr std::array<u64, 5> small = {2, 3, 5, 7, 11};
    if (n <= 5) return small[static_cast<size_t>(n - 1)];

    if (n <= 10000ULL) {
        return wheel210_segmented_nth_prime(n);
    }

    // 1) بازه قطعی و بی‌قیدوشرط روسر-شونفلد تمام‌صحیح [L, U]
    const u32 bn   = bit_length(n) - 1U;
    const u32 bbn  = bit_length(bn) - 1U;
    const u32 bbn1 = bit_length(static_cast<u64>(bn) + 1ULL) - 1U;

    const u128 L128 = (static_cast<u128>(693ULL) * n * (bn + bbn - 2U)) / 1000ULL + 1ULL;
    const u128 U128 = (static_cast<u128>(694ULL) * n * (bn + bbn1 + 2U)) / 1000ULL;
    if (U128 > UINT64_MAX) {
        throw std::overflow_error("p_n upper bound exceeds uint64_t range.");
    }
    u64 L = static_cast<u64>(L128);
    u64 U = static_cast<u64>(U128);

    // 2) برآورد تیز تمام‌صحیح Li^-1(n)
    u64 x0 = li_inv_estimate(n, L, U);

    // 3) پیش‌محاسبه اعداد اول پایه و جدول pi_small تا isqrt(U)
    LMOContext ctx(U);

    // 4) یک‌بار شمارش دقیق LMO + حلقه ایمن‌سازی بی‌قیدوشرط
    u64 c0 = ctx.pi_lmo(x0);
    const u64 delta_cap = std::max<u64>(262144ULL, 4ULL * isqrt(U));

    int secant_tries = 0;
    while (true) {
        const u64 abs_diff  = (n > c0) ? (n - c0) : (c0 - n);
        const u128 est_dist = (static_cast<u128>(abs_diff) * static_cast<u128>(ln_fixed(x0))) /
                              static_cast<u128>(FP_SCALE);
        if (est_dist <= delta_cap) break;

        if (c0 < n) L = x0 + 1ULL;
        else        U = x0;
        if (U <= L || U - L <= delta_cap) break;

        if (secant_tries < 2) {
            const i128 diff = static_cast<i128>(n) - static_cast<i128>(c0);
            const i128 step = (diff * ln_fixed(x0)) / FP_SCALE;
            const i128 cand = static_cast<i128>(x0) + step;
            ++secant_tries;
            if (cand > static_cast<i128>(L) && cand < static_cast<i128>(U)) {
                x0 = static_cast<u64>(cand);
            } else {
                x0 = L + ((U - L) >> 1);
            }
        } else {
            x0 = L + ((U - L) >> 1);
        }
        c0 = ctx.pi_lmo(x0);
    }

    // 5) غربال بلوکی محلی بیتی چرخ 210 با خروج فوری
    const u64 block_size = std::max<u64>(131072ULL, isqrt(U));

    if (c0 < n) {
        u64 cnt = c0;
        u64 low = x0 + 1ULL;
        while (low <= U) {
            const u64 high = (U - low < block_size) ? U : (low + block_size - 1ULL);
            auto seg = wheel210_sieve_segment(low, high, ctx.base_primes);
            for (u64 p : seg) {
                if (++cnt == n) return p;
            }
            if (high == U) break;
            low = high + 1ULL;
        }
    } else {
        u64 cnt  = c0;
        u64 high = x0;
        while (true) {
            const u64 low = (high <= L || high - L < block_size) ? L : (high - block_size + 1ULL);
            auto seg = wheel210_sieve_segment(low, high, ctx.base_primes);
            for (auto it = seg.rbegin(); it != seg.rend(); ++it) {
                if (cnt == n) return *it;
                --cnt;
            }
            if (low == L) break;
            high = low - 1ULL;
        }
    }

    throw std::logic_error("Prime not found within guaranteed bracket.");
}


// =============================================================================
// 8. ابزارهای رابط خط فرمان (CLI)، پارس تمام‌صحیح ورودی و گزارش آمار اجرا
// =============================================================================

// بیشینه حافظه مصرف‌شده فرآیند (Peak RSS) بر حسب کیلوبایت؛ در سیستم‌های پشتیبانی‌نشده 0
inline u64 get_peak_rss_kb() noexcept {
#if defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<u64>(ru.ru_maxrss) / 1024ULL; // روی macOS بر حسب بایت است
    }
#elif defined(__unix__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<u64>(ru.ru_maxrss); // روی لینوکس بر حسب کیلوبایت است
    }
#endif
    return 0ULL;
}

std::string format_memory(u64 kb) {
    if (kb == 0ULL) return "N/A";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (kb >= 1024ULL) {
        oss << (static_cast<double>(kb) / 1024.0) << " MB";
    } else {
        oss << kb << " KB";
    }
    return oss.str();
}

std::string format_duration(double ms) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    if (ms >= 1000.0) {
        oss << (ms / 1000.0) << " s";
    } else {
        oss << ms << " ms";
    }
    return oss.str();
}

u64 pow10_checked(u64 exp) {
    if (exp > 19ULL) {
        throw std::overflow_error("Exponent exceeds uint64_t range.");
    }
    u64 res = 1ULL;
    for (u64 i = 0; i < exp; ++i) res *= 10ULL;
    return res;
}

// پارس تمام‌صحیح ورودی: پشتیبانی از 1_000_000، 1,000,000، 10^9، 1e9 و 2.5e8
u64 parse_u64_expr(std::string_view raw) {
    std::string s;
    s.reserve(raw.size());
    for (char ch : raw) {
        if (ch != '_' && ch != ',') s.push_back(ch);
    }
    if (s.empty()) {
        throw std::invalid_argument("Empty numeric argument.");
    }

    auto parse_plain_uint = [](std::string_view part) -> u64 {
        if (part.empty()) throw std::invalid_argument("Invalid number format.");
        u128 val = 0;
        for (char ch : part) {
            if (!std::isdigit(static_cast<unsigned char>(ch))) {
                throw std::invalid_argument("Invalid character in number: " + std::string(part));
            }
            val = val * 10U + static_cast<u32>(ch - '0');
            if (val > UINT64_MAX) {
                throw std::overflow_error("Number exceeds uint64_t range.");
            }
        }
        return static_cast<u64>(val);
    };

    // حالت توانی: base^exp (مانند 10^11)
    const size_t caret = s.find('^');
    if (caret != std::string::npos) {
        const u64 base = parse_plain_uint(std::string_view(s).substr(0, caret));
        const u64 exp  = parse_plain_uint(std::string_view(s).substr(caret + 1));
        u128 res = 1, b = base;
        u64 e = exp;
        while (e > 0) {
            if (e & 1ULL) {
                res *= b;
                if (res > UINT64_MAX) throw std::overflow_error("Power exceeds uint64_t range.");
            }
            e >>= 1;
            if (e > 0) {
                b *= b;
                if (b > UINT64_MAX) throw std::overflow_error("Power exceeds uint64_t range.");
            }
        }
        return static_cast<u64>(res);
    }

    // حالت علمی تمام‌صحیح: 1e9 یا 2.5e8
    const size_t epos = s.find_first_of("eE");
    if (epos != std::string::npos) {
        std::string mant = s.substr(0, epos);
        const u64 exp    = parse_plain_uint(std::string_view(s).substr(epos + 1));
        u64 frac_digits  = 0;
        const size_t dot = mant.find('.');
        if (dot != std::string::npos) {
            frac_digits = mant.size() - dot - 1U;
            mant.erase(dot, 1);
        }
        if (exp < frac_digits) {
            throw std::invalid_argument("Non-integer value in scientific notation: " + s);
        }
        const u64 coeff = parse_plain_uint(mant);
        const u128 prod = static_cast<u128>(coeff) * pow10_checked(exp - frac_digits);
        if (prod > UINT64_MAX) {
            throw std::overflow_error("Value exceeds uint64_t range.");
        }
        return static_cast<u64>(prod);
    }

    return parse_plain_uint(s);
}

// پیمایش پیوسته بازه [n_start, n_end]: یک‌بار H_Fast در ابتدا + غربال بیتی چرخ 210
void run_prime_range(u64 n_start, u64 n_end, bool quiet) {
    if (n_start < 1ULL || n_end < n_start) {
        throw std::invalid_argument("Range must satisfy 1 <= start <= end.");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const u64 p_first = H_Fast(n_start);
    u64 p_last = p_first;

    if (!quiet) {
        std::cout << "p(" << n_start << ") = " << p_first << "\n";
    }

    if (n_end > n_start) {
        u64 upper = 11ULL;
        if (n_end > 5ULL) {
            const u32 bn   = bit_length(n_end) - 1U;
            const u32 bbn1 = bit_length(static_cast<u64>(bn) + 1ULL) - 1U;
            const u128 u128_ub = (static_cast<u128>(694ULL) * n_end * (bn + bbn1 + 2U)) / 1000ULL;
            if (u128_ub > UINT64_MAX) {
                throw std::overflow_error("Range upper bound exceeds uint64_t.");
            }
            upper = static_cast<u64>(u128_ub);
        }

        const auto base_primes = wheel210_sieve_up_to(isqrt(upper));
        const u64 block_size   = std::max<u64>(131072ULL, isqrt(upper));

        u64 cnt = n_start;
        u64 low = p_first + 1ULL;
        while (cnt < n_end && low <= upper) {
            const u64 high = (upper - low < block_size) ? upper : (low + block_size - 1ULL);
            const auto seg = wheel210_sieve_segment(low, high, base_primes);
            for (u64 p : seg) {
                ++cnt;
                p_last = p;
                if (!quiet) {
                    std::cout << "p(" << cnt << ") = " << p << "\n";
                }
                if (cnt == n_end) break;
            }
            if (high == upper) break;
            low = high + 1ULL;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const u64 count = n_end - n_start + 1ULL;
    const double rate = (dt_ms > 0.0) ? (static_cast<double>(count) * 1000.0 / dt_ms) : 0.0;

    std::cout << "------------------------------------------------------------\n"
              << "Range    : [" << n_start << ", " << n_end << "] (" << count << " primes)\n"
              << "First    : p(" << n_start << ") = " << p_first << "\n"
              << "Last     : p(" << n_end   << ") = " << p_last  << "\n"
              << "Time     : " << format_duration(dt_ms)
              << "  (" << std::fixed << std::setprecision(0) << rate << " primes/s)\n"
              << "Peak RSS : " << format_memory(get_peak_rss_kb()) << "\n"
              << "------------------------------------------------------------\n";
}

int run_self_tests() {
    const std::vector<std::pair<u64, u64>> test_cases = {
        {1ULL,            2ULL},
        {5ULL,            11ULL},
        {10ULL,           29ULL},
        {25ULL,           97ULL},
        {100ULL,          541ULL},
        {1000ULL,         7919ULL},
        {10000ULL,        104729ULL},
        {10001ULL,        104743ULL},
        {100000ULL,       1299709ULL},
        {1000000ULL,      15485863ULL},
        {10000000ULL,     179424673ULL},
        {100000000ULL,    2038074743ULL},
        {1000000000ULL,   22801763489ULL},    // p_{10^9}
        {10000000000ULL,  252097800623ULL},   // p_{10^10}
        {100000000000ULL, 2760727302517ULL},  // p_{10^11}
    };

    const auto total_t0 = std::chrono::steady_clock::now();
    for (const auto& [n_val, expected] : test_cases) {
        const auto t0 = std::chrono::steady_clock::now();
        const u64 result = H_Fast(n_val);
        const auto t1 = std::chrono::steady_clock::now();
        const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (result != expected) {
            std::cerr << "FAIL at n=" << n_val
                      << ": got " << result << ", expected " << expected << "\n";
            return 1;
        }
        std::cout << "H_Fast(" << std::setw(12) << n_val << ") = "
                  << std::setw(14) << result << "   ["
                  << std::fixed << std::setprecision(3) << std::setw(8) << dt_ms << " ms]  OK\n";
    }
    const auto total_t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(total_t1 - total_t0).count();

    std::cout << "------------------------------------------------------------\n"
              << "All " << test_cases.size() << " tests passed | Total: "
              << format_duration(total_ms)
              << " | Peak RSS: " << format_memory(get_peak_rss_kb()) << "\n";
    return 0;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage:\n"
        << "  " << prog << "                          Run built-in test suite (up to 10^11)\n"
        << "  " << prog << " --test                   Run built-in test suite\n"
        << "  " << prog << " <n1> [n2 ...]            Compute p_n for one or more indices\n"
        << "  " << prog << " <start>..<end>           Compute all primes from p_start to p_end\n"
        << "  " << prog << " --range <start> <end>    Same as <start>..<end> (also accepts start:end)\n"
        << "  " << prog << " --pi <x>                 Compute exact pi(x) via LMO\n"
        << "  " << prog << " -q, --quiet              Suppress per-prime printing in ranges\n"
        << "  " << prog << " -h, --help               Show this help message\n\n"
        << "Number formats supported: 1000000, 1_000_000, 1e9, 2.5e8, 10^10\n";
}

int main(int argc, char* argv[]) {
    // بهینه‌سازی سرعت خروجی برای چاپ بازه‌های بزرگ
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    (void)get_flat_phi();

    if (argc == 1) {
        return run_self_tests();
    }

    bool quiet = false;
    bool did_work = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);

            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            }
            if (arg == "-q" || arg == "--quiet") {
                quiet = true;
                continue;
            }
            if (arg == "--test") {
                did_work = true;
                if (run_self_tests() != 0) return 1;
                continue;
            }
            if (arg == "--pi") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Option --pi requires an integer argument.");
                }
                did_work = true;
                const u64 x = parse_u64_expr(argv[++i]);
                const auto t0 = std::chrono::steady_clock::now();
                const u64 res = pi_lehmer_lmo(x);
                const auto t1 = std::chrono::steady_clock::now();
                const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::cout << "pi(" << x << ") = " << res
                          << "   [Time: " << format_duration(dt_ms)
                          << " | Peak RSS: " << format_memory(get_peak_rss_kb()) << "]\n";
                continue;
            }
            if (arg == "--range") {
                if (i + 2 >= argc) {
                    throw std::invalid_argument("Option --range requires <start> and <end>.");
                }
                did_work = true;
                const u64 n_start = parse_u64_expr(argv[++i]);
                const u64 n_end   = parse_u64_expr(argv[++i]);
                run_prime_range(n_start, n_end, quiet);
                continue;
            }

            // تشخیص خودکار قالب بازه: start..end یا start:end
            const size_t dots  = arg.find("..");
            const size_t colon = arg.find(':');
            if (dots != std::string_view::npos) {
                did_work = true;
                const u64 n_start = parse_u64_expr(arg.substr(0, dots));
                const u64 n_end   = parse_u64_expr(arg.substr(dots + 2));
                run_prime_range(n_start, n_end, quiet);
                continue;
            }
            if (colon != std::string_view::npos) {
                did_work = true;
                const u64 n_start = parse_u64_expr(arg.substr(0, colon));
                const u64 n_end   = parse_u64_expr(arg.substr(colon + 1));
                run_prime_range(n_start, n_end, quiet);
                continue;
            }

            // محاسبه تک‌مقدار n دلخواه
            did_work = true;
            const u64 n_val = parse_u64_expr(arg);
            const auto t0 = std::chrono::steady_clock::now();
            const u64 p_n = H_Fast(n_val);
            const auto t1 = std::chrono::steady_clock::now();
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::cout << "H_Fast(" << n_val << ") = " << p_n
                      << "   [Time: " << format_duration(dt_ms)
                      << " | Peak RSS: " << format_memory(get_peak_rss_kb()) << "]\n";
        }

        if (!did_work) {
            return run_self_tests();
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\nUse --help for usage.\n";
        return 1;
    }

    return 0;
}