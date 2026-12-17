#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using u64  = uint64_t;
using i64  = int64_t;
using u32  = uint32_t;
using u16  = uint16_t;
using u128 = unsigned __int128;
using i128 = __int128;

// =============================================================================
// 1. جداول پایه چرخ 210 (زمان کامپایل) و جدول تخت درون کش FlatPhiTable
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

constexpr auto WHEEL_210_RES = build_wheel210_res();
constexpr auto PHI4_TAB      = build_phi4_tab();

inline u64 phi4(u64 x) noexcept {
    if (x == 0) return 0;
    return 48ULL * (x / 210ULL) + PHI4_TAB[x % 210ULL];
}

// جایگزین کاملاً تخت و درون کش برای phi_cache: پوشش دقیق a = 0..6 در 65 KB پیوسته
struct FlatPhiTable {
    static constexpr u32 MAX_A = 6;
    static constexpr std::array<u32, 7> PRIMORIAL = {1, 2, 6, 30, 210, 2310, 30030};
    static constexpr std::array<u32, 7> TOTIENT   = {1, 1, 2, 8,  48,  480,  5760};
    static constexpr std::array<u32, 7> OFFSET    = {0, 0, 0, 6,  36,  246,  2556};
    static constexpr size_t TOTAL_SIZE            = 2556 + 30030; // 32,586 * 2B = ~65 KB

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
// 2. درخت فنویک 16 بیتی درون کش L1 (حداکثر 32 KB برای هر بلوک چرخ 210)
// =============================================================================

struct FenwickTree16 {
    size_t size_ = 0;
    std::vector<u16> bit_;

    // مقداردهی اولیه با تمام خانه‌های 1 در زمان خطی O(n)
    void reset_all_ones(size_t n) {
        size_ = n;
        bit_.resize(n + 1);
        for (size_t i = 1; i <= n; ++i) {
            bit_[i] = static_cast<u16>(i & (~i + 1U));
        }
    }

    // کاهش مقدار اندیس 0-مبنایی idx به اندازه 1
    inline void dec(size_t idx) noexcept {
        for (size_t i = idx + 1; i <= size_; i += (i & (~i + 1U))) {
            --bit_[i];
        }
    }

    // مجموع پیشوندی count خانه اول (0 <= count <= size_)
    inline u32 sum(size_t count) const noexcept {
        u32 s = 0;
        for (size_t i = count; i > 0; i &= (i - 1)) {
            s += bit_[i];
        }
        return s;
    }
};

// =============================================================================
// 3. عملگرهای تمام‌صحیح (صفر ممیز شناور؛ نقطه ثابت دقیق با i128)
// =============================================================================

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

// لگاریتم طبیعی تمام‌صحیح 10^9 * ln(x) با دقت 9 رقم اعشار بدون float
inline i128 ln_fixed(u64 x) noexcept {
    if (x <= 1) return 0;
    u32 k = bit_length(x) - 1U;
    u128 r_s = (static_cast<u128>(x) * static_cast<u128>(FP_SCALE)) >> k;
    if (r_s > 1414213562ULL) { // انتقال به بازه [1/sqrt(2), sqrt(2)]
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

// تقریب تمام‌صحیح انتگرال لگاریتمی Li(x) با بسط مجانبی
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

// برآورد تیز وارون Li^-1(n) با 3 گام نیوتن تمام‌صحیح محصور در [L, U]
u64 li_inv_estimate(u64 n, u64 L, u64 U) noexcept {
    const i128 lnn   = ln_fixed(n);
    const i128 lnlnn = ln_fixed(static_cast<u64>(lnn)) - 20723265837LL; // ln(10^9) * 10^9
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
// 4. غربال بخش‌بندی‌شده چرخ 210 (wheel210_sieve_segment و توابع کمکی)
// =============================================================================

void wheel210_fill_segment(
    u64 start_val,
    u64 high,
    u64 k_start,
    const std::vector<u64>& base_primes,
    std::vector<uint8_t>& is_prime
) {
    const size_t size = is_prime.size();
    std::fill(is_prime.begin(), is_prime.end(), 1);
    const u64 limit_p = isqrt(high);

    for (u64 p : base_primes) {
        if (p < 11ULL) continue;
        if (p > limit_p) break;

        u64 q_min = static_cast<u64>((static_cast<u128>(start_val) + p - 1ULL) / p);
        if (q_min < p) q_min = p;
        const u64 q_max = high / p;
        if (q_min > q_max) continue;

        const u64 j_lo  = phi4(q_min - 1ULL);
        const u64 j_end = phi4(q_max);
        if (j_lo >= j_end) continue;

        if (j_end - j_lo < 48ULL) {
            for (u64 j = j_lo; j < j_end; ++j) {
                const u64 q = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                const size_t idx = static_cast<size_t>(phi4(p * q) - 1ULL - k_start);
                is_prime[idx] = 0;
            }
        } else {
            const size_t step = static_cast<size_t>(48ULL * p);
            for (u64 j = j_lo; j < j_lo + 48ULL; ++j) {
                const u64 q = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                const size_t off = static_cast<size_t>(phi4(p * q) - 1ULL - k_start);
                for (size_t idx = off; idx < size; idx += step) {
                    is_prime[idx] = 0;
                }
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
    std::vector<uint8_t> is_prime(size);
    wheel210_fill_segment(start_val, high, k_start, base_primes, is_prime);

    u64 q_block  = k_start / 48ULL;
    size_t r_idx = static_cast<size_t>(k_start % 48ULL);
    u64 base_val = q_block * 210ULL;

    for (size_t i = 0; i < size; ++i) {
        if (is_prime[i]) {
            primes.push_back(base_val + WHEEL_210_RES[r_idx]);
        }
        if (++r_idx == 48) {
            r_idx = 0;
            base_val += 210ULL;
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
    const u64 blk_size = std::max<u64>(32768ULL, isqrt(upper));

    u64 cnt = 0;
    u64 low = 2;
    while (low <= upper) {
        const u64 high = (upper - low < blk_size) ? upper : (low + blk_size - 1ULL);
        auto seg = wheel210_sieve_segment(low, high, base_primes);
        for (u64 p : seg) {
            if (++cnt == n) return p;
        }
        if (high == upper) break;
        low = high + 1ULL;
    }
    throw std::logic_error("Upper bound exceeded in wheel210_segmented_nth_prime");
}

// =============================================================================
// 5. شمارشگر کامل LMO با تفکیک برگ‌های معمولی و ویژه + درخت فنویک (pi_lmo)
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

        // انتخاب بهینه پارامتر تعادل y در بازه [icbrt(x), isqrt(x)]
        const u32 bx    = bit_length(x);
        const u64 alpha = std::max<u64>(1ULL, (static_cast<u64>(bx) * bx) / 140ULL);
        const u64 y     = std::clamp<u64>(c3 * alpha, c3, s2);
        const u64 z     = x / y;

        const u64 a     = pi_small[static_cast<size_t>(y)];
        const u64 b_max = pi_small[static_cast<size_t>(s2)];
        const u64 c     = pi_small[static_cast<size_t>(c3)];
        const u64 d     = pi_small[static_cast<size_t>(r4)];

        // 1) غربال خطی برای تابع موبیوس mu[1..y] و کوچک‌ترین عامل اول lpf[1..y]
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

        // 2) برگ‌های معمولی (Ordinary Leaves): S0 = sum_{n=1..y} mu(n) * floor(x / n)
        i128 S0 = 0;
        for (u64 n = 1; n <= y; ++n) {
            if (mu[static_cast<size_t>(n)] != 0) {
                S0 += static_cast<i128>(mu[static_cast<size_t>(n)]) * static_cast<i128>(x / n);
            }
        }

        // 3) برگ‌های ویژه بدیهی (S1: c < b <= a) با فرمول بسته O(1)
        const i128 S1 = (static_cast<i128>(a - c) * static_cast<i128>(a - c - 1ULL)) / 2;

        // 4) برگ‌های ویژه آسان (S2_easy: d < b <= c) با جدول مستقیم pi_small
        i128 S2_easy = 0;
        for (u64 b = d + 1ULL; b <= c; ++b) {
            const u64 pb = base_primes[static_cast<size_t>(b - 1)];
            const u64 xp = x / pb;
            const u64 w  = xp / pb; // همواره w <= isqrt(x) <= pi_limit
            const u64 l  = std::min<u64>(a, static_cast<u64>(pi_small[static_cast<size_t>(w)]));
            for (u64 j = b + 1ULL; j <= l; ++j) {
                const u64 u = xp / base_primes[static_cast<size_t>(j - 1)];
                S2_easy += static_cast<i128>(2ULL + pi_small[static_cast<size_t>(u)] - b);
            }
            S2_easy += static_cast<i128>(a - l);
        }

        // 5) برگ‌های ویژه کوچک (S2_tiny: 1 <= b <= min(d, 7)) با آرایه تخت FlatPhiTable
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

        // 6) برگ‌های ویژه سخت (S2_hard: 8 <= b <= d) با غربال بلوکی چرخ 210 + درخت فنویک L1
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
                std::vector<i64> ptr(static_cast<size_t>(d) + 1, static_cast<i64>(sf_list.size()) - 1);
                std::vector<u64> phi_prev(static_cast<size_t>(d) + 1, 0);

                // هر بلوک: 340 چرخ 210 = 71,400 عدد = 16,320 خانه در چرخ (~32 KB درخت فنویک در کش L1)
                constexpr u64 SEG_LEN = 210ULL * 340ULL;
                std::vector<uint8_t> sieve;
                FenwickTree16 bit;

                for (u64 low = 1ULL; low <= z; low += SEG_LEN) {
                    const u64 high       = (z - low < SEG_LEN) ? z : (low + SEG_LEN - 1ULL);
                    const u64 k_start    = phi4(low - 1ULL);
                    const u64 k_end_excl = phi4(high);
                    const size_t seg_w   = static_cast<size_t>(k_end_excl - k_start);

                    sieve.assign(seg_w, 1);
                    bit.reset_all_ones(seg_w);
                    u32 alive = static_cast<u32>(seg_w);

                    auto cross_out = [&](u64 p) {
                        const u64 q_min = (low + p - 1ULL) / p;
                        const u64 q_max = high / p;
                        if (q_min > q_max) return;
                        const u64 j_lo  = phi4(q_min - 1ULL);
                        const u64 j_end = phi4(q_max);
                        if (j_lo >= j_end) return;

                        if (j_end - j_lo < 48ULL) {
                            for (u64 j = j_lo; j < j_end; ++j) {
                                const u64 q = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                                const size_t idx = static_cast<size_t>(phi4(p * q) - 1ULL - k_start);
                                if (sieve[idx]) {
                                    sieve[idx] = 0;
                                    bit.dec(idx);
                                    --alive;
                                }
                            }
                        } else {
                            const size_t step = static_cast<size_t>(48ULL * p);
                            for (u64 j = j_lo; j < j_lo + 48ULL; ++j) {
                                const u64 q = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                                const size_t off = static_cast<size_t>(phi4(p * q) - 1ULL - k_start);
                                for (size_t idx = off; idx < seg_w; idx += step) {
                                    if (sieve[idx]) {
                                        sieve[idx] = 0;
                                        bit.dec(idx);
                                        --alive;
                                    }
                                }
                            }
                        }
                    };

                    // حذف p_5=11, p_6=13, p_7=17 پیش از شروع پاسخ به b = 8 (p_8 = 19)
                    cross_out(11ULL);
                    cross_out(13ULL);
                    cross_out(17ULL);

                    for (u64 b = 8ULL; b <= d; ++b) {
                        const u64 pb    = base_primes[static_cast<size_t>(b - 1)];
                        const u64 xp    = x / pb;
                        const u64 n_min = std::max<u64>(y / pb + 1ULL, xp / (high + 1ULL) + 1ULL);

                        i64& p_idx = ptr[static_cast<size_t>(b)];
                        while (p_idx >= 0 && sf_list[static_cast<size_t>(p_idx)].n >= n_min) {
                            const auto& e = sf_list[static_cast<size_t>(p_idx)];
                            if (e.lpf > pb) {
                                const u64 u        = xp / e.n;
                                const size_t pos   = static_cast<size_t>(phi4(u) - k_start);
                                const u64 phi_val  = phi_prev[static_cast<size_t>(b)] + bit.sum(pos);
                                S2_hard -= static_cast<i128>(e.mu) * static_cast<i128>(phi_val);
                            }
                            --p_idx;
                        }

                        phi_prev[static_cast<size_t>(b)] += alive;
                        if (b < d) {
                            cross_out(pb);
                        }
                    }
                }
            }
        }

        // 7) محاسبه P2(x, a) در یک گذر خطی با غربال بلوکی چرخ 210 تا سقف z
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
                const u64 w_max  = x / base_primes[static_cast<size_t>(a)];
                u64 pi_cnt       = pi_small[static_cast<size_t>(pi_limit)];
                constexpr u64 P2_SEG = 210ULL * 2048ULL; // ~98 KB در چرخ 210 (داخل کش L2)
                std::vector<uint8_t> seg_buf;

                for (u64 low = pi_limit + 1ULL; low <= w_max && i > a; low += P2_SEG) {
                    const u64 high       = (w_max - low < P2_SEG) ? w_max : (low + P2_SEG - 1ULL);
                    const u64 k_start    = phi4(low - 1ULL);
                    const u64 k_end_excl = phi4(high);
                    const size_t size    = static_cast<size_t>(k_end_excl - k_start);

                    if (size > 0) {
                        seg_buf.resize(size);
                        wheel210_fill_segment(low, high, k_start, base_primes, seg_buf);
                    }

                    size_t scanned = 0;
                    while (i > a) {
                        const u64 w = x / base_primes[static_cast<size_t>(i - 1)];
                        if (w > high) break;
                        const size_t target = static_cast<size_t>(phi4(w) - k_start);
                        while (scanned < target) {
                            pi_cnt += seg_buf[scanned++];
                        }
                        P2 += static_cast<i128>(pi_cnt);
                        --i;
                    }
                    while (scanned < size) {
                        pi_cnt += seg_buf[scanned++];
                    }
                }
            }
        }

        const i128 phi_xa = S0 + S1 + S2_tiny + S2_hard + S2_easy;
        return static_cast<u64>(phi_xa + static_cast<i128>(a) - 1 - P2);
    }
};

// تابع مستقل برای فراخوانی مستقیم شمارنده pi(x)
u64 pi_lehmer_lmo(u64 x) {
    if (x < 2) return 0;
    LMOContext ctx(x);
    return ctx.pi_lmo(x);
}

// =============================================================================
// 6. فرمول ترکیبی فوق‌سریع و بدون خطا: H_Fast(n) (نسخه LMO کامل)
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

    // 2) برآورد فوق‌تیز تمام‌صحیح Li^-1(n) (معمولاً تنها 1 بار اجرای LMO کافی است)
    u64 x0 = li_inv_estimate(n, L, U);

    // 3) پیش‌محاسبه اعداد اول پایه و جدول pi_small تا isqrt(U)
    LMOContext ctx(U);

    // 4) یک‌بار شمارش دقیق LMO + حلقه ایمن‌سازی بی‌قیدوشرط (مستقل از RH)
    u64 c0 = ctx.pi_lmo(x0);
    const u64 delta_cap = std::max<u64>(262144ULL, 4ULL * isqrt(U));

    int secant_tries = 0;
    while (true) {
        const u64 abs_diff = (n > c0) ? (n - c0) : (c0 - n);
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

    // 5) غربال بلوکی محلی چرخ 210 با خروج فوری
    const u64 block_size = std::max<u64>(65536ULL, isqrt(U));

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
// 7. آزمون راستی‌آزمایی و زمان‌سنجی تا n = 10^10
// =============================================================================

int main() {
    // گرم کردن جدول تخت یک‌بار پیش از زمان‌سنجی
    (void)get_flat_phi();

    const std::vector<std::pair<u64, u64>> test_cases = {
        {1ULL,           2ULL},
        {5ULL,           11ULL},
        {10ULL,          29ULL},
        {25ULL,          97ULL},
        {100ULL,         541ULL},
        {1000ULL,        7919ULL},
        {10000ULL,       104729ULL},
        {10001ULL,       104743ULL},
        {100000ULL,      1299709ULL},
        {1000000ULL,     15485863ULL},
        {10000000ULL,    179424673ULL},
        {100000000ULL,   2038074743ULL},
        {1000000000ULL,  22801763489ULL},   // p_{10^9}
        {10000000000ULL, 252097800623ULL},  // p_{10^10}
    };

    for (const auto& [n_val, expected] : test_cases) {
        const auto t0 = std::chrono::steady_clock::now();
        const u64 result = H_Fast(n_val);
        const auto t1 = std::chrono::steady_clock::now();
        const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (result != expected) {
            std::cerr << "Error at n=" << n_val
                      << ": got " << result << ", expected " << expected << "\n";
            return 1;
        }
        std::cout << "H_Fast(" << std::setw(11) << n_val << ") = "
                  << std::setw(13) << result << "   ["
                  << std::fixed << std::setprecision(3) << std::setw(8) << dt_ms << " ms]  OK\n";
    }
    return 0;
}