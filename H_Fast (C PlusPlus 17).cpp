#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using u64  = uint64_t;
using i64  = int64_t;
using u32  = uint32_t;
using u128 = unsigned __int128;
using i128 = __int128;

// =============================================================================
// 1. جداول پایه چرخ 30 و چرخ 210 (محاسبه در زمان کامپایل با constexpr)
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

template <size_t M>
constexpr std::array<u32, M> build_phi_tab(bool include_7) {
    std::array<u32, M> tab{};
    u32 cnt = 0;
    for (u32 r = 1; r < M; ++r) {
        bool coprime = (r % 2) && (r % 3) && (r % 5) && (!include_7 || (r % 7));
        if (coprime) ++cnt;
        tab[r] = cnt;
    }
    return tab;
}

constexpr auto WHEEL_210_RES = build_wheel210_res();
constexpr auto PHI3_TAB      = build_phi_tab<30>(false);
constexpr auto PHI4_TAB      = build_phi_tab<210>(true);

inline u64 phi4(u64 x) noexcept {
    if (x == 0) return 0;
    return 48ULL * (x / 210ULL) + PHI4_TAB[x % 210ULL];
}

// =============================================================================
// 2. عملگرهای تمام‌صحیح (صفر ممیز شناور؛ مصون از سرریز در کل بازه 64 بیتی)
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

inline u64 log_scaled(u64 x) noexcept {
    if (x <= 1) return 0;
    u32 bx = bit_length(x) - 1U;
    u64 p2 = 1ULL << bx;
    u128 num = static_cast<u128>(20000ULL) * static_cast<u128>(x - p2);
    u128 den = static_cast<u128>(x) + static_cast<u128>(p2);
    return 6931ULL * bx + static_cast<u64>(num / den);
}

// تابع هش سریع برای جلوگیری از برخورد در unordered_map
struct SplitMix64Hash {
    size_t operator()(u64 x) const noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(x ^ (x >> 31));
    }
};

// =============================================================================
// 3. غربال بخش‌بندی‌شده چرخ 210 (wheel210_sieve_segment و توابع وابسته)
// =============================================================================

std::vector<u64> wheel210_sieve_segment(
    u64 low,
    u64 high,
    const std::vector<u64>& base_primes
) {
    std::vector<u64> primes;
    if (high < 2 || low > high) return primes;

    // 1) چهار عدد اول سازنده چرخ 210
    for (u64 sp : {2ULL, 3ULL, 5ULL, 7ULL}) {
        if (low <= sp && sp <= high) primes.push_back(sp);
    }

    u64 start_val = (low < 11) ? 11ULL : low;
    if (start_val > high) return primes;

    // 2) نگاشت بازه [start_val, high] به فضای شاخص چرخ 210
    u64 k_start = phi4(start_val - 1ULL);
    u64 k_end   = phi4(high) - 1ULL;
    if (k_start > k_end) return primes;

    size_t size = static_cast<size_t>(k_end - k_start + 1ULL);
    std::vector<uint8_t> is_prime(size, 1);
    u64 limit_p = isqrt(high);

    // 3) خط‌زنی مضارب اعداد اول پایه p >= 11 روی چرخ 210
    for (u64 p : base_primes) {
        if (p < 11) continue;
        if (p > limit_p) break;

        u64 q_min = static_cast<u64>((static_cast<u128>(start_val) + p - 1ULL) / p);
        if (q_min < p) q_min = p;
        u64 q_max = high / p;
        if (q_min > q_max) continue;

        u64 j_lo = phi4(q_min - 1ULL);
        u64 j_hi = phi4(q_max) - 1ULL;
        if (j_lo > j_hi) continue;

        if (j_hi - j_lo < 48ULL) {
            for (u64 j = j_lo; j <= j_hi; ++j) {
                u64 q   = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                u64 m   = p * q;
                u64 idx = phi4(m) - 1ULL - k_start;
                is_prime[static_cast<size_t>(idx)] = 0;
            }
        } else {
            size_t step = static_cast<size_t>(48ULL * p);
            for (u64 j = j_lo; j < j_lo + 48ULL; ++j) {
                u64 q      = 210ULL * (j / 48ULL) + WHEEL_210_RES[j % 48ULL];
                u64 m      = p * q;
                size_t off = static_cast<size_t>(phi4(m) - 1ULL - k_start);
                for (size_t idx = off; idx < size; idx += step) {
                    is_prime[idx] = 0;
                }
            }
        }
    }

    // 4) استخراج اعداد اول بازمانده بدون هیچ تقسیم یا باقی‌مانده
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

    u32 bn   = bit_length(n) - 1U;
    u32 bbn1 = bit_length(static_cast<u64>(bn) + 1ULL) - 1U;
    u64 upper = static_cast<u64>(
        (static_cast<u128>(694ULL) * n * (bn + bbn1 + 2U)) / 1000ULL
    );

    auto base_primes = wheel210_sieve_up_to(isqrt(upper));
    u64 block_size   = std::max<u64>(32768ULL, isqrt(upper));

    u64 cnt = 0;
    u64 low = 2;
    while (low <= upper) {
        u64 high = (upper - low < block_size) ? upper : (low + block_size - 1ULL);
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
// 4. شمارشگر دقیق زیرخطی ریشه چهارم لمر با پایه چرخ 210 (pi_lehmer_lmo)
// =============================================================================

struct LehmerContext {
    std::vector<u64> base_primes;
    std::vector<u32> pi_small;
    u64 pi_limit = 0;
    std::unordered_map<u64, u64, SplitMix64Hash> pi_cache;
    std::unordered_map<u64, u64, SplitMix64Hash> phi_cache;

    static constexpr u64 PHI_CACHE_MAX_X = 200000ULL;

    explicit LehmerContext(u64 max_x) {
        u64 cbrt_x = icbrt(max_x);
        u64 cbrt2  = cbrt_x * cbrt_x;
        pi_limit   = std::max<u64>({16ULL, isqrt(max_x), std::min<u64>(2000000ULL, cbrt2)});
        base_primes = wheel210_sieve_up_to(pi_limit);
        pi_small    = build_pi_table(pi_limit, base_primes);
        pi_cache.reserve(1 << 14);
        phi_cache.reserve(1 << 16);
    }

    u64 phi(u64 xv, u64 a) {
        if (xv == 0) return 0;
        if (a <= 4) {
            switch (a) {
                case 0: return xv;
                case 1: return (xv + 1ULL) >> 1;
                case 2: return xv - (xv >> 1) - (xv / 3ULL) + (xv / 6ULL);
                case 3: return 8ULL * (xv / 30ULL) + PHI3_TAB[xv % 30ULL];
                default: return 48ULL * (xv / 210ULL) + PHI4_TAB[xv % 210ULL];
            }
        }

        u64 pa = base_primes[static_cast<size_t>(a - 1)];
        if (xv < pa) return 1;

        // برش مربعی دقیق روی جدول pi_small
        if (a < base_primes.size() && xv <= pi_limit) {
            u64 p_next = base_primes[static_cast<size_t>(a)];
            if (static_cast<u128>(xv) < static_cast<u128>(p_next) * p_next) {
                return 1ULL + static_cast<u64>(pi_small[static_cast<size_t>(xv)]) - a;
            }
        }

        const bool use_cache = (xv <= PHI_CACHE_MAX_X);
        const u64 key = (xv << 16) | a;
        if (use_cache) {
            auto it = phi_cache.find(key);
            if (it != phi_cache.end()) return it->second;
        }

        // باز کردن بازگشت به حلقه برای حذف خطر سرریز پشته (عمق <= log_11(x))
        u64 total = 48ULL * (xv / 210ULL) + PHI4_TAB[xv % 210ULL];
        for (u64 k = 5; k <= a; ++k) {
            u64 pk = base_primes[static_cast<size_t>(k - 1)];
            u64 q  = xv / pk;
            if (q < base_primes[static_cast<size_t>(k - 2)]) {
                total -= (a - k + 1ULL);
                break;
            }
            total -= phi(q, k - 1ULL);
        }

        if (use_cache) phi_cache.emplace(key, total);
        return total;
    }

    u64 pi(u64 xv) {
        if (xv <= pi_limit) return static_cast<u64>(pi_small[static_cast<size_t>(xv)]);

        auto it = pi_cache.find(xv);
        if (it != pi_cache.end()) return it->second;

        u64 a = pi_small[static_cast<size_t>(iroot4(xv))];
        u64 b = pi_small[static_cast<size_t>(isqrt(xv))];
        u64 c = pi_small[static_cast<size_t>(icbrt(xv))];

        // فرمول دقیق ریشه چهارم لمر با i128 برای ایمنی کامل از سرریز
        i128 ans = static_cast<i128>(phi(xv, a))
                 + (static_cast<i128>(b + a - 2ULL) * static_cast<i128>(b - a + 1ULL)) / 2;

        for (u64 i = a + 1ULL; i <= b; ++i) {
            u64 w = xv / base_primes[static_cast<size_t>(i - 1)];
            ans -= static_cast<i128>(
                (w <= pi_limit) ? static_cast<u64>(pi_small[static_cast<size_t>(w)]) : pi(w)
            );
            if (i <= c) {
                u64 bi = pi_small[static_cast<size_t>(isqrt(w))];
                for (u64 j = i; j <= bi; ++j) {
                    u64 wj = w / base_primes[static_cast<size_t>(j - 1)];
                    ans -= static_cast<i128>(pi_small[static_cast<size_t>(wj)]) - static_cast<i128>(j) + 1;
                }
            }
        }

        u64 res = static_cast<u64>(ans);
        pi_cache.emplace(xv, res);
        return res;
    }
};

// تابع مستقل برای فراخوانی مستقیم pi_lehmer_lmo(x)
u64 pi_lehmer_lmo(u64 x) {
    if (x < 2) return 0;
    LehmerContext ctx(x);
    return ctx.pi(x);
}

// =============================================================================
// 5. فرمول ترکیبی فوق‌سریع و بدون خطا: H_Fast(n) (T(517))
// =============================================================================

u64 H_Fast(u64 n) {
    if (n < 1) {
        throw std::invalid_argument("Input n must be a positive integer (n >= 1).");
    }

    // 1) مقادیر بدیهی
    constexpr std::array<u64, 5> small = {2, 3, 5, 7, 11};
    if (n <= 5) return small[static_cast<size_t>(n - 1)];

    // 2) مسیر مستقیم و فوق‌سریع برای n های کوچک و متوسط
    if (n <= 10000ULL) {
        return wheel210_segmented_nth_prime(n);
    }

    // 3) بازه قطعی و بی‌قیدوشرط روسر-شونفلد تمام‌صحیح [L, U] با u128
    u32 bn   = bit_length(n) - 1U;
    u32 bbn  = bit_length(bn) - 1U;
    u32 bbn1 = bit_length(static_cast<u64>(bn) + 1ULL) - 1U;

    u128 L128 = (static_cast<u128>(693ULL) * n * (bn + bbn - 2U)) / 1000ULL + 1ULL;
    u128 U128 = (static_cast<u128>(694ULL) * n * (bn + bbn1 + 2U)) / 1000ULL;
    if (U128 > UINT64_MAX) {
        throw std::overflow_error("p_n upper bound exceeds uint64_t range.");
    }
    u64 L = static_cast<u64>(L128);
    u64 U = static_cast<u64>(U128);

    // 4) برآورد تیز تمام‌صحیح (بسط چیپولا) محصور در [L, U]
    u64 ln_n          = log_scaled(n);
    i128 ln_ln_n      = static_cast<i128>(log_scaled(ln_n)) - 92103;
    i128 cipolla_corr = ((ln_ln_n - 20000) * 10000) / static_cast<i128>(ln_n);
    i128 x0_signed    = (static_cast<i128>(n) * (static_cast<i128>(ln_n) + ln_ln_n - 10000 + cipolla_corr)) / 10000;

    u64 x0;
    if (x0_signed < static_cast<i128>(L)) {
        x0 = L;
    } else if (x0_signed > static_cast<i128>(U)) {
        x0 = U;
    } else {
        x0 = static_cast<u64>(x0_signed);
    }

    // 5) پیش‌محاسبه مشترک اعداد اول پایه و جدول pi_small
    LehmerContext ctx(U);

    // 6) یک‌بار شمارش دقیق + حلقه ایمن‌سازی تطبیقی (مستقل از فرضیه ریمان)
    u64 c0 = ctx.pi(x0);
    u64 cbrt_n = icbrt(n);
    u64 denom  = std::max<u64>(1ULL, static_cast<u64>(bn) * bn);
    u64 delta_cap = std::max<u64>(16384ULL, static_cast<u64>((static_cast<u128>(cbrt_n) * cbrt_n) / denom));

    int secant_tries = 0;
    while (true) {
        u64 abs_diff = (n > c0) ? (n - c0) : (c0 - n);
        if (static_cast<u128>(abs_diff) * bit_length(x0) <= delta_cap) break;

        if (c0 < n) {
            L = x0 + 1ULL;
        } else {
            U = x0;
        }
        if (U <= L || U - L <= delta_cap) break;

        if (secant_tries < 2) {
            i128 diff = static_cast<i128>(n) - static_cast<i128>(c0);
            i128 step = (diff * static_cast<i128>(log_scaled(x0))) / 10000;
            i128 cand = static_cast<i128>(x0) + step;
            ++secant_tries;
            if (cand > static_cast<i128>(L) && cand < static_cast<i128>(U)) {
                x0 = static_cast<u64>(cand);
            } else {
                x0 = L + ((U - L) >> 1);
            }
        } else {
            x0 = L + ((U - L) >> 1);
        }

        c0 = ctx.pi(x0);
    }

    // 7) غربال بیتی محلی چرخ 210 با خروج فوری
    u64 block_size = std::max<u64>(32768ULL, isqrt(U));

    if (c0 < n) {
        u64 cnt = c0;
        u64 low = x0 + 1ULL;
        while (low <= U) {
            u64 high = (U - low < block_size) ? U : (low + block_size - 1ULL);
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
            u64 low  = (high <= L || high - L < block_size) ? L : (high - block_size + 1ULL);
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
// 6. آزمون راستی‌آزمایی و زمان‌سنجی
// =============================================================================

int main() {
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
    };

    for (const auto& [n_val, expected] : test_cases) {
        auto t0 = std::chrono::steady_clock::now();
        u64 result = H_Fast(n_val);
        auto t1 = std::chrono::steady_clock::now();
        double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (result != expected) {
            std::cerr << "Error at n=" << n_val
                      << ": got " << result << ", expected " << expected << "\n";
            return 1;
        }
        std::cout << "H_Fast(" << std::setw(11) << n_val << ") = "
                  << std::setw(12) << result << "   ["
                  << std::fixed << std::setprecision(3) << std::setw(8) << dt_ms << " ms]  OK\n";
    }
    return 0;
}