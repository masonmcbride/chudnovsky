"""CHUD_PROFILE=1 prints phase timings; CHUD_TRACE=/tmp/chud.json exports a
Chrome/Perfetto trace. Flags are read at import; disabled phases are unwrapped.
"""
import os as _os
from math import ceil, log10, log2
from gmpy2 import mpz, mpfr, fac, divexact, sqrt, context, get_emax_max
from gmpy2 import get_context as gmpy2_get_context

_profile = _os.getenv("CHUD_PROFILE") == "1"
_trace = _os.getenv("CHUD_TRACE")
if _profile or _trace:
    import atexit, json, sys
    from functools import wraps
    from threading import get_ident
    from time import perf_counter_ns

    _events = []
    _origin = perf_counter_ns()

    def _timed(name):
        def decorate(fn):
            @wraps(fn)
            def timed(*args, **kwargs):
                start = perf_counter_ns()
                try:
                    return fn(*args, **kwargs)
                finally:
                    elapsed = perf_counter_ns() - start
                    completed = sys.exc_info()[0] is None
                    if _profile:
                        suffix = "" if completed else " (incomplete)"
                        print(f"{name}: {elapsed * 1e-9:.9f} s{suffix}", file=sys.stderr)
                    if _trace:
                        _events.append(dict(name=name, ph="X", ts=(start-_origin)/1000,
                                            dur=elapsed/1000, pid=_os.getpid(), tid=get_ident(),
                                            args={"completed": completed}))
            return timed
        return decorate

    @atexit.register
    def _write_trace():
        if _trace:
            with open(_trace, "w") as out:
                json.dump({"traceEvents": _events}, out)
else:
    def _timed(name):
        return lambda fn: fn

A = 13591409
B = 545140134
X = mpz(-640320**3)

avg_digits_per_iteration = log10(640320**3 / 1728)

def digit_to_iteration(d: int) -> int:
    return ceil(d / avg_digits_per_iteration) + 1
        
@_timed("iterative.summation")
def _iterative_sum(K):
    C = lambda k: divexact(fac(6*k), fac(3*k)*fac(k)**3)
    P = lambda k: A + B*k

    s = mpz(0)

    for k in range(K):
        s = s*X + C(k)*P(k)

    return s

def _reconstruct(s, K, bits):
    # Exact intermediates can exceed MPFR's default exponent range at 1b digits.
    with context(precision=bits, emax=get_emax_max()):
        return sqrt(mpfr(10005)) * (426880*X**(K-1)) / s

_iterative_finish = _timed("iterative.reconstruction")(_reconstruct)
_recurrence_finish = _timed("recurrence.reconstruction")(_reconstruct)

@_timed("recurrence.summation")
def _recurrence_sum(K):
    C = mpz(1)
    s = mpz(A)

    for k in range(1, K):
        C = divexact(C*24*(6*k-5)*(2*k-1)*(6*k-1), k**3)
        s = s*X + C*(A + B*k)

    return s

def iterative_chudnovsky(digits: int) -> mpfr:
    K = digit_to_iteration(digits)
    bits = ceil(digits*log2(10)) + 64
    gmpy2_get_context().precision = bits
    return _iterative_finish(_iterative_sum(K), K, bits)

def recurrence_chudnovsky(digits: int) -> mpfr:
    K = digit_to_iteration(digits)
    bits = ceil(digits*log2(10)) + 64
    gmpy2_get_context().precision = bits
    return _recurrence_finish(_recurrence_sum(K), K, bits)


def binary_split(a, b):
    if b == a + 1:
        Pab = -(6*a - 5)*(2*a - 1)*(6*a - 1)
        Qab = 10939058860032000 * a**3
        Rab = Pab * (545140134*a + 13591409)
    else:
        m = (a + b) // 2
        Pam, Qam, Ram = _binary_split(a, m)
        Pmb, Qmb, Rmb = _binary_split(m, b)
        
        Pab = Pam * Pmb
        Qab = Qam * Qmb
        Rab = Qmb * Ram + Pam * Rmb
    return Pab, Qab, Rab

# Only the outer call is timed; recursion calls the original function directly.
_binary_split = binary_split
binary_split = _timed("binary.summation")(binary_split)

@_timed("binary.reconstruction")
def _binary_finish(Q, R, bits):
    with context(precision=bits, emax=get_emax_max()):
        return sqrt(mpfr(10005)) * (426880*Q) / (A*Q + R)

def binary_chudnovsky(digits: int) -> mpfr:
    K = digit_to_iteration(digits)
    bits = ceil(digits*log2(10)) + 64
    gmpy2_get_context().precision = bits
    _, Q, R = binary_split(1, K) if K > 1 else (1, 1, 0)
    return _binary_finish(Q, R, bits)

