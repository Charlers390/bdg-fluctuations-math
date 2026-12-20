import pathlib
import sys
from fractions import Fraction
from itertools import permutations

import mpmath as mp
import sympy as sy
from mpmath import iv

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from certificates._certify_timelike import certify as certify_timelike, point


def require(predicate, label):
    if not predicate:
        raise ArithmeticError(label)


def moments(order):
    half = sy.S.Half
    return (half / (order + half) + 14 / (order + 1) - 3 / (order + 1)**2
            - 9 / (order + 3 * half)**2 - 14 / (order + 2) - 3 / (order + 2)**2 - half / (order + 5 * half))


def symbolic_checks():
    order = sy.symbols('n', integer=True, nonnegative=True)
    multiplier = 1 + 9 * order + 8 * order * (order - 1) + sy.Rational(4, 3) * order * (order - 1) * (order - 2)
    actual = (order + 1) * (order + 2) * multiplier * moments(order)
    expected = 3 / ((order + 2) * (2 * order + 3) * (2 * order + 5))
    require(sy.factor(actual - expected) == 0, 'response coefficients')
    beta = 3 / (2 * order + 1) - 3 / (order + 1) + 3 / (2 * order + 3)
    require(sy.factor(expected.subs(order, order - 1) - beta) == 0, 'Laplace moments')
    require(beta.subs(order, 0) == 1, 'zero-order term')


def quad_checks():
    mp.mp.dps = 65
    def direct(density):
        def integrand(root):
            arg = density * root**2
            polynomial = -1 + 9 * arg - 8 * arg**2 + 4 * arg**3 / 3
            slope = 9 - 16 * arg + 4 * arg**2 - polynomial
            weight = 1 + 28 * root + 12 * root * mp.log(root) + 36 * root**2 * mp.log(root) - 28 * root**3 + 12 * root**3 * mp.log(root) - root**4
            return weight * density * mp.exp(-arg) * (2 * polynomial + arg * slope)
        return 1 + mp.quad(integrand, [0, mp.mpf('.01'), mp.mpf('.1'), 1])
    for density in map(mp.mpf, ['0.005', '1', '20', '1000', '20000']):
        positive = 3 * mp.quad(lambda root: (1 - root)**2 * mp.exp(-density * root**2), [0, mp.mpf('.01'), mp.mpf('.1'), 1])
        error = abs(direct(density) - positive)
        require(error < mp.mpf('1e-55'), 'independent integral mismatch')
        print('density', float(density), 'response', mp.nstr(positive, 12), 'difference', mp.nstr(error, 4))


def projected_lower(density):
    value = point(density)
    lower = 3 * (iv.sqrt(iv.pi) / (2 * iv.sqrt(value)) - 1 / value)
    require(lower > 0, 'Gaussian lower bound only used at high density')
    return point('8/3') * lower**2 / iv.sqrt(value)


def boost_factor(density):
    chi = iv.ln(point('.76') * iv.sqrt(iv.sqrt(point(density) / 16)) / point('1.7'))
    require(chi > 0, 'outside timelike geometry')
    return (1 - iv.exp(-4 * chi) - 4 * chi * iv.exp(-2 * chi)) / 8


def uniform_check():
    iv.dps = 45
    target = point('0.000039')
    timelike_coeff = certify_timelike()
    factor = timelike_coeff.a / boost_factor(1000)
    require(projected_lower(1000) > target, 'low-density branch')
    cells = [(projected_lower(left + 50) + factor * boost_factor(left), left) for left in range(1000, 50000, 50)]
    floor, left = min(cells, key=lambda entry: entry[0].a)
    require(floor > target, 'intermediate-density branch')
    require(factor * boost_factor(50000) > target, 'unbounded branch')
    ratio = 2 * target / (420 * iv.sqrt(iv.pi))
    require(ratio > point('0.0000001047'), 'uniform variance ratio')
    print('cells:', len(cells), 'weakest cell:', left, left + 50, 'lower endpoint:', floor.a)
    print('high-density endpoint:', (factor * boost_factor(50000)).a, 'ratio:', ratio.a)


def isolated_check():
    eps = sy.symbols('eps')
    weights = [-1, 9, -16, 8]
    def shifted(count):
        return sum(sy.binomial(count, index) * eps**index * (1-eps)**(count-index) * weights[index] for index in range(count+1))
    classes = []
    for order in permutations(('a', 'b', 'c', 'd')):
        first, last, other, end = map(order.index, ('a', 'b', 'c', 'd'))
        if first < last and other < end:
            classes.append((sum(first < value < last for value in (other, end)), sum(other < value < end for value in (first, last))))
    double = [pair for pair in classes if sum(pair) == 2]
    require(sorted(double) == [(0, 2), (1, 1), (1, 1), (2, 0)], 'double shifts')
    single_mass = 4 * 20 - 2 * len(double)
    coefficient = single_mass * (shifted(1)*shifted(0)-1) + sum(shifted(first)*shifted(second)-1 for first, second in double)
    require(sy.expand(coefficient) == -800*eps + 270*eps**2, 'zero-background coefficient')
    probabilities = [Fraction(moments(sy.Integer(order))) for order in range(3)]
    chain = probabilities[0] * probabilities[2]
    exposure = 2 * probabilities[0] * probabilities[1]
    require(chain == Fraction(1,705600) and exposure == Fraction(1,21000), 'geometric moments')
    margin = 530 * chain - 2816 * exposure / 200
    require(margin > 0, 'single-diagram negative region')
    print('single-diagram guaranteed negative to 1/200, normalized margin:', margin)


if __name__ == '__main__':
    symbolic_checks()
    quad_checks()
    uniform_check()
    isolated_check()
