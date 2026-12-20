from fractions import Fraction
from math import factorial

import sympy as sy
from mpmath import iv


def point(value):
    value = Fraction(value)
    return iv.mpf(value.numerator) / value.denominator


def span(left, right):
    return iv.mpf([left.a, right.b])


def grid(start, stop, count):
    start, stop = Fraction(start), Fraction(stop)
    width = (stop - start) / count
    for index in range(count):
        yield point(start + width * index), point(start + width * (index + 1)), point(width)


def kernels():
    arg = sy.Symbol('t')
    poly = 4 * arg**3 - 24 * arg**2 + 27 * arg - 3
    scale = 2 * iv.sqrt(6) / 9
    result = []
    for order in range(3):
        coeff = tuple(map(int, sy.Poly(poly, arg).all_coeffs()))
        poly = sy.diff(poly, arg) - poly
        brackets = sy.polys.polytools.intervals(poly, eps=sy.Rational(1, 10**25))
        roots = [span(point(str(left)), point(str(right))) for (left, right), _ in brackets]
        if len(roots) != 3:
            raise ArithmeticError('Critical point isolation failed')

        def evaluate(value, coeff=coeff):
            total = coeff[0]
            for entry in coeff[1:]:
                total = total * value + entry
            return total * scale * iv.exp(-value)

        critical = [(root, evaluate(root)) for root in roots]

        def extrema(value, evaluate=evaluate, critical=critical):
            candidates = [evaluate(value.a), evaluate(value.b)]
            candidates.extend(height for root, height in critical
                              if not (root.b < value.a or root.a > value.b))
            return span(min(item.a for item in candidates), max(item.b for item in candidates))

        result.append(extrema)
    return result


def gamma_tail(order, value):
    return factorial(order - 1) * iv.exp(-value) * sum(
        value**index / factorial(index) for index in range(order))


def certify():
    iv.dps = 45
    kernel, first, second = kernels()
    radius = point('2.2')
    minimum = point('0.75')
    edge_tail = 8 * iv.sqrt(6) * gamma_tail(5, minimum * 49) / (3 * minimum * 7)
    bulk_tail = 16 * iv.sqrt(6) * gamma_tail(6, minimum * 81) / (3 * iv.sqrt(minimum))

    def weight(value):
        return (value**2 - 1) / 2 - value * iv.ln(value)

    def clipped(value):
        return (radius**2 - value**2 / radius**2) / 2 - value * iv.ln(radius**2 / value)

    edges = []
    for segment, (start, stop, count) in enumerate([(1, '2.2', 120), ('2.2', '4.84', 240), ('4.84', 7, 160)]):
        for left, right, width in grid(start, stop, count):
            full = span(weight(left), weight(right))
            kept = full if segment == 0 else point(0)
            error = full if segment == 2 else point(0)
            if segment == 1:
                kept = span(clipped(right), clipped(left))
                error = span(weight(left) - clipped(left), weight(right) - clipped(right))
            edges.append((span(left, right)**2, width * kept, width * error))
    bulk = []
    for left, right, width in grid(1, 3, 160):
        box = span(left, right)
        delta = box - 1
        poly = delta**6 * (point('1/15') + 11 * delta / 105 + delta**2 / 24)
        bulk.append((box**4, width * box * poly))

    integral = point(0)
    floors = []
    for left, right, _ in grid('0.75', 1, 20):
        slab = span(left, right)
        kept, error = point(0), point(0)
        for arg, keep_weight, error_weight in edges:
            slope = first(slab * arg)
            kept += keep_weight * slope
            error += error_weight * abs(slope)
        bulk_error = sum(weight_box * abs(second(slab * arg)) for arg, weight_box in bulk)
        lower = (kernel(slab) + 24 * slab * kept - 24 * slab * error - 2 * edge_tail
                 - 96 * slab**2 * bulk_error - bulk_tail).a
        if not lower > 0:
            raise ArithmeticError('Nonpositive slab: ' + str(left))
        integral += lower**2 * 2 * (iv.sqrt(right) - iv.sqrt(left))
        floors.append(lower)
    alpha = point('0.24')
    boost = iv.ln((1 - alpha) * iv.sqrt(iv.sqrt(point('1000/16'))) / (radius - point('0.5')))
    rapidity = (1 - iv.exp(-4 * boost) - 4 * boost * iv.exp(-2 * boost)) / 8
    coefficient = 6 * alpha**4 * (1 - alpha)**2 * rapidity * integral / (radius - point('0.5'))**2
    print('slabs:', len(floors), 'min h lower:', min(floors), 'c lower:', coefficient.a)
    print('edge tail:', edge_tail, 'bulk tail:', bulk_tail)
    if not (boost > 0 and coefficient.a > point('0.00000157536')):
        raise ArithmeticError('Conservative target not enclosed from below')
    return coefficient


if __name__ == '__main__':
    certify()
