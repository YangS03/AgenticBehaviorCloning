"""Thomson lifting column order configurations, SI units."""
SOURCE = 'https://www.thomsonlinear.com/downloads/lifting_columns/Lifting_Columns_bruk.pdf'


def _catalogue(model, pages, stroke, height, mass, speed, force, moment, ordering_range):
    source = f'Thomson {model}, pp. {pages}: {SOURCE}'
    def fact(value, level='datasheet', note=''):
        return dict(value=value, source=source + note, level=level)

    return dict(stroke_m=fact(stroke), height_m=fact(height), catalogue_mass_kg=fact(mass),
                speed_m_s=fact(speed), rated_force_N=fact(force),
                static_force_N=fact(force, 'inferred', '; holding brake; static axial load assumed equal to maximum operating load'),
                dynamic_moment_Nm=fact(moment), static_moment_Nm=fact(500),
                section_xy_m=fact([.126, .166], 'inferred', '; rectangular envelope from dimensioned end view'),
                ordering_stroke_range_m=fact(ordering_range),
                stages=dict(value=3, source='https://www.thomsonlinear.com/en/training/lifting_columns/product_overview',
                            level='datasheet'), footprint_m=fact(.166, 'inferred', '; square mounting envelope'),
                mount=fact(None, 'inferred', '; mating interfaces unverified'))


PRODUCTS = {
    'thomson-lc2000': _catalogue('LC2000', '6-7', .2, .250, 8.7, .015, 2000, 150, [.2, .6]),
    'thomson-lc3000': _catalogue('LC3000', '8-9', .3, .430, 11.6, .006, 3000, 400, [.2, .4]),
}

PRODUCTS['thomson-lc2000']['static_force_N'] = dict(value=2000, level='datasheet',
    source='https://www.thomsonlinear.com/en/product/TC16-24T12M200250E')
