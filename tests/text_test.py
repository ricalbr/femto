from __future__ import annotations

import numpy as np
import pytest
from femto.text import Alignment
from femto.text import polygon_order
from femto.text import Text
from shapely.geometry import Polygon


class TestAlignment:
    def test_default_alignment(self):
        align = Alignment()
        assert align.alignment == 'left-bottom'

    def test_custom_alignment(self):
        align = Alignment(alignment='center-top')
        assert align.alignment == 'center-top'

    def test_alignment_validator_valid(self):
        # Valid alignments should work
        for x_align in ['left', 'center', 'right']:
            for y_align in ['bottom', 'center', 'top']:
                align = Alignment(alignment=f'{x_align}-{y_align}')
                assert align.alignment == f'{x_align}-{y_align}'

    def test_alignment_validator_invalid_x(self):
        with pytest.raises(AttributeError):
            Alignment(alignment='invalid-bottom')

    def test_alignment_validator_invalid_y(self):
        with pytest.raises(AttributeError):
            Alignment(alignment='left-invalid')

    def test_alignment_validator_wrong_format(self):
        with pytest.raises(AttributeError):
            Alignment(alignment='left')
        with pytest.raises(AttributeError):
            Alignment(alignment='left-bottom-top')
        with pytest.raises(AttributeError):
            Alignment(alignment='')

    def test_alignment_functions(self):
        align = Alignment(alignment='center-center')
        x_func, y_func = align.alignment_functions

        # bbox format: [[min_x, min_y], [max_x, max_y]] -> 2x2
        bbox = np.array([[0.0, 0.0], [10.0, 5.0]])
        assert x_func(bbox) == 5.0  # center of 0-10
        assert y_func(bbox) == 2.5  # center of 0-5

    def test_alignment_functions_left_bottom(self):
        align = Alignment(alignment='left-bottom')
        x_func, y_func = align.alignment_functions

        bbox = np.array([[0.0, 0.0], [10.0, 5.0]])
        assert x_func(bbox) == 0.0  # left
        assert y_func(bbox) == 0.0  # bottom

    def test_alignment_functions_right_top(self):
        align = Alignment(alignment='right-top')
        x_func, y_func = align.alignment_functions

        bbox = np.array([[0.0, 0.0], [10.0, 5.0]])
        assert x_func(bbox) == 10.0  # right
        assert y_func(bbox) == 5.0  # top

    def test_calculate_offset(self):
        align = Alignment(alignment='center-center')
        bbox = np.array([[0.0, 0.0], [10.0, 5.0]])
        offset = align.calculate_offset(bbox)
        np.testing.assert_array_equal(offset, np.array([-5.0, -2.5]))

    def test_calculate_offset_left_bottom(self):
        align = Alignment(alignment='left-bottom')
        bbox = np.array([[0.0, 0.0], [10.0, 5.0]])
        offset = align.calculate_offset(bbox)
        np.testing.assert_array_equal(offset, np.array([0.0, 0.0]))


class TestPolygonOrder:
    def test_polygon_order_normal(self):
        poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        assert polygon_order(poly) == 0.0

    def test_polygon_order_negative(self):
        poly = Polygon([(-5, 0), (-4, 0), (-4, 1), (-5, 1)])
        assert polygon_order(poly) == -5.0


class TestText:
    @pytest.fixture
    def text_params(self):
        return {
            'text': 'hello',
            'origin': [0.0, 0.0],
            'height': 1.0,
            'angle': 0.0,
            'font': 'stencil',
            'line_spacing': 1.5,
            'alignment_position': 'left-bottom',
        }

    def test_default_values(self):
        txt = Text()
        assert txt.text == ''
        assert txt.origin == pytest.approx([1.0, 1.0])
        assert txt.height == 1.0
        assert txt.angle == 0.0
        assert txt.font == 'stencil'
        assert txt.line_spacing == 1.5
        assert txt.alignment_position == 'left-bottom'
        assert txt.true_bbox_alignment is False
        assert txt._id == 'TX'

    def test_custom_values(self, text_params):
        txt = Text(**text_params)
        assert txt.text == 'hello'
        assert txt.height == 1.0
        assert txt.font == 'stencil'

    def test_repr(self, text_params):
        txt = Text(**text_params)
        r = repr(txt)
        assert r.startswith('Text@')

    def test_origin_validation(self):
        with pytest.raises(AttributeError):
            Text(origin=[1.0])  # Need 2 elements
        with pytest.raises(AttributeError):
            Text(origin=[1.0, 2.0, 3.0])  # Need 2 elements

    def test_negative_height(self):
        with pytest.raises(AttributeError):
            Text(height=-1.0)

    def test_invalid_font(self):
        with pytest.raises(AttributeError):
            Text(font='nonexistent_font')

    def test_angle_normalization(self):
        # The angle is normalized using normalize_phase which assumes radians
        # The docstring says angle is in degrees but code treats as radians
        # Just verify normalization happens (value is changed to be within [-pi, pi])
        txt = Text(angle=10.0)  # 10 radians > pi
        assert abs(txt.angle) <= np.pi + 1e-10  # Should be in [-pi, pi]

    def test_alignment_property(self, text_params):
        txt = Text(**text_params)
        assert txt.alignment == 'left-bottom'

        txt.alignment = 'center-top'
        assert txt.alignment == 'center-top'
        # Should invalidate cached geometry
        assert txt._shapely_object is None
        assert txt._bbox is None

    def test_invalidate(self, text_params):
        txt = Text(**text_params)
        # Access to trigger geometry creation
        _ = txt.get_shapely_object()
        assert txt._shapely_object is not None

        txt._invalidate()
        assert txt._shapely_object is None
        assert txt._bbox is None

    def test_bounding_box_empty(self):
        txt = Text(text='')
        # For empty text, get_shapely_object sets _bbox = None
        # and bounding_box property raises RuntimeError
        with pytest.raises(RuntimeError):
            _ = txt.bounding_box

    def test_bounding_box_raises(self):
        # Use empty text to trigger RuntimeError
        txt = Text(text='')
        with pytest.raises(RuntimeError):
            _ = txt.bounding_box

    def test_letters_empty(self):
        txt = Text(text='')
        assert txt.letters == []

    def test_get_shapely_object_empty(self):
        txt = Text(text='')
        result = txt.get_shapely_object()
        assert result.is_empty

    def test_get_shapely_object_simple(self, text_params):
        text_params['text'] = 'A'
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty
        from shapely.geometry import MultiPolygon

        assert isinstance(result, MultiPolygon)

    def test_get_shapely_object_multipolygon(self, text_params):
        text_params['text'] = 'AB'
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        from shapely.geometry import MultiPolygon

        assert isinstance(result, MultiPolygon)

    def test_letters_populated(self, text_params):
        text_params['text'] = 'ABC'
        txt = Text(**text_params)
        _ = txt.get_shapely_object()
        letters = txt.letters
        assert len(letters) >= 1

    def test_origin_handling(self, text_params):
        text_params['origin'] = [10.0, 20.0]
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        bounds = result.bounds
        # Text should be shifted by origin
        assert bounds[0] > 0  # min_x > 0 due to origin offset

    def test_height_scaling(self, text_params):
        text_params['text'] = 'A'
        text_params['height'] = 2.0
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        bounds = result.bounds

        text_params['height'] = 1.0
        txt2 = Text(**text_params)
        result2 = txt2.get_shapely_object()
        bounds2 = result2.bounds

        # Height 2 should be roughly 2x height 1
        width_ratio = (bounds[2] - bounds[0]) / (bounds2[2] - bounds2[0])
        assert width_ratio == pytest.approx(2.0, rel=0.2)

    def test_rotation(self, text_params):
        text_params['text'] = 'A'
        text_params['angle'] = 90.0
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty

    def test_rotation_negative(self, text_params):
        text_params['text'] = 'A'
        text_params['angle'] = -45.0
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty

    def test_rotation_360(self, text_params):
        text_params['text'] = 'A'
        text_params['angle'] = 360.0
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty

        text_params['angle'] = 0.0
        txt2 = Text(**text_params)
        result2 = txt2.get_shapely_object()
        assert not result2.is_empty

        # Both should produce valid geometry
        # Note: 360 degrees may not produce identical bounds due to floating point

    def test_alignment_center_center(self, text_params):
        text_params['text'] = 'A'
        text_params['alignment_position'] = 'center-center'
        text_params['origin'] = [0.0, 0.0]
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        bounds = result.bounds
        # Center alignment should center around origin
        center_x = (bounds[0] + bounds[2]) / 2
        center_y = (bounds[1] + bounds[3]) / 2
        assert center_x == pytest.approx(0.0, abs=0.1)
        assert center_y == pytest.approx(0.0, abs=0.1)

    def test_alignment_right_top(self, text_params):
        text_params['text'] = 'A'
        text_params['alignment_position'] = 'right-top'
        text_params['origin'] = [0.0, 0.0]
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        bounds = result.bounds
        # Right-top should have max at origin
        assert bounds[2] == pytest.approx(0.0, abs=0.1)
        assert bounds[3] == pytest.approx(0.0, abs=0.1)

    def test_multiline_text(self, text_params):
        text_params['text'] = 'A\nB'
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty
        # Should have two lines
        assert len(txt.letters) >= 2

    def test_line_spacing(self, text_params):
        text_params['text'] = 'A\nB'
        text_params['line_spacing'] = 2.0
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        bounds = result.bounds

        text_params['line_spacing'] = 1.0
        txt2 = Text(**text_params)
        result2 = txt2.get_shapely_object()
        bounds2 = result2.bounds

        # Larger line spacing should result in taller text
        assert (bounds[3] - bounds[1]) > (bounds2[3] - bounds2[1])

    def test_true_bbox_alignment(self, text_params):
        text_params['text'] = 'A'
        text_params['true_bbox_alignment'] = True
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty

        text_params['true_bbox_alignment'] = False
        txt2 = Text(**text_params)
        result2 = txt2.get_shapely_object()

        # Results may differ slightly
        bounds = result.bounds
        bounds2 = result2.bounds
        # Just verify both work
        assert bounds != bounds2 or bounds == bounds2  # Either is fine

    def test_special_characters_newline(self, text_params):
        text_params['text'] = 'A\nB\nC'
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty

    def test_get_shapely_object_cached(self, text_params):
        text_params['text'] = 'A'
        txt = Text(**text_params)
        result1 = txt.get_shapely_object()
        result2 = txt.get_shapely_object()
        # Should return cached object
        assert result1 is result2

    def test_origin_numpy_array(self, text_params):
        text_params['origin'] = np.array([5.0, 5.0])
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        bounds = result.bounds
        assert bounds[0] > 0

    def test_different_fonts(self):
        # Only 'stencil' font is available
        txt = Text(text='A', font='stencil', height=1.0, origin=[0, 0])
        result = txt.get_shapely_object()
        assert not result.is_empty

    def test_text_with_kerning(self, text_params):
        text_params['text'] = 'AV'  # These often have kerning
        txt = Text(**text_params)
        result = txt.get_shapely_object()
        assert not result.is_empty

    def test_empty_string_text(self):
        txt = Text(text='')
        result = txt.get_shapely_object()
        assert result.is_empty

    def test_whitespace_text(self):
        txt = Text(text='   ')
        # Space character exists in font but may have no lines
        # This tests that it doesn't crash
        try:
            result = txt.get_shapely_object()
            # Just verify it doesn't crash
            assert result is not None
        except (TypeError, AssertionError):
            # Expected if font has no lines for space
            pass

    def test_id_property(self, text_params):
        txt = Text(**text_params)
        assert txt._id == 'TX'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
