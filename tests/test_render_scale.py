"""Labels must stay readable on large frames."""
import numpy as np

from pipeline.render import draw_result, draw_unit
from tests.test_video_pipeline import make_pipeline, person, run_frames


def test_unit_is_one_for_small_frames_and_grows_with_the_long_side():
    assert draw_unit(640, 360) == 1.0
    assert draw_unit(960, 540) == 1.0
    assert draw_unit(3840, 2160) == 4.0
    assert draw_unit(2160, 3840) == 4.0  # portrait: same as landscape




def test_banner_and_text_are_taller_on_a_4k_frame():
    pipeline = make_pipeline([[person()]] * 3)
    result = run_frames(pipeline, 3)[-1]
    small = draw_result(np.full((360, 640, 3), 90, np.uint8), result, camera_id="cam")
    big = draw_result(np.full((3840, 2160, 3), 90, np.uint8), result, camera_id="cam")

    def banner_rows(img):  # the banner is the black band at the top of a grey frame
        return int((img[:, 1, :].sum(axis=1) == 0).sum())

    # cv2.rectangle is inclusive of its end row, hence the +1
    assert banner_rows(small) == 21
    assert banner_rows(big) == 81
