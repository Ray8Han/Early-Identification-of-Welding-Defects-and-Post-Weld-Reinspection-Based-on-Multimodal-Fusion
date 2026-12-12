from fractions import Fraction

import av
import numpy as np
import pytest

from welding.prepare import estimate_video_bounds


@pytest.mark.parametrize("active",[True,False])
def test_brightness_bounds_from_real_pts(tmp_path,active):
    path=tmp_path/"arc.avi"
    with av.open(str(path),"w") as container:
        stream=container.add_stream("ffv1",rate=10)
        stream.width=96
        stream.height=60
        stream.pix_fmt="bgr0"
        for i in range(60):
            level=80 if active and 15<=i<=40 else 10
            frame=av.VideoFrame.from_ndarray(np.full((60,96,3),level,np.uint8),format="rgb24")
            frame.pts=i
            frame.time_base=Fraction(1,10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    if active:
        bounds=estimate_video_bounds(path)
        assert bounds["video_start_s"]==pytest.approx(1.5)
        assert bounds["video_end_s"]==pytest.approx(4.0)
        assert bounds["video_alignment_status"]=="offline_estimated_luma_v1"
    else:
        with pytest.raises(ValueError,match="weak"):
            estimate_video_bounds(path)
