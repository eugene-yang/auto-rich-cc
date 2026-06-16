from auto_rich_cc.stage3_overlay import iou, text_similarity, scale_bbox_to_full, temporal_group


def test_iou_no_overlap():
    a = {"x": 0, "y": 0, "w": 100, "h": 100}
    b = {"x": 200, "y": 200, "w": 100, "h": 100}
    assert iou(a, b) == 0.0


def test_iou_self():
    a = {"x": 0, "y": 0, "w": 100, "h": 100}
    assert abs(iou(a, a) - 1.0) < 0.001


def test_iou_partial():
    a = {"x": 0, "y": 0, "w": 100, "h": 100}
    b = {"x": 50, "y": 0, "w": 100, "h": 100}
    v = iou(a, b)
    assert 0.0 < v < 1.0


def test_text_similarity_identical():
    assert text_similarity("안녕", "안녕") == 1.0


def test_text_similarity_different():
    assert text_similarity("안녕", "세계") < 0.5


def test_scale_bbox_double():
    bbox = {"x": 100, "y": 200, "w": 50, "h": 30}
    scaled = scale_bbox_to_full(bbox, 2.0)
    assert scaled == {"x": 200, "y": 400, "w": 100, "h": 60}


def test_scale_bbox_identity():
    bbox = {"x": 10, "y": 20, "w": 30, "h": 40}
    assert scale_bbox_to_full(bbox, 1.0) == bbox


def test_temporal_group_empty():
    assert temporal_group([]) == []


def test_temporal_group_single_event():
    det = {"text": "제1화", "confidence": 0.9, "bbox": {"x": 100, "y": 100, "w": 200, "h": 50}}
    frame_dets = [
        (1.00, [det]),
        (1.33, [det]),
        (1.66, [det]),
        (2.00, [det]),
    ]
    events = temporal_group(frame_dets, min_duration=0.3)
    assert len(events) >= 1
    assert events[0]["text"] == "제1화"


def test_temporal_group_below_min_duration():
    det = {"text": "짧다", "confidence": 0.9, "bbox": {"x": 0, "y": 0, "w": 100, "h": 30}}
    # Only one frame → duration 0 → below min_duration=0.3
    frame_dets = [(1.0, [det])]
    events = temporal_group(frame_dets, min_duration=0.3)
    assert events == []
