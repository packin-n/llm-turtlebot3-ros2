"""Visual grounding: "the red cup" + camera frame -> pixel bounding box.

Contribution: Qiu Yuxin - Task 4.i.

Coordinate conventions differ per model - the most common source of bugs:
  gemini   native "box_2d": [ymin, xmin, ymax, xmax] normalised to 0-1000
  qwen     "bbox_2d": [x1, y1, x2, y2] normalised to 0-1000 (Qwen3-VL API)
  generic  (GPT) we ask for [x1, y1, x2, y2] normalised to 0-1000 as well;
           GPT boxes are approximate, which is acceptable here because the
           controller only needs the bearing of the box centre and refines
           it on every step.
Every returned box is sanity-checked and drawn on a saved debug frame.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from .llm_client import BaseClient, extract_json

PROMPTS = {
    'gemini': ('Detect the {target} in this robot camera image. '
               'Return ONLY JSON: {{"found": true, "box_2d": [ymin, xmin, ymax, xmax], "label": "<short name>"}} '
               'with coordinates normalised to 0-1000. If several objects could match, choose the one that best '
               'matches the whole description (colour and type). If no such object is visible, return {{"found": false}}.'),
    'qwen': ('Locate the {target} in the image and output its bbox coordinates using JSON format: '
             '{{"found": true, "bbox_2d": [x1, y1, x2, y2], "label": "<short name>"}} '
             '(coordinates normalised to 0-1000). If it is not visible, output {{"found": false}}.'),
    'generic': ('Find the {target} in this robot camera image (origin at the top-left corner). '
                'Answer ONLY with JSON: {{"found": true|false, "bbox": [x1, y1, x2, y2], "label": "<short name>", '
                '"confidence": <0-1>}} where x is measured left-to-right and y top-to-bottom, both normalised to '
                '0-1000 of the image width/height. Choose the object that best matches the whole description '
                '(colour and type); if it is not clearly visible, answer {{"found": false}}.'),
}


@dataclass
class Detection:
    found: bool
    bbox: tuple | None = None      # pixel (x1, y1, x2, y2)
    label: str = ''
    latency_s: float = 0.0
    raw: str = ''
    error: str | None = None


def to_pixels(style: str, d: dict, w: int, h: int):
    if style == 'gemini':
        box = d.get('box_2d') or d.get('bbox')
        if not box or len(box) != 4:
            return None
        y1, x1, y2, x2 = [float(v) for v in box]
    else:
        box = d.get('bbox_2d') or d.get('bbox') or d.get('box_2d')
        if not box or len(box) != 4:
            return None
        x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, x2 = x1 / 1000 * w, x2 / 1000 * w
    y1, y2 = y1 / 1000 * h, y2 / 1000 * h
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(w - 1.0, x2), min(h - 1.0, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (x1, y1, x2, y2)


class VLMGrounder:
    def __init__(self, client: BaseClient, style: str = 'generic', debug_dir: str | None = 'logs/grounding',
                 max_tokens: int = 300):
        if style not in PROMPTS:
            raise ValueError(f'unknown grounding style {style}')
        self.client = client
        self.style = style
        self.debug_dir = debug_dir
        self.max_tokens = max_tokens
        self._n = 0

    def locate(self, image, target: str) -> Detection:
        h, w = image.shape[:2]
        prompt = PROMPTS[self.style].format(target=target)
        t0 = time.perf_counter()
        try:
            r = self.client.complete([{'role': 'user', 'content': prompt}], images=[('Camera image:', image)],
                                     json_mode=True, max_tokens=self.max_tokens, stage='ground')
        except Exception as e:  # noqa: BLE001
            return Detection(False, latency_s=time.perf_counter() - t0, error=str(e))
        det = Detection(False, latency_s=time.perf_counter() - t0, raw=r.text)
        try:
            d = extract_json(r.text)
        except ValueError as e:
            det.error = str(e)
            return det
        if isinstance(d, list):                      # Qwen style: list of boxes
            d = d[0] if d else {'found': False}
            d.setdefault('found', True)
        found = d.get('found', True)
        if isinstance(found, str):
            found = found.lower() == 'true'
        if found:
            box = to_pixels(self.style, d, w, h)
            if box is not None:
                det.found, det.bbox, det.label = True, box, str(d.get('label', target))
        self._save(image, target, det)
        return det

    def _save(self, image, target, det):
        if not self.debug_dir:
            return
        try:
            import cv2
            os.makedirs(self.debug_dir, exist_ok=True)
            img = image.copy()
            if det.bbox:
                x1, y1, x2, y2 = [int(v) for v in det.bbox]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, det.label[:30], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0), 1)
            else:
                cv2.putText(img, f'{target}: not found', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            self._n += 1
            cv2.imwrite(os.path.join(self.debug_dir, f'{time.strftime("%H%M%S")}_{self._n:03d}.jpg'), img)
        except Exception:  # noqa: BLE001
            pass
