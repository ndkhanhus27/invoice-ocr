"""Conservative document rectification; originals and geometry remain inspectable."""
import math

import numpy as np
from PIL import Image, ImageOps


def _paper_quad(gray, cv2):
    """Accept only a large bright sheet with a darker surrounding background."""
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, .02 * perimeter, True)
        area = cv2.contourArea(polygon)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        if not .20 <= area / (width * height) <= .97:
            continue
        points = polygon.reshape(4, 2).astype(np.float32)
        # A clipped page is not a reliable complete document boundary.
        if (points[:, 0].min() < 2 or points[:, 1].min() < 2
                or points[:, 0].max() > width - 3 or points[:, 1].max() > height - 3):
            continue
        center = points.mean(axis=0)
        points = points[np.argsort(np.arctan2(points[:, 1]-center[1], points[:, 0]-center[0]))]
        points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
        # Reject extreme perspective and non-document shapes.
        sides = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        if min(sides) < .25 * min(width, height) or max(sides) / min(sides) > 3:
            continue
        inside = np.zeros_like(gray)
        cv2.fillConvexPoly(inside, points.astype(np.int32), 255)
        interior = cv2.erode(inside, np.ones((9, 9), np.uint8)) > 0
        exterior = cv2.dilate(inside, np.ones((9, 9), np.uint8)) == 0
        if not exterior.any() or np.median(gray[interior])-np.median(gray[exterior]) < 25:
            continue
        return points
    return None


def _skew(gray, cv2):
    """Estimate small skew from several agreeing long near-horizontal lines."""
    height, width = gray.shape
    edges = cv2.Canny(gray, 60, 180)
    lines = cv2.HoughLinesP(edges, 1, np.pi/720, threshold=60,
                            minLineLength=max(60, width//5), maxLineGap=15)
    if lines is None:
        return None
    angles, lengths, midpoints = [], [], []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = math.degrees(math.atan2(int(y2)-int(y1), int(x2)-int(x1)))
        angle = (angle+90) % 180-90
        if abs(angle) <= 40:
            angles.append(angle)
            lengths.append(math.hypot(int(x2)-int(x1), int(y2)-int(y1)))
            midpoints.append((int(y1)+int(y2))/2)
    if len(angles) < 4:
        return None
    angles, lengths, midpoints = map(np.asarray, (angles, lengths, midpoints))
    order = np.argsort(angles)
    median = angles[order[np.searchsorted(np.cumsum(lengths[order]), lengths.sum()/2)]]
    agree = np.abs(angles-median) <= .6
    if (agree.sum() < 4 or lengths[agree].sum()/lengths.sum() < .8
            or np.ptp(midpoints[agree]) < height*.2 or abs(median) < .35):
        return None
    return float(median)


def orient_page(frame, ocr):
    """Compare actual OCR in all four directions; abstain on close scores."""
    candidates = []
    hints = {'invoice', 'total', 'subtotal', 'date', 'bill', 'ship', 'tax', 'amount', 'payment'}
    for angle in (0, 90, 180, 270):
        rotated = frame.rotate(angle, expand=True)
        rotated.thumbnail((1600, 1600), Image.Resampling.BICUBIC)
        try:
            words = ocr.read(rotated)
        except ValueError as error:
            # A malformed OCR result in a trial direction must not kill a page.
            # Incomplete evidence cannot justify an automatic rotation.
            print(f'OCR orientation {angle}: {error}; keeping this trial unavailable',flush=True)
            candidates.append({'angle':angle,'score':0,'words':0,'keywords':0,'error':str(error)})
            continue
        finally:
            rotated.close()
        usable = [w for w in words if float(w.get('score', 0)) >= .7
                  and sum(c.isalpha() for c in w['text']) >= 2]
        letters = sum(min(12, sum(c.isalpha() for c in w['text']))*float(w['score']) for w in usable)
        keywords = sum(w['text'].strip(' :.;').lower() in hints for w in usable)
        candidates.append({'angle': angle, 'score': letters+10*keywords, 'words': len(usable),
                           'keywords': keywords})
    ranked = sorted(candidates, key=lambda r: -r['score'])
    best, second = ranked[:2]
    margin = (best['score']-second['score'])/max(best['score'], 1)
    reliable = (not any('error' in c for c in candidates)
                and best['words'] >= 5 and best['score'] >= 30 and margin >= .20)
    angle = best['angle'] if reliable else 0
    report = {'candidates': candidates, 'accepted': reliable, 'angle_degrees': angle,
              'relative_margin': margin, 'status': 'accepted' if reliable else 'ambiguous'}
    return frame.rotate(angle, expand=True), report


def normalize_page(image, *, enabled=True, ocr=None):
    """Return a new RGB page and a report; do not modify the caller's image.

    Handles EXIF, visible sheet boundaries, skew and OCR-based cardinal rotation.
    It does not dewarp curved paper or guarantee camera-photo OCR.
    """
    frame = ImageOps.exif_transpose(image).convert('RGB')
    report = {'enabled': enabled, 'original_size': list(image.size),
              'exif_transposed': image.getexif().get(274, 1) != 1,
              'operations': [], 'warnings': [], 'review_required': False, 'status': 'unchanged'}
    if enabled:
        import cv2  # Required cloud dependency; do not silently skip missing OpenCV.
        scale = min(1., 1400/max(frame.size))
        small = frame.resize((round(frame.width*scale), round(frame.height*scale)))
        gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
        small.close()
        quad = _paper_quad(gray, cv2)
        if quad is not None:
            source = quad / scale
            top, right, bottom, left = np.linalg.norm(source-np.roll(source, -1, axis=0), axis=1)
            width, height = round(max(top, bottom)), round(max(left, right))
            target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
            matrix = cv2.getPerspectiveTransform(source.astype(np.float32), target)
            warped = cv2.warpPerspective(np.asarray(frame), matrix, (width, height),
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
            frame.close(); frame = Image.fromarray(warped)
            report['operations'].append({'method': 'perspective', 'source_quad': source.tolist(),
                                          'matrix': matrix.tolist(), 'output_size': [width, height]})
        # Re-estimate after perspective correction, rather than rotating twice
        # using angles measured in the original photograph.
        scale = min(1., 1400/max(frame.size))
        small = frame.resize((round(frame.width*scale), round(frame.height*scale)))
        angle = _skew(cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY), cv2)
        small.close()
        if angle is not None:
            rotated = frame.rotate(angle, resample=Image.Resampling.BICUBIC,
                                   expand=True, fillcolor='white')
            frame.close(); frame = rotated
            report['operations'].append({'method': 'deskew', 'angle_degrees': angle,
                                          'output_size': list(frame.size)})
        if ocr is not None:
            oriented, orientation = orient_page(frame, ocr)
            frame.close(); frame = oriented
            report['orientation'] = orientation
            if orientation['angle_degrees']:
                report['operations'].append({'method': 'orientation',
                                              'angle_degrees': orientation['angle_degrees']})
                sample = frame.copy(); sample.thumbnail((1400, 1400))
                residual = _skew(cv2.cvtColor(np.asarray(sample), cv2.COLOR_RGB2GRAY), cv2)
                sample.close()
                if residual is not None:
                    rotated = frame.rotate(residual, resample=Image.Resampling.BICUBIC,
                                           expand=True, fillcolor='white')
                    frame.close(); frame = rotated
                    report['operations'].append({'method': 'deskew', 'angle_degrees': residual,
                                                  'output_size': list(frame.size)})
            if not orientation['accepted']:
                report['warnings'].append('orientation_ambiguous')
        else:
            report['warnings'].append('orientation_not_checked')
        sample = frame.copy()
        sample.thumbnail((1400, 1400))
        gray = cv2.cvtColor(np.asarray(sample), cv2.COLOR_RGB2GRAY)
        sample.close()
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        report['quality'] = {'laplacian_variance': sharpness,
                             'mean_brightness': float(gray.mean()),
                             'note': 'Heuristic warnings, not calibrated quality probabilities.'}
        if min(frame.size) < 600:
            report['warnings'].append('low_resolution')
        if sharpness < 30:
            report['warnings'].append('blur_or_low_detail')
        if gray.mean() < 55:
            report['warnings'].append('dark_image')
        report['review_required'] = bool(report['warnings'])
        report['status'] = 'corrected' if report['operations'] else 'no_reliable_correction'
    else:
        report['status'] = 'disabled'
    report['output_size'] = list(frame.size)
    report['limitations'] = 'Cannot recover missing content, severe blur, occlusion or curved-page distortion.'
    return frame, report
