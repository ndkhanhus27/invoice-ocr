"""SIFT + RANSAC homography, with rejection before applying any ROI."""


def align_image(image, reference):
    import cv2
    import numpy as np
    from PIL import Image
    def features(im):
        scale = min(1., 1400/max(im.size))
        small = im.resize((round(im.width*scale), round(im.height*scale)))
        gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
        return cv2.SIFT_create(nfeatures=4000).detectAndCompute(gray, None), scale
    (keys1, desc1), scale1 = features(image)
    (keys2, desc2), scale2 = features(reference)
    if desc1 is None or desc2 is None or len(desc2)<2:
        return None, {'reason':'insufficient_features'}
    pairs = cv2.BFMatcher().knnMatch(desc1, desc2, k=2)
    matches = [p[0] for p in pairs if len(p)==2 and p[0].distance < .7*p[1].distance]
    if len(matches)<12:
        return None, {'reason':'insufficient_matches','matches':len(matches)}
    src = np.float32([keys1[m.queryIdx].pt for m in matches])/scale1
    dst = np.float32([keys2[m.trainIdx].pt for m in matches])/scale2
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.)
    if matrix is None or mask is None:
        return None, {'reason':'homography_failed'}
    inside = mask.ravel().astype(bool)
    info = {'matches':len(matches),'inliers':int(inside.sum()),'inlier_ratio':float(inside.mean())}
    if inside.sum()<12 or inside.mean()<.45:
        return None, dict(info,reason='low_inlier_support')
    hull = cv2.convexHull(dst[inside])
    coverage = cv2.contourArea(hull)/(reference.width*reference.height)
    corners = np.float32([[0,0],[image.width,0],[image.width,image.height],[0,image.height]]).reshape(-1,1,2)
    mapped = cv2.perspectiveTransform(corners, matrix)
    area = cv2.contourArea(mapped, oriented=True)/(reference.width*reference.height)
    if not np.isfinite(mapped).all() or not cv2.isContourConvex(mapped) or not .5<area<1.8 or coverage<.15:
        return None, dict(info,reason='implausible_geometry',coverage=coverage,area_ratio=area)
    transformed = cv2.warpPerspective(np.asarray(image),matrix,reference.size,borderValue=(255,255,255))
    valid = cv2.warpPerspective(np.full((image.height,image.width),255,np.uint8),matrix,reference.size)
    if (valid>0).mean()<.85:
        return None, dict(info,reason='insufficient_page_coverage')
    info.update(reason=None, coverage=coverage, matrix=matrix.tolist())
    return Image.fromarray(transformed), info
