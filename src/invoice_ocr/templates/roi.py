"""Crop xywh normalized coordinates, retaining every region per field."""
import math


def crop_regions(image, fields):
    width, height = image.size
    crops = {}
    for field, regions in fields.items():
        crops[field] = []
        for region in regions:
            x,y,w,h = region['bbox']
            if not (0 <= x < 1 and 0 <= y < 1 and w>0 and h>0 and x+w<=1.000001 and y+h<=1.000001):
                raise ValueError('Invalid ROI: '+field)
            # Suppress floating-point noise at exact pixel boundaries.
            crops[field].append(image.crop((math.floor(x*width+1e-9), math.floor(y*height+1e-9),
                min(width,math.ceil((x+w)*width-1e-9)), min(height,math.ceil((y+h)*height-1e-9)))))
    return crops
