"""Synthetic geometry and mocked OCR: no model downloads or inference."""
import importlib.util
import unittest

import numpy as np
from PIL import Image, ImageDraw

from invoice_ocr.extraction.preprocessing import normalize_page, orient_page, _skew


class OrientationTests(unittest.TestCase):
    def test_failed_trial_abstains_instead_of_crashing_or_accepting_rotation(self):
        class FakeOCR:
            def read(self,image):
                if image.width>image.height:raise ValueError('OCR word outside image coordinates')
                return [{'text':'Invoice','score':.99}]*10
        with Image.new('RGB',(200,300),'white') as image:
            result,report=orient_page(image,FakeOCR())
            self.assertFalse(report['accepted'])
            self.assertEqual(report['angle_degrees'],0)
            self.assertEqual(sum('error' in c for c in report['candidates']),2)
            self.assertEqual(result.tobytes(),image.tobytes());result.close()

    def test_all_cardinal_rotations_restore_marker(self):
        class FakeOCR:
            def read(self, image):
                # Our synthetic page is upright only when its red corner is top-left.
                upright = image.width < image.height and image.getpixel((10, 10)) == (255, 0, 0)
                return ([{'text': text, 'score': .99} for text in
                         ['Invoice','Total','Subtotal','Date','Amount','Payment']] if upright else [])
        with Image.new('RGB', (200, 300), 'white') as page:
            ImageDraw.Draw(page).rectangle((0, 0, 30, 30), fill='red')
            for angle in (0, 90, 180, 270):
                with self.subTest(angle=angle):
                    rotated = page.rotate(angle, expand=True)
                    result, report = orient_page(rotated, FakeOCR())
                    self.assertTrue(report['accepted'])
                    self.assertEqual(result.size, page.size)
                    self.assertEqual(result.tobytes(), page.tobytes())
                    result.close(); rotated.close()

    def test_ambiguous_ocr_keeps_pixels(self):
        class FakeOCR:
            def read(self, image):
                return [{'text':'TOTAL', 'score':.95}] * 6
        with Image.new('RGB', (200,300), 'white') as image:
            result, report = orient_page(image, FakeOCR())
            self.assertFalse(report['accepted'])
            self.assertEqual(report['angle_degrees'], 0)
            self.assertEqual(result.tobytes(), image.tobytes())
            result.close()

    def test_disabled_preserves_image_without_opencv_or_ocr(self):
        with Image.new('RGB',(200,300),'blue') as image:
            result, report = normalize_page(image,enabled=False)
            self.assertEqual(report['status'],'disabled')
            self.assertEqual(result.tobytes(),image.tobytes())
            result.close()

    def test_exif_is_applied_even_when_geometry_disabled(self):
        with Image.new('RGB',(200,300),'white') as image:
            image.getexif()[274]=6
            result, report=normalize_page(image,enabled=False)
            self.assertEqual(result.size,(300,200))
            self.assertTrue(report['exif_transposed'])
            result.close()


@unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV installed in cloud runtime')
class GeometryTests(unittest.TestCase):
    def test_clean_scan_is_not_cropped_or_rotated(self):
        with Image.new('RGB',(800,1100),'white') as image:
            draw=ImageDraw.Draw(image)
            for y in range(150,1000,100): draw.line((60,y,740,y),fill='black',width=3)
            result, report=normalize_page(image)
            self.assertEqual(report['operations'],[])
            self.assertEqual(result.tobytes(),image.tobytes())
            result.close()

    def test_positive_and_negative_skew_are_removed(self):
        import cv2
        with Image.new('RGB',(800,1100),'white') as image:
            draw=ImageDraw.Draw(image)
            for y in range(150,1000,100): draw.line((60,y,740,y),fill='black',width=3)
            for angle in (-8,8,25,-25):
                with self.subTest(angle=angle):
                    rotated=image.rotate(angle,expand=True,fillcolor='white')
                    result, report=normalize_page(rotated)
                    self.assertTrue(any(op['method']=='deskew' for op in report['operations']))
                    residual=_skew(cv2.cvtColor(np.asarray(result),cv2.COLOR_RGB2GRAY),cv2)
                    self.assertIsNone(residual)
                    result.close();rotated.close()

    def test_visible_paper_is_rectified_and_content_kept(self):
        import cv2
        with Image.new('RGB',(700,1000),'white') as image:
            draw=ImageDraw.Draw(image)
            draw.rectangle((250,450,450,550),fill='red')
            source=np.float32([[0,0],[699,0],[699,999],[0,999]])
            target=np.float32([[160,90],[870,160],[920,1190],[90,1120]])
            matrix=cv2.getPerspectiveTransform(source,target)
            photo=Image.fromarray(cv2.warpPerspective(np.asarray(image),matrix,(1050,1300),borderValue=(40,40,40)))
            result, report=normalize_page(photo)
            self.assertTrue(any(op['method']=='perspective' for op in report['operations']))
            pixels=np.asarray(result)
            self.assertGreater(((pixels[:,:,0]>220)&(pixels[:,:,1]<40)).sum(),10000)
            self.assertLess(result.width,photo.width)
            result.close();photo.close()

    def test_blank_dark_and_blurry_pages_are_flagged(self):
        for color in ('white','black'):
            with Image.new('RGB',(800,1100),color) as image:
                result, report=normalize_page(image)
                self.assertTrue(report['review_required'])
                self.assertIn('blur_or_low_detail',report['warnings'])
                self.assertEqual(report['operations'],[])
                result.close()
