import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from app.adapters import AdapterError, read_image, iter_image_batches
from app.worker import JobError, _dataset

class ResizeModeTests(unittest.TestCase):
    def test_explicit_bicubic_matches_pillow_and_differs_from_bilinear(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'image.png'
            data=np.zeros((4,4,3), dtype=np.uint8)
            data[1:3,1:3]=255
            Image.fromarray(data).save(path)
            result=read_image(path,size=(9,9),resize_mode='bicubic')
            with Image.open(path) as im:
                expected=np.asarray(im.convert('RGB').resize((9,9),Image.Resampling.BICUBIC),dtype=np.float32).transpose(2,0,1)/255
            np.testing.assert_array_equal(result,expected)
            self.assertFalse(np.array_equal(result,read_image(path,size=(9,9))))
            batches=list(iter_image_batches([{'id':'one','path':str(path),'label':0}],batch_size=1,size=(9,9),resize_mode='bicubic'))
            np.testing.assert_array_equal(batches[0][1][0],expected)
            (Path(tmp)/'manifest.csv').write_text('id,path,label\none,image.png,0\n')
            image_batch, labels, ids, _, _ = _dataset(Path(tmp), {'kind':'manifest','root':'.','manifest':'manifest.csv','image_size':[9,9],'image_resize_mode':'bicubic'}, 1)
            np.testing.assert_array_equal(image_batch[0],expected)
            self.assertEqual(labels.tolist(),[0])
    def test_unknown_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'image.png'; Image.new('RGB',(2,2)).save(path)
            with self.assertRaises(AdapterError): read_image(path,size=(4,4),resize_mode='unknown')
            with self.assertRaises(JobError): _dataset(Path(tmp),{'kind':'manifest','image_resize_mode':'unknown'},1)

if __name__ == '__main__': unittest.main()
