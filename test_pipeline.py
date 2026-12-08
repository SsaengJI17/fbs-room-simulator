import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from pipeline import prediction_points, extract_frames, frame_alloc, ply_write, spatial_sample, unproject

class PipelineTests(unittest.TestCase):
    def test_frame_allocation(self):
        self.assertEqual(frame_alloc([10,20,30],12),[2,4,6])
        self.assertEqual(sum(frame_alloc([1,1,100],10)),10)
        self.assertEqual(frame_alloc([1,2],100),[1,2])
        with self.assertRaises(ValueError):
            frame_alloc([1,1,1],2)

    def test_unprojection(self):
        depth=np.full((2,2),2,dtype=np.float32)
        K=np.eye(3,dtype=np.float32)
        E=np.column_stack((np.eye(3),[1,0,0]))
        points=unproject(depth,K,E)
        np.testing.assert_allclose(points[0,0],[-1,0,2])
        np.testing.assert_allclose(points[1,1],[1,2,2])

    def test_colored_ply_and_cap(self):
        rng=np.random.default_rng(5)
        p=rng.random((10000,3),dtype=np.float32)
        c=np.zeros((len(p),3),dtype=np.uint8)
        c[:,0]=255
        q,d=spatial_sample(p,c,300)
        self.assertLessEqual(len(q),300)
        self.assertGreater(len(q),0)
        self.assertTrue((d[:,0]==255).all())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.ply"
            ply_write(path,q,d)
            header,body=path.read_bytes().split(b"end_header\n")
            self.assertIn(f"element vertex {len(q)}".encode(),header)
            self.assertEqual(len(body),15*len(q))

    def test_mapanything_prediction(self):
        xyz=np.array([[[1,2,3],[4,5,6]],[[7,8,9],[0,0,0]]],dtype=np.float32)
        rgb=np.array([[[1,0,0],[0,1,0]],[[0,0,1],[1,1,1]]],dtype=np.float32)
        mask=np.array([[[1],[0]],[[1],[1]]])
        depth=np.array([[[3],[6]],[[9],[0]]])
        p,c=prediction_points(xyz,rgb,mask,depth)
        np.testing.assert_array_equal(p,[[1,2,3],[7,8,9]])
        np.testing.assert_array_equal(c,[[255,0,0],[0,0,255]])

    def test_image_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            files=[]
            for i in range(3):
                p=root/f"{i}.png"
                Image.new("RGB",(64,48),(i*30,100,200)).save(p)
                files.append(p)
            result=extract_frames(files,root/"frames",3)
            self.assertEqual(len(result),3)
            self.assertTrue(all(Path(p).is_file() for p in result))

if __name__=="__main__":
    unittest.main()
