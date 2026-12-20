from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from src.face_detector import Face
from src.public_pairs import grouped_pair_splits, shared_pair_crops


class PublicPairsTests(unittest.TestCase):
    def test_reused_donor_and_target_photos_stay_together(self):
        pairs = [dict(id=0,source_identity="a.jpg",target_face="b.jpg"),
                 dict(id=1,source_identity="c.jpg",target_face="a.jpg"),
                 dict(id=2,source_identity="c.jpg",target_face="d.jpg")]
        assignment = grouped_pair_splits(pairs)
        self.assertEqual(len({item["source_group"] for item in assignment.values()}),1)
        self.assertEqual(len({item["split"] for item in assignment.values()}),1)
        self.assertEqual(set(assignment[0]["identity_ids"].split("|")),
                         {"public-photo:a.jpg","public-photo:b.jpg","public-photo:c.jpg","public-photo:d.jpg"})

    def test_source_photo_ids_never_overlap_partitions(self):
        pairs = [dict(id=i,source_identity=f"source-{i}",target_face=f"target-{i}") for i in range(1000)]
        assignment = grouped_pair_splits(pairs)
        self.assertEqual(assignment,grouped_pair_splits(pairs))
        partitions = {}
        for item in assignment.values():
            partitions.setdefault(item["split"],set()).update(item["identity_ids"].split("|"))
        self.assertEqual(set(partitions),{"train","val","calibration","test"})
        for a in partitions:
            for b in partitions:
                if a != b:self.assertFalse(partitions[a] & partitions[b])

    def test_both_labels_use_only_the_original_detection(self):
        real=np.full((100,100,3),(10,20,30),dtype=np.uint8)
        fake=np.full((100,100,3),(40,50,60),dtype=np.uint8)
        detector=SimpleNamespace(get=Mock(return_value=[Face(np.array([15,10,85,90]),0.99)]))
        crops=shared_pair_crops(real,fake,detector)
        self.assertEqual(len(crops),2)
        self.assertEqual(crops[0].shape,crops[1].shape)
        detector.get.assert_called_once()
        self.assertIs(detector.get.call_args.args[0],real)
        np.testing.assert_array_equal(crops[0][0,0],[30,20,10])
        np.testing.assert_array_equal(crops[1][0,0],[60,50,40])


if __name__ == "__main__":
    unittest.main()
