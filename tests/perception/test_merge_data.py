import tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
import numpy as np,cv2
from parking.training import prepare

class MergeDataTests(unittest.TestCase):
    def test_cnr_folder_log_counts_selected_samples_and_their_annotation_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            spots = {
                "images": [{"id": 1, "file_name": "CNRPark-EXT/cam/one.jpg", "width": 10, "height": 10}],
                "annotations": [{"image_id": 1, "category_id": 0, "segmentation": [[0, 0, 8, 0, 8, 8, 0, 8]]}],
            }
            for root in (data, data / "cnrpark_subset"):
                image = root / "cnrpark/cam/one.jpg"
                image.parent.mkdir(parents=True)
                image.touch()
                source = root / "annotations/cnrpark/camera_spots.json"
                source.parent.mkdir(parents=True)
                source.write_text(json.dumps(spots), encoding="utf-8")

            edited = {
                "rel": "cnrpark_subset/edited.jpg",
                "path": data / "cnrpark_subset/edited.jpg",
                "polygons": [{"points": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
            }
            with (
                patch.object(prepare, "DATA_DIR", data),
                patch.object(prepare, "_load_local_annotations", return_value=[edited]),
            ):
                logs = []
                samples = prepare.collect_samples(logs.append, {"cnrpark_subset"})
                self.assertEqual(len(samples), 2)
                self.assertIn("[데이터] cnrpark_subset 반영 2장 · 주차면 2개", logs)
                self.assertIn("합계 2장", logs[-1])
                self.assertIn("편집기 색인 1장", logs[-1])
                self.assertIn("카메라별 원본 색인(*_spots.json) 1장", logs[-1])

                logs.clear()
                samples = prepare.collect_samples(logs.append, {"cnrpark", "cnrpark_subset"})
                self.assertEqual(len(samples), 2)
                self.assertIn("[데이터] cnrpark 반영 1장 · 주차면 1개", logs)
                self.assertIn("[데이터] cnrpark_subset 반영 1장 · 주차면 1개", logs)
                self.assertTrue(any("겹치는 사진" in line for line in logs))

    def test_val_split_takes_about_20_percent_of_cctv_and_gopro_only(self):
        rels=[f'cctv/lot{i}/image{i}.jpg' for i in range(50)]+[f'rois_gopro/GOPR{1000+i:04d}.JPG' for i in range(100)]+[f'cctv_image/cam/image{i}.jpg' for i in range(30)]
        val=prepare.make_val_split(rels)
        self.assertEqual(val,prepare.make_val_split(list(reversed(rels))))
        cctv=[r for r in val if r.startswith('cctv/')]
        gopro=[r for r in val if r.startswith('rois_gopro/')]
        self.assertEqual(len(cctv),10)
        self.assertGreaterEqual(len(gopro),20)
        self.assertLess(len(gopro),30)
        self.assertFalse([r for r in val if r.startswith('cctv_image/')])
        # GoPro는 번호 10장 묶음째로 검증에 들어간다.
        blocks={int(r[-8:-4])//prepare.GOPRO_BLOCK for r in gopro}
        self.assertEqual(len(gopro),len(blocks)*prepare.GOPRO_BLOCK)

    def test_split_rows_uses_val_list_and_drops_gopro_neighbors(self):
        samples=[{'rel':f'cctv/lot{i}/image{i}.jpg'} for i in range(5)]+[{'rel':f'rois_gopro/GOPR{100+i:04d}.JPG'} for i in range(30)]+[{'rel':'cctv_image/cam/a.jpg'}]
        val_rels={'cctv/lot0/image0.jpg'}|{f'rois_gopro/GOPR{n:04d}.JPG' for n in range(110,120)}
        rows,counts=prepare._split_rows(samples,val_rels)
        validation={s['rel'] for split,s in rows if split=='val'}
        train=[s['rel'] for split,s in rows if split=='train']
        self.assertEqual(validation,val_rels)
        self.assertEqual((counts['cctv'],counts['rois_gopro'],counts['buffer']),(1,10,4))
        for gone in (108,109,120,121):
            self.assertNotIn(f'rois_gopro/GOPR{gone:04d}.JPG',train)
        self.assertIn('rois_gopro/GOPR0107.JPG',train)
        self.assertIn('cctv_image/cam/a.jpg',train)
        self.assertEqual(len(train),len(set(train)))

    def test_augmentation_preserves_validation_and_output_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run_root=root/'runs';samples=[]
            for i in range(5):
                image=root/f'image{i}.png'
                cv2.imencode('.png',np.full((120,160,3),i*35,np.uint8))[1].tofile(str(image))
                samples.append({'rel':f'cctv/jongsu/image{i}.png','path':image,'polygons':[{'points':[[.2,.2],[.8,.2],[.8,.8],[.2,.8]],'label':'parking_space'}]})
            train_image=root/'train.png'
            cv2.imencode('.png',np.full((120,160,3),200,np.uint8))[1].tofile(str(train_image))
            samples.append({'rel':'blackbox/lot/train.png','path':train_image,'polygons':[{'points':[[.2,.2],[.8,.2],[.8,.8],[.2,.8]],'label':'parking_space'}]})
            with patch.object(prepare,'RUNS_DIR',run_root), patch.object(prepare,'occlude_slots',lambda image, polygons, seed=42: (image, 1)):
                output=run_root/'dataset'
                prepare.build_yolo_dataset(lambda _:None,samples=samples,output_dir=output,val_rels=[s['rel'] for s in samples[:5]])
                self.assertEqual(len(list((output/'images/val').glob('*'))),5)
                train_sources={p.stem.split('_')[0] for p in (output/'images/train').glob('*')}
                val_sources={p.stem.split('_')[0] for p in (output/'images/val').glob('*')}
                self.assertFalse(train_sources&val_sources)
                augmented=list((output/'labels/train').glob('*_occluded.txt'))
                self.assertTrue(augmented)
                for label in augmented:
                    base=label.with_name(label.name.replace('_occluded',''))
                    self.assertEqual(label.read_bytes(),base.read_bytes())
                with self.assertRaises(ValueError):
                    prepare.build_yolo_dataset(lambda _:None,samples=samples,output_dir=root,val_rels=[])
                self.assertTrue(samples[0]['path'].is_file())

    def test_obb_labels_keep_four_corners(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_root = root / "runs"
            image = root / "image0.png"
            cv2.imencode(".png", np.full((120, 160, 3), 40, np.uint8))[1].tofile(str(image))
            points = [[0.1, 0.3], [0.7, 0.2], [0.8, 0.75], [0.2, 0.8]]
            samples = [{
                "rel": "cctv/jongsu/image0.png",
                "path": image,
                "polygons": [{"points": points, "label": "parking_space"}],
            }]
            with patch.object(prepare, "RUNS_DIR", run_root), patch.object(prepare, "occlude_slots", lambda image, polygons, seed=42: (image, 0)):
                output = run_root / "obb"
                prepare.build_yolo_dataset(lambda _: None, samples=samples, output_dir=output, val_rels=["cctv/jongsu/image0.png"], task="obb")
            label = next((output / "labels").rglob("*.txt"))
            row = label.read_text(encoding="utf-8").strip().split()
            self.assertEqual(row[0], "0")
            self.assertEqual(len(row), 9)
            coords = [round(float(value), 6) for value in row[1:]]
            expected = [round(v, 6) for point in points for v in point]
            self.assertEqual(coords, expected)

if __name__=='__main__':unittest.main()
