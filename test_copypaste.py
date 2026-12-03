import numpy as np
import albumentations as A

 # Primary data (target image is 100x100)
image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
instance_masks = np.zeros((1, 100, 100), dtype=np.uint8)
instance_masks[0, 10:30, 10:30] = 1
bboxes = np.array([[10, 10, 30, 30]], dtype=np.float32)
class_labels = [1]

 # Donor 1: tight 40x40 mask-based donor (any donor dims work).
donor1_image = np.full((40, 40, 3), 200, dtype=np.uint8)
donor1_mask = np.ones((40, 40), dtype=np.uint8)

 # Donor 2: bbox-only donor on a 60x80 image (rectangle paste footprint).
donor2_image = np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8)

transform = A.Compose([
     A.CopyAndPaste(
         min_visibility_after_paste=0.05,
         scale_range=(0.5, 1.0),  # randomly shrink donors to 50%-100% of fit
         p=1.0,
     ),
 ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['class_labels']))

result = transform(
     image=image,
     masks=instance_masks,
     bboxes=bboxes,
     class_labels=class_labels,
     copy_paste_metadata=[
         {
             'image': donor1_image,
             'mask': donor1_mask,
             'bbox_labels': {'class_labels': 2},
         },
         {
             'image': donor2_image,
             'bbox': [10, 5, 70, 55],  # pascal_voc on 60x80 donor dims
             'bbox_labels': {'class_labels': 3},
         },
     ],
 )
result_image = result['image']
result_masks = result['masks']         # (N_surviving + K, H, W)
result_bboxes = result['bboxes']       # Updated bboxes (in pascal_voc, target dims)
result_labels = result['class_labels'] # Updated labels