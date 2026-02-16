## Classification Model

#### Accuracy Curve

![img](output/q1/cls-plot-acc.png)

#### Loss Curve

![img](output/q1/cls-plot-loss.png)

> Test-accuracy from **python eval_cls.py: 0.97**

#### Corrected Predicted PointClouds

| pred-class | gt-class | point-cloud                            |
| ---------- | -------- | -------------------------------------- |
| chair      | chair    | ![img](output/q1/cls_correct_q1_0_0.gif) |
| vase       | vase     | ![img](output/q1/cls_correct_q1_1_1.gif) |
| lamp       | lamp     | ![img](output/q1/cls_correct_q1_2_2.gif) |

#### Incorrected Predicted PointClouds

| pred-class | gt-class | point-cloud                              | comment                                                                               |
| ---------- | -------- | ---------------------------------------- | ------------------------------------------------------------------------------------- |
| lamp       | chair    | ![img](output/q1/cls_incorrect_q1_2_0.gif) | the chair is folded which<br />confused the mode                                      |
| lamp       | vase     | ![img](output/q1/cls_incorrect_q1_2_1.gif) | the vase looks similar to<br />the top of a lamp, thus<br />the inaccurate prediction |
| vase       | lamp     | ![img](output/q1/cls_incorrect_q1_1_2.gif) | the long legs makes it<br />confusing to predict it <br />as a lamp or a vase        |

## Segmentation Model

#### Accuracy Curve

![img](output/q2/seg-plot-acc.png)

#### Loss Curve

![img](output/q2/seg-plot-loss.png)

> Test-accuracy from **python eval_sef.py: 0.88**

##### Good Predicted Segmentations

| acc   | gt-segments                               | pred-segments                               |
| ----- | ----------------------------------------- | ------------------------------------------- |
| 0.991 | ![img](output/q2/best_gt_48_acc0.9910.gif)  | ![img](output/q2/best_pred_48_acc0.9910.gif)  |
| 0.993 | ![img](output/q2/best_gt_264_acc0.9930.gif) | ![img](output/q2/best_pred_264_acc0.9930.gif) |
| 0.991 | ![img](output/q2/best_gt_401_acc0.9910.gif) | ![img](output/q2/best_pred_401_acc0.9910.gif) |
| 0.993 | ![img](output/q2/best_gt_562_acc0.9930.gif) | ![img](output/q2/best_pred_562_acc0.9930.gif) |

##### Bad Predicted Segmentations

| acc   |                                gt-segments | pred-segments                                | comment                                                                                                                                 |
| :---- | -----------------------------------------: | -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| 0.46  | ![img](output/q2/worst_gt_235_acc0.4600.gif) | ![img](output/q2/worst_pred_235_acc0.4600.gif) | this is an intricate chair<br />(complext),thus<br />confusing the model                                                               |
| 0.466 | ![img](output/q2/worst_gt_351_acc0.4660.gif) | ![img](output/q2/worst_pred_351_acc0.4660.gif) | the model is unable to understand<br />difference between the side, <br />which look very similar, thus the<br />inaccurate prediction |
| 0.537 | ![img](output/q2/worst_gt_426_acc0.5370.gif) | ![img](output/q2/worst_pred_426_acc0.5370.gif) | again, the sides look similar and<br />model is unable to find the <br />difference                                                     |
| 0.544 |  ![img](output/q2/worst_gt_61_acc0.5440.gif) | ![img](output/q2/worst_pred_61_acc0.5440.gif)  | this is again a complex chair,<br />which is making the model difficult<br />to identify different segments                             |

The model performs well on standard objects with clear part boundaries ()>95% accuracy) but struggles on complex geometries (<60% accuracy), especially at ambiguous boundaries. This highlights PointNet's limitation in handling non-standard structures due to its lack of contextual understanding.

---

## Robustness Analysis

##### Procedure

I implemented a function to rotate the point cloud based on a user-specified axis and angle. The rotation is performed using an SE(2) rotation matrix RR, which is applied to the point cloud for both classification and segmentation tasks.

##### Task1: Input Point-cloud Rotation - Classification

##### Visualization - Correct Classifications

| axis | deg | pred-class | gt-class | point-cloud                                                  |
| ---- | --- | ---------- | -------- | ------------------------------------------------------------ |
| x    | 45  | chair      | chair    | ![img](output/q3/rots/cls/cls_correct_q3_0_0_axisx_deg45.gif)  |
| x    | 90  | chair      | chair    | ![img](output/q3/rots/cls/cls_correct_q3_0_0_axisx_deg90.gif)  |
| x    | 180 | chair      | chair    | ![img](output/q3/rots/cls/cls_correct_q3_0_0_axisx_deg180.gif) |
| z    | 45  | chair      | chair    | ![img](output/q3/rots/cls/cls_correct_q3_0_0_axisz_deg45.gif)  |
| z    | 90  | chair      | chair    | ![img](output/q3/rots/cls/cls_correct_q3_0_0_axisz_deg90.gif)  |
| z    | 180 | chair      | chair    | ![img](output/q3/rots/cls/cls_correct_q3_0_0_axisz_deg180.gif) |
| x    | 45  | vase       | vase     | ![img](output/q3/rots/cls/cls_correct_q3_1_1_axisx_deg45.gif)  |
| x    | 90  | vase       | vase     | ![img](output/q3/rots/cls/cls_correct_q3_1_1_axisx_deg90.gif)  |
| x    | 180 | vase       | vase     | ![img](output/q3/rots/cls/cls_correct_q3_1_1_axisx_deg180.gif) |
| z    | 45  | vase       | vase     | ![img](output/q3/rots/cls/cls_correct_q3_1_1_axisz_deg45.gif)  |
| z    | 90  | vase       | vase     | ![img](output/q3/rots/cls/cls_correct_q3_1_1_axisz_deg90.gif)  |
| z    | 180 | vase       | vase     | ![img](output/q3/rots/cls/cls_correct_q3_1_1_axisz_deg180.gif) |

##### Visualization - Incorrect Classifications

| axis | deg | pred-class | gt-class | point-cloud                                                    |
| ---- | --- | ---------- | -------- | -------------------------------------------------------------- |
| x    | 45  | vase       | lamp     | ![img](output/q3/rots/cls/cls_incorrect_q3_1_2_axisx_deg45.gif)  |
| x    | 90  | vase       | lamp     | ![img](output/q3/rots/cls/cls_incorrect_q3_1_2_axisx_deg90.gif)  |
| x    | 180 | vase       | lamp     | ![img](output/q3/rots/cls/cls_incorrect_q3_1_2_axisx_deg180.gif) |
| z    | 45  | vase       | chair    | ![img](output/q3/rots/cls/cls_incorrect_q3_1_0_axisz_deg45.gif)  |
| z    | 90  | vase       | chair    | ![img](output/q3/rots/cls/cls_incorrect_q3_1_0_axisz_deg90.gif)  |
| z    | 180 | vase       | lamp     | ![img](output/q3/rots/cls/cls_incorrect_q3_1_2_axisz_deg180.gif) |

##### Accuracy:

- axis :x, deg :45 | test accuracy: 0.6222455403987408
- axis :x, deg :90 | test accuracy: 0.28226652675760755
- axis :x, deg :180 | test accuracy: 0.657922350472193
- axis :y, deg :45 | test accuracy: 0.7040923399790137
- axis :y, deg :90 | test accuracy: 0.5750262329485835
- axis :y, deg :180 | test accuracy: 0.3273871983210913
- axis :z, deg :45 | test accuracy: 0.5697796432318992
- axis :z, deg :90 | test accuracy: 0.25813221406086045
- axis :z, deg :180 | test accuracy: 0.5624344176285414

##### Interpretation

As shown, the accuracy drops significantly—likely because the rotation distorts the shape and geometry of the point clouds, causing the model to misclassify them. I expect the accuracy to recover as the rotation approaches 360°, since geometries at 90° and 270° appear similar, which may help the model regain confidence.

#### Task1: Input Point-cloud Rotation - Segmentation

##### Visualization - Correct Segmentations

| deg | accuracy | gt-segmentations                                                | pred-segmentations                                                |
| --- | -------- | --------------------------------------------------------------- | ----------------------------------------------------------------- |
| 45  | 0.854    | ![img](output/q3/rots/seg/best_gt_585_acc0.8540_axisx_deg45.gif)  | ![img](output/q3/rots/seg/best_pred_585_acc0.8540_axisx_deg45.gif)  |
| 90  | 0.634    | ![img](output/q3/rots/seg/best_gt_445_acc0.6340_axisx_deg90.gif)  | ![img](output/q3/rots/seg/best_pred_445_acc0.6340_axisx_deg90.gif)  |
| 180 | 0.616    | ![img](output/q3/rots/seg/best_gt_224_acc0.6160_axisx_deg180.gif) | ![img](output/q3/rots/seg/best_pred_224_acc0.6160_axisx_deg180.gif) |

##### Visualization - Incorrect Segmentations

| deg | accuracy | gt-segments                                                      | pred-segments                                                      |
| --- | -------- | ---------------------------------------------------------------- | ------------------------------------------------------------------ |
| 45  | 0.192    | ![img](output/q3/rots/seg/worst_gt_562_acc0.1920_axisx_deg45.gif)  | ![img](output/q3/rots/seg/worst_pred_562_acc0.1920_axisx_deg45.gif)  |
| 90  | 0.035    | ![img](output/q3/rots/seg/worst_gt_60_acc0.0350_axisx_deg90.gif)   | ![img](output/q3/rots/seg/worst_pred_60_acc0.0350_axisx_deg90.gif)   |
| 180 | 0.015    | ![img](output/q3/rots/seg/worst_gt_445_acc0.0150_axisx_deg180.gif) | ![img](output/q3/rots/seg/worst_pred_445_acc0.0150_axisx_deg180.gif) |

##### Accuracy

axis :z, deg :180 | test accuracy: 0.5697796432318992
axis :z, deg :90 | test accuracy: 0.2633788037775446
axis :z, deg :45 | test accuracy: 0.5634837355718783

axis :x, deg :45 | test accuracy: 0.6274921301154249
axis :x, deg :90 | test accuracy: 0.2801678908709339
axis :x, deg :180 | test accuracy: 0.6589716684155299

axis :y, deg :180 | test accuracy: 0.32214060860440713
axis :y, deg :90 | test accuracy: 0.577124868835257
axis :y, deg :45 | test accuracy: 0.689401888772298

##### Interpretation

As shown, the accuracy drops significantly—likely because rotation distorts the shape and geometry of the point clouds, causing the model to misclassify chair segments that begin to resemble others. However, I expect the accuracy to recover as the rotation approaches 360°, since geometries at 90° and 270° appear similar, which may help the model regain confidence.

#### Task2: Number of points in Point-cloud - Classification

##### Procedure

For this experiment, I changed the `num_points` argument and tested the accuracy of both segmentation and classification models.

The model was trained and evaluated on point clouds with 1000 points due to limited GPU RAM, which restricted testing on point clouds with more than 1000 points.Visualization - Correct Classification

| num_pts | pred-class | gt-class | point-cloud                                           |
| ------- | ---------- | -------- | ----------------------------------------------------- |
| 500     | chair      | chair    | ![img](output/q3/pts/cls/cls_correct_q3_0_0_pts500.gif) |
| 500     | vase       | vase     | ![img](output/q3/pts/cls/cls_correct_q3_1_1_pts500.gif) |
| 500     | lamp       | lamp     | ![img](output/q3/pts/cls/cls_correct_q3_2_2_pts500.gif) |
| 100     | chair      | chair    | ![img](output/q3/pts/cls/cls_correct_q3_0_0_pts100.gif) |
| 100     | vase       | vase     | ![img](output/q3/pts/cls/cls_correct_q3_1_1_pts100.gif) |
| 100     | lamp       | lamp     | ![img](output/q3/pts/cls/cls_correct_q3_2_2_pts100.gif) |
| 50      | chair      | chair    | ![img](output/q3/pts/cls/cls_correct_q3_0_0_pts50.gif)  |
| 50      | vase       | vase     | ![img](output/q3/pts/cls/cls_correct_q3_1_1_pts50.gif)  |
| 50      | lamp       | lamp     | ![img](output/q3/pts/cls/cls_correct_q3_2_2_pts50.gif)  |

##### Visualization - Incorrect Classification

| num_ptr | pred-class | gt-class | point-cloud                                             |
| ------- | ---------- | -------- | ------------------------------------------------------- |
| 500     | lamp       | chair    | ![img](output/q3/pts/cls/cls_incorrect_q3_2_0_pts500.gif) |
| 500     | lamp       | vase     | ![img](output/q3/pts/cls/cls_incorrect_q3_2_1_pts500.gif) |
| 500     | vase       | lamp     | ![img](output/q3/pts/cls/cls_incorrect_q3_1_2_pts500.gif) |
| 100     | vase       | chair    | ![img](output/q3/pts/cls/cls_incorrect_q3_1_0_pts100.gif) |
| 100     | lamp       | vase     | ![img](output/q3/pts/cls/cls_incorrect_q3_2_1_pts100.gif) |
|         |            |          |                                                         |
| 100     | vase       | lamp     | ![img](output/q3/pts/cls/cls_incorrect_q3_1_2_pts100.gif) |
| 50      | lamp       | chair    | ![img](output/q3/pts/cls/cls_incorrect_q3_2_0_pts50.gif)  |
| 50      | chair      | vase     | ![img](output/q3/pts/cls/cls_incorrect_q3_0_1_pts50.gif)  |
| 50      | vase       | lamp     | ![img](output/q3/pts/cls/cls_incorrect_q3_1_2_pts50.gif)  |

##### Accuracy

1. num_points :500 | test accuracy: 0.9674
2. num_points :100 | test accuracy: 0.9097
3. num_points :50   | test accuracy: 0.7261

##### Interpretation

As observed, the classification model remains highly robust even with fewer points. This is likely because it has learned to recognize the key geometric features that define each object, and even with reduced points, the overall shape remains sufficiently intact for accurate classification.

#### Task2: Number of points in Point-cloud- Segmentations

##### Visualization - Best Segmentation

| num_pts | accuracy | gt-poincloud                                                 | pred-pointcloud                                                |
| ------- | -------- | ------------------------------------------------------------ | -------------------------------------------------------------- |
| 500     | 0.992    | ![img](output/q3/pts/seg/seg2/best_gt_44_acc0.9920_pts500.gif) | ![img](output/q3/pts/seg/seg2/best_pred_44_acc0.9920_pts500.gif) |
| 100     | 0.980    | ![img](output/q3/pts/seg/seg2/best_gt_21_acc0.9800_pts100.gif) | ![img](output/q3/pts/seg/seg2/best_pred_21_acc0.9800_pts100.gif) |
| 50      | 0.980    | ![img](output/q3/pts/seg/seg2/best_gt_115_acc0.9800_pts50.gif) | ![img](output/q3/pts/seg/seg2/best_pred_115_acc0.9800_pts50.gif) |

##### Visualization - Worst Segmentation

| num_ptr | accuracy | gt-pointcloud                                                 | pred-pointcloud                                                 |
| ------- | -------- | ------------------------------------------------------------- | --------------------------------------------------------------- |
| 500     | 0.468    | ![img](output/q3/pts/seg/seg2/worst_gt_26_acc0.4680_pts500.gif) | ![img](output/q3/pts/seg/seg2/worst_pred_26_acc0.4680_pts500.gif) |
| 100     | 0.260    | ![img](output/q3/pts/seg/seg2/worst_gt_42_acc0.2600_pts100.gif) | ![img](output/q3/pts/seg/seg2/worst_pred_42_acc0.2600_pts100.gif) |
| 50      | 0.260    | ![img](output/q3/pts/seg/seg2/worst_gt_256_acc0.2600_pts50.gif) | ![img](output/q3/pts/seg/seg2/worst_pred_256_acc0.2600_pts50.gif) |

##### Accuracy

1. num_points :500 | test accuracy: 0.8728298217179903
2. num_points :100 | test accuracy: 0.7854619124797407
3. num_points :50 | test accuracy: 0.7372771474878445

##### Interpretation

As observed, the segmentation model remains fairly robust with fewer points, likely because it has learned to identify key geometric features that define the object. However, as the number of points decreases, some parts of the chair start to resemble others, leading to occasional incorrect segmentations.

---

## Bonus Question - Locality

#### Model - Classification

**DGCNN**-I implemented the DGCNN architecture with a reduced number of layers to speed up training and fit it on the GPU. I was only able to train the classification network. The `knn` and `get_graph_features` methods were adapted directly from the reference implementation provided in the DGCNN paper.

Due to limited GPU RAM and a denser model, I had to use a smaller batch size, resulting in longer epoch times. As a result, I was only able to train for 25 epochs, but the model still achieved excellent performance with an accuracy of 0.9617.

#### Plots

##### Training Accuracy

![img](output/q4/cls/dgcnn-train-acc.png)

##### Training Loss

![img](output/q4/cls/dgcnn-train-losee.png)

> Test-accuracy from **python eval_cls.py: 0.95**

#### Analysis

The results are more robust to orientation changes, likely due to the added locality. However, with fewer training iterations, the model doesn't reach the accuracy achieved by the previous architecture (Q1).

#### Visualizations - Correct

| pred-class | gt-class | point-cloud                                |
| ---------- | -------- | ------------------------------------------ |
| chair      | chair    | ![img](output/q4/cls/cls_correct_q1_0_0.gif) |
| vase       | vase     | ![img](output/q4/cls/cls_correct_q1_1_1.gif) |
| lamp       | lamp     | ![img](output/q4/cls/cls_correct_q1_2_2.gif) |

#### Visualizations - Incorrect

| pred-class | gt-class | point-cloud                                  |
| ---------- | -------- | -------------------------------------------- |
| lamp       | chair    | ![img](output/q4/cls/cls_incorrect_q1_2_0.gif) |
| chair      | vaise    | ![img](output/q4/cls/cls_incorrect_q1_0_1.gif) |
| vase       | lamp     | ![img](output/q4/cls/cls_incorrect_q1_0_2.gif) |
