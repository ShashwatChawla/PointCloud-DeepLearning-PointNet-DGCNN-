# PointNet-based Segmentation and Classification

## Environment Setup

Make sure you have installed the packages mentioned in `requirements.txt`.

## Data Preparation

Download and extract the dataset for this assigment. We host the dataset on huggingface [here](https://huggingface.co/datasets/learning3dvision/assignment5/tree/main).

Download the dataset using the following commands:

```
$ sudo apt install git-lfs
$ git lfs install
$ git clone https://huggingface.co/datasets/learning3dvision/assignment5
```

The `at_data.zip` file should be downloaded and unzipped at the project subdirectory. 

This will produce the unzipped `data` folder under root directory. There are two folders (`cls` and `seg`) corresponding to two tasks, each of which contains `.npy` files for training and testing.

---



## Classification Model

#### Training Model Script

`python train.py --task cls`

#### Evaluation Model Script

`python eval_cls.py`

#### Implemented Model

Vanilla PoinNet-style architecture:

***per-pt MLP(shared ->conv1d) -> Global max-pooling accross 'num_pts' dim -> Global MLP classifier***

> Global Max-pooling bring permutation invariance. It makes each dim learn a geometric pattern and captures its activation

#### Loss Curves

| Acc                                                                                                                                                      | Loss                                                                                                                                                      |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ![img](https://file+.vscode-resource.vscode-cdn.net/home/shashwat/Documents/MRSD/Semester_4/L3d-16825/Github/assignment5/proj5/output/q1/cls-plot-acc.png) | ![img](https://file+.vscode-resource.vscode-cdn.net/home/shashwat/Documents/MRSD/Semester_4/L3d-16825/Github/assignment5/proj5/output/q1/cls-plot-loss.png) |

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


---

## Segmentation Model

#### Training Model Script

`python train.py --task seg`

#### Evaluation Model Script

`python eval_seg.py`

#### Implemented Model

- Input: points of chair objects (6 semantic segmentation classes)
- Output: segmentation of points (Dimension: Batch * Number of Points per Object * Number of Segmentation Classes)

PointNet Segmentation Head

***Per-pt MLP(local feats) -> Higher-level MLP -> Global max-pooling + concatentate(local+global) -> per-pt. MLP classifier***

**Local encoder:** brings knowledge of surface orientatio, local geometry

**Decoder:** Series of Conv1d

> Segmentation is a classification problem per-point


#### Loss Curves

| Acc                                                                                                                                                      | Loss                                                                                                                                                      |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ![img](https://file+.vscode-resource.vscode-cdn.net/home/shashwat/Documents/MRSD/Semester_4/L3d-16825/Github/assignment5/proj5/output/q2/seg-plot-acc.png) | ![img](https://file+.vscode-resource.vscode-cdn.net/home/shashwat/Documents/MRSD/Semester_4/L3d-16825/Github/assignment5/proj5/output/q2/seg-plot-loss.png) |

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

---

## Locality - Alternative Pointcloud Classification Model

#### DGCNN Model

DGCNN(Dynamic Graph CNN) architecture with a reduced number of layers to speed up training and fit it on the GPU. I was only able to train the classification network. The `knn` and `get_graph_features` methods were adapted directly from the reference implementation provided in the DGCNN paper.

#### DGCNN Pipeline

> Build kNN graph
>
>     Edge Conv (learn edges first)
>
>     Recompute Graph
>
>     Stack multiple encoder layers(heirarchical representation)
>
>     Global pooling
>
>     Classification

***DGCNN learns local structure around each pt***

#### Loss Curves

| acc                                                                                                                                                             | loss                                                                                                                                                              |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ![img](https://file+.vscode-resource.vscode-cdn.net/home/shashwat/Documents/MRSD/Semester_4/L3d-16825/Github/assignment5/proj5/output/q4/cls/dgcnn-train-acc.png) | ![img](https://file+.vscode-resource.vscode-cdn.net/home/shashwat/Documents/MRSD/Semester_4/L3d-16825/Github/assignment5/proj5/output/q4/cls/dgcnn-train-losee.png) |

> Test-accuracy from **python eval_cls.py: 0.95**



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


#### Analysis

The results are more robust to orientation changes, likely due to the added locality. However, with fewer training iterations, the model doesn't reach the accuracy achieved by the previous PointNet architecture
