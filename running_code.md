# Steps to Run Code



## Runing Q1

```bash
python3 eval_cls.py --load_checkpoint "model_epoch_240" --num_points 1000 --exp_name "q1" --ques "q1"
```



## Running Q2

```bash
python3 eval_seg.py --load_checkpoint "model_epoch_240" --num_points 1000
```



### Running Q3

### **cls**

##### Num_Points

```bash
python3 eval_cls.py --load_checkpoint "model_epoch_240" --num_points 50 --exp_name "q3" --ques "q3_pts"
```

##### Rotations

```bash
python3 eval_cls.py --load_checkpoint "model_epoch_240" --num_points 1000 --exp_name "q3" --ques "q3_rot" --axis "z" --deg 180
```

> Change axis & angle(degree) values accordingly


### **seg**

##### Num_Points

```bash
python3 eval_seg.py --load_checkpoint "model_epoch_240" --num_points 50 --ques "q3_pts"
```

##### Rotations

```bash
python3 eval_seg.py --load_checkpoint "model_epoch_240" --num_points 1000 --exp_name "q3" --ques "q3_rot" --axis "x" --deg 180
```

> Change axis & angle(degree) values accordingly



### Running Q4

```bash
python3 eval_cls.py --load_checkpoint "model_epoch_240" --num_points 100 --exp_name "q1" --ques "q1" --model "DGCNN"
```

> I have implemented DGCNN for point-cloud classification
